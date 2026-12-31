# SPDX-License-Identifier: Apache-2.0
"""Packed 8-bit rows for Hy4.1 Flash sparse MLA latent KV under Affine8.

Stores each 512-wide latent vector as a 516-byte ``uint8`` row inside the
layer's existing ``KVCache``: 512 signed ``int8`` codes followed by one
``bfloat16`` per-token scale at byte offset 512 and 2 pad bytes for 4-byte
alignment. ``k_pe`` (64 elements) stays in the model dtype, stored as a
zero-copy ``uint8`` view in ``KVCache.values`` so ``KVCache`` and
``BatchKVCache`` stay dtype-homogeneous.
"""

from __future__ import annotations

import logging
import threading
from functools import cache

import mlx.core as mx

from ...custom_kernels.nax import is_nax_available

logger = logging.getLogger(__name__)

LATENT_DIM = 512
ROW_BYTES = 516
_EPS = 1e-12
_HEADS_PER_GROUP = 32
_D_PE = 64

_RMSNORM_PACK_SRC = r"""
    constexpr int D = 512;
    constexpr int STRIDE = 516;
    const uint tok = threadgroup_position_in_grid.x * SG_PER_TG + simdgroup_index_in_threadgroup;
    if (tok >= uint(params[0])) return;
    const uint lane = thread_index_in_simdgroup;
    const device T* x_row = x + ulong(tok) * D;
    const float eps_val = eps_arr[0];

    float xv[16];
    float ss = 0.0f;
    for (int c = 0; c < 4; ++c) {
        const uint idx = c * 128 + lane * 4;
        const vec<T, 4> v = *(const device vec<T, 4>*)(x_row + idx);
        for (int j = 0; j < 4; ++j) {
            const float f = float(v[j]);
            xv[c * 4 + j] = f;
            ss += f * f;
        }
    }
    ss = simd_sum(ss);
    const float inv_rms = rsqrt(ss * (1.0f / float(D)) + eps_val);

    float nv[16];
    float amax = 0.0f;
    for (int c = 0; c < 4; ++c) {
        const uint idx = c * 128 + lane * 4;
        const vec<WT, 4> w = *(const device vec<WT, 4>*)(weight + idx);
        vec<T, 4> out_v;
        for (int j = 0; j < 4; ++j) {
            const T nt = T(xv[c * 4 + j] * inv_rms * float(w[j]));
            const float nf = float(nt);
            nv[c * 4 + j] = nf;
            amax = max(amax, fabs(nf));
            out_v[j] = nt;
        }
        if (EMIT_BF16) {
            *(device vec<T, 4>*)(normed + ulong(tok) * D + idx) = out_v;
        }
    }
    amax = simd_max(amax);
    const bfloat16_t sc = bfloat16_t(amax * (1.0f / 127.0f));
    const float inv_sc = 1.0f / max(float(sc), 1e-12f);
    device uint8_t* dst = out + ulong(tok) * STRIDE;
    for (int c = 0; c < 4; ++c) {
        const uint idx = c * 128 + lane * 4;
        vec<int8_t, 4> qv;
        for (int j = 0; j < 4; ++j) {
            qv[j] = int8_t(clamp(rint(nv[c * 4 + j] * inv_sc), -127.0f, 127.0f));
        }
        *(device vec<int8_t, 4>*)(dst + idx) = qv;
    }
    if (lane == 0) {
        *(device bfloat16_t*)(dst + D) = sc;
        dst[D + 2] = 0;
        dst[D + 3] = 0;
    }
"""


def row_width(width: int = LATENT_DIM) -> int:
    """Packed uint8 row width in bytes for a ``width``-wide latent vector."""
    return int(width) + 4


@cache
def _rmsnorm_pack_kernel():
    return mx.fast.metal_kernel(
        name="hy4_mla_rmsnorm_pack_int8",
        input_names=["x", "weight", "eps_arr", "params"],
        output_names=["out", "normed"],
        source=_RMSNORM_PACK_SRC,
    )


def pack(latent: mx.array) -> mx.array:
    """Pack normed latent vectors ``[..., D]`` into ``[..., D + 4]`` uint8 rows."""
    xf = latent.astype(mx.float32)
    scale = (mx.max(mx.abs(xf), axis=-1, keepdims=True) / 127.0).astype(mx.bfloat16)
    inv = mx.maximum(scale.astype(mx.float32), _EPS)
    codes = mx.clip(mx.round(xf / inv), -127.0, 127.0).astype(mx.int8).view(mx.uint8)
    sc_bytes = scale.view(mx.uint8)
    pad = mx.zeros((*latent.shape[:-1], 2), dtype=mx.uint8)
    return mx.concatenate([codes, sc_bytes, pad], axis=-1)


_rmsnorm_lock = threading.RLock()
_rmsnorm_probed = False
_rmsnorm_ok = False


def _rmsnorm_pack_available() -> bool:
    global _rmsnorm_probed, _rmsnorm_ok
    if _rmsnorm_probed:
        return _rmsnorm_ok and mx.default_device() == mx.gpu
    with _rmsnorm_lock:
        if _rmsnorm_probed:
            return _rmsnorm_ok and mx.default_device() == mx.gpu
        _rmsnorm_probed = True
        if mx.default_device() != mx.gpu:
            return False
        try:
            packed, _ = _rmsnorm_pack_kernel()(
                inputs=[
                    mx.zeros((1, LATENT_DIM), dtype=mx.bfloat16),
                    mx.ones((LATENT_DIM,), dtype=mx.bfloat16),
                    mx.array([1e-5], dtype=mx.float32),
                    mx.array([1], dtype=mx.int32),
                ],
                template=[
                    ("T", mx.bfloat16),
                    ("WT", mx.bfloat16),
                    ("SG_PER_TG", 1),
                    ("EMIT_BF16", 0),
                ],
                grid=(32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(1, ROW_BYTES), (1,)],
                output_dtypes=[mx.uint8, mx.bfloat16],
            )
            mx.eval(packed)
            _rmsnorm_ok = True
        except Exception as exc:
            logger.warning("Hy4 MLA rmsnorm_pack kernel probe failed: %s", exc)
            _rmsnorm_ok = False
        return _rmsnorm_ok


def rmsnorm_pack(
    raw_latent: mx.array,
    weight: mx.array,
    eps: float,
    *,
    emit_bf16: bool = False,
) -> tuple[mx.array, mx.array | None]:
    """Fused RMSNorm + per-token symmetric INT8 pack into 516-byte uint8 rows."""
    if (
        not _rmsnorm_pack_available()
        or raw_latent.shape[-1] != LATENT_DIM
        or raw_latent.dtype not in (mx.bfloat16, mx.float16)
        or weight.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        x = mx.fast.rms_norm(
            raw_latent.astype(mx.float32), weight.astype(mx.float32), eps
        ).astype(raw_latent.dtype)
        return pack(x), (x if emit_bf16 else None)
    orig_shape = raw_latent.shape
    x_2d = mx.contiguous(raw_latent.reshape(-1, LATENT_DIM))
    n_tok = int(x_2d.shape[0])
    if n_tok == 0:
        p_empty = mx.zeros((*orig_shape[:-1], ROW_BYTES), dtype=mx.uint8)
        n_empty = mx.zeros(orig_shape, dtype=raw_latent.dtype) if emit_bf16 else None
        return p_empty, n_empty
    sg_per_tg = 4 if n_tok >= 4 else 1
    n_tg = (n_tok + sg_per_tg - 1) // sg_per_tg
    threads = sg_per_tg * 32
    packed, normed = _rmsnorm_pack_kernel()(
        inputs=[
            x_2d,
            mx.contiguous(weight),
            mx.array([float(eps)], dtype=mx.float32),
            mx.array([n_tok], dtype=mx.int32),
        ],
        template=[
            ("T", raw_latent.dtype),
            ("WT", weight.dtype),
            ("SG_PER_TG", sg_per_tg),
            ("EMIT_BF16", 1 if emit_bf16 else 0),
        ],
        grid=(n_tg * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[
            (n_tok, ROW_BYTES),
            (n_tok, LATENT_DIM) if emit_bf16 else (1,),
        ],
        output_dtypes=[mx.uint8, raw_latent.dtype],
    )
    packed = packed.reshape(*orig_shape[:-1], ROW_BYTES)
    return packed, (normed.reshape(orig_shape) if emit_bf16 else None)


def unpack(packed: mx.array, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
    """Unpack ``[..., D + 4]`` uint8 rows into ``[..., D]`` vectors of ``dtype``."""
    width = packed.shape[-1] - 4
    codes = mx.contiguous(packed[..., :width]).view(mx.int8).astype(mx.float32)
    scale = (
        mx.contiguous(packed[..., width : width + 2])
        .view(mx.bfloat16)
        .astype(mx.float32)
    )
    return (codes * scale).astype(dtype)


def gather_unpack(
    packed: mx.array, indices: mx.array, dtype: mx.Dtype = mx.bfloat16
) -> mx.array:
    """Gather rows ``indices`` along axis 2 from ``packed`` and unpack."""
    flat = indices.reshape(-1)
    picked = mx.take(packed, flat, axis=2)
    out = unpack(picked, dtype=dtype)
    if indices.ndim > 1:
        out = out.reshape(packed.shape[0], packed.shape[1], *indices.shape, out.shape[-1])
    return out


_NAX_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_NAX_PACKED_SRC = r"""
    constexpr int D = 512;
    constexpr int STRIDE = 516;
    constexpr int DP = 64;
    constexpr int BK = 128;
    const int L = params[0];
    const int Kn = params[1];
    const int TOPK = params[2];
    const int q_off = params[3];
    const int H_TOT = params[4];
    const int KV_STRIDE = params[5];
    const float scale_log2 = scale[0] * 1.44269504088896341f;
    const int qi = int(threadgroup_position_in_grid.x);
    const int hh = int(threadgroup_position_in_grid.y);
    const int bi = int(threadgroup_position_in_grid.z);
    const int min_kp = max(0, int(left_pad[bi]));
    const device T* q_b = q + ulong(bi) * ulong(H_TOT) * ulong(L) * D;
    const device uint8_t* kv_b = kv + ulong(bi) * ulong(KV_STRIDE) * STRIDE;
    const ulong idx_base = (ulong(bi) * ulong(L) + ulong(qi)) * ulong(TOPK);
    device T* out_b = out + ulong(bi) * ulong(H_TOT) * ulong(L) * D;
    const device T* q_pe_b = q_pe + ulong(bi) * ulong(H_TOT) * ulong(L) * DP;
    const device T* k_pe_b = k_pe + ulong(bi) * ulong(KV_STRIDE) * DP;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32 + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;
    const int q_abs = q_off + qi;
    const int head0 = hh * 32 + hg * 16;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    threadgroup int sel[2][BK];
    threadgroup int live[2][BK / 32];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup half p_hi[2][BK / 16][32 * 8];
    threadgroup half p_lo[2][BK / 16][32 * 8];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto pm = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<half, T, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    for (short e = 0; e < 16; ++e) {
        o0[e] = 0.0f;
        o1[e] = 0.0f;
        o2[e] = 0.0f;
        o3[e] = 0.0f;
    }
    float m_run[2] = {
        float(sinks[head0 + fm]) * 1.44269504088896341f,
        float(sinks[head0 + fm + 8]) * 1.44269504088896341f,
    };
    float l_run[2] = {1.0f, 1.0f};

    const device T* qr0 = q_b + (ulong(head0 + fm) * L + qi) * D + fn;
    const device T* qr1 = q_b + (ulong(head0 + fm + 8) * L + qi) * D + fn;
    const device T* qp0 = q_pe_b + (ulong(head0 + fm) * L + qi) * DP + fn;
    const device T* qp1 = q_pe_b + (ulong(head0 + fm + 8) * L + qi) * DP + fn;

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int kp = slot < TOPK ? int(idx[idx_base + ulong(slot)]) : -1;
            if (kp < min_kp || kp >= Kn || kp > q_abs) {
                kp = -1;
            }
            sel[b][tid] = kp;
            const bool any_live = simd_any(kp >= 0);
            if (lane == 0) {
                live[b][sg] = any_live ? 1 : 0;
            }
        }
    };

    const int n_tiles = (TOPK + BK - 1) / BK;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(BK, TOPK - t * BK);
        if ((live[buf][0] | live[buf][1] | live[buf][2] | live[buf][3]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) {
                stage(t + 1, buf ^ 1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        auto qa = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) {
            sc[e] = 0.0f;
        }
        if (j4 * 32 < tile_keys) {
            const device uint8_t* kr[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const int kp = sel[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    kr[tn][i] = kv_b + ulong(max(kp, 0)) * STRIDE + fn;
                }
            }
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < D; kk += 16) {
                vec<T, 4> qv0 = *(const device vec<T, 4>*)(qr0 + kk);
                vec<T, 4> qv1 = *(const device vec<T, 4>*)(qr1 + kk);
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qv0[j];
                    qa[4 + j] = qv1[j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        vec<char, 4> qkv = *(const device vec<char, 4>*)(kr[tn][i] + kk);
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = T(float(qkv[j]));
                        }
                    }
                }
                qk_op.run(qa, kb, sc);
            }
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    const int kp = sel[buf][j4 * 32 + tn * 16 + fn + j];
                    const float ks = kp >= 0
                        ? float(*(const device bfloat16_t*)(kv_b + ulong(kp) * STRIDE + D))
                        : 0.0f;
                    sc[tn * 8 + j] *= ks;
                    sc[tn * 8 + 4 + j] *= ks;
                }
            }
            const device T* pr[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const int kp = sel[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    pr[tn][i] = k_pe_b + ulong(max(kp, 0)) * DP + fn;
                }
            }
            for (short kk = 0; kk < DP; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qp0[kk + j];
                    qa[4 + j] = qp1[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = pr[tn][i][kk + j];
                        }
                    }
                }
                qk_op.run(qa, kb, sc);
            }
        }
        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                ok[tn][j] = sel[buf][j4 * 32 + tn * 16 + fn + j] >= 0;
            }
        }
        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) {
            stage(t + 1, buf ^ 1);
        }

        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]),
                                max(red_max[hg][2][r], red_max[hg][3][r]));
            const float cand = m == -FLT_MAX ? -FLT_MAX : m * scale_log2;
            mnew[i] = max(m_run[i], cand);
            factor[i] = fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }
        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h, lo;
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j]
                        ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i])
                        : 0.0f;
                    const half hi = half(e);
                    h[i * 4 + j] = hi;
                    lo[i * 4 + j] = half(e - float(hi));
                    rs[i] += e;
                }
            }
            const int ks = j4 * 2 + tn;
            *(threadgroup vec<half, 8>*)(&p_hi[hg][ks][lane * 8]) = h;
            *(threadgroup vec<half, 8>*)(&p_lo[hg][ks][lane * 8]) = lo;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f;
                o1[e] *= f;
                o2[e] *= f;
                o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float tsum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + tsum;
        }
        const int n_ks = (tile_keys + 15) / 16;
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<half, 8> h = *(const threadgroup vec<half, 8>*)(&p_hi[hg][ks][lane * 8]);
            const vec<half, 8> lo = *(const threadgroup vec<half, 8>*)(&p_lo[hg][ks][lane * 8]);
            for (short e = 0; e < 8; ++e) {
                pa[e] = h[e];
                pm[e] = lo[e];
            }
            const int kp0 = sel[buf][ks * 16 + fm];
            const int kp1 = sel[buf][ks * 16 + fm + 8];
            const device uint8_t* r0 = kv_b + ulong(max(kp0, 0)) * STRIDE;
            const device uint8_t* r1 = kv_b + ulong(max(kp1, 0)) * STRIDE;
            const device uint8_t* v0 = r0 + j4 * 128 + fn;
            const device uint8_t* v1 = r1 + j4 * 128 + fn;
            const float s0 = kp0 >= 0 ? float(*(const device bfloat16_t*)(r0 + D)) : 0.0f;
            const float s1 = kp1 >= 0 ? float(*(const device bfloat16_t*)(r1 + D)) : 0.0f;
            for (short np = 0; np < 4; ++np) {
                for (short tn = 0; tn < 2; ++tn) {
                    vec<char, 4> qv0 = *(const device vec<char, 4>*)(v0 + np * 32 + tn * 16);
                    vec<char, 4> qv1 = *(const device vec<char, 4>*)(v1 + np * 32 + tn * 16);
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = T(float(qv0[j]) * s0);
                        pb[tn * 8 + 4 + j] = T(float(qv1[j]) * s1);
                    }
                }
                if (np == 0) {
                    pv_op.run(pa, pb, o0);
                    pv_op.run(pm, pb, o0);
                } else if (np == 1) {
                    pv_op.run(pa, pb, o1);
                    pv_op.run(pm, pb, o1);
                } else if (np == 2) {
                    pv_op.run(pa, pb, o2);
                    pv_op.run(pm, pb, o2);
                } else {
                    pv_op.run(pa, pb, o3);
                    pv_op.run(pm, pb, o3);
                }
            }
        }
    }

    for (short i = 0; i < 2; ++i) {
        device T* orow = out_b + (ulong(head0 + fm + i * 8) * L + qi) * D + j4 * 128 + fn;
        const float denom = l_run[i] > 0.0f ? l_run[i] : 1.0f;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                orow[tn * 16 + j] = T(o0[e] / denom);
                orow[32 + tn * 16 + j] = T(o1[e] / denom);
                orow[64 + tn * 16 + j] = T(o2[e] / denom);
                orow[96 + tn * 16 + j] = T(o3[e] / denom);
            }
        }
    }
"""

_nax_lock = threading.RLock()
_nax_kernel = None
_nax_probed = False
_nax_ok = False


def _get_nax_kernel():
    global _nax_kernel, _nax_probed, _nax_ok
    if _nax_probed:
        return _nax_kernel if _nax_ok else None
    with _nax_lock:
        if _nax_probed:
            return _nax_kernel if _nax_ok else None
        _nax_probed = True
        if mx.default_device() != mx.gpu or not is_nax_available():
            return None
        try:
            kernel = mx.fast.metal_kernel(
                name="omlx_hy4_sparse_mla_nax_packed_int8",
                input_names=[
                    "q",
                    "kv",
                    "idx",
                    "params",
                    "scale",
                    "q_pe",
                    "k_pe",
                    "sinks",
                    "left_pad",
                ],
                output_names=["out"],
                header=_NAX_HEADER,
                source=_NAX_PACKED_SRC,
            )
            # First-launch compile probe so unsupported Metal/MPP hosts fall back cleanly.
            # Use >=2 elements on every device buffer so MLX never promotes an input to constant space.
            probe_out = kernel(
                inputs=[
                    mx.zeros((1, 32, 2, LATENT_DIM), dtype=mx.bfloat16),
                    mx.zeros((1, 1, 2, ROW_BYTES), dtype=mx.uint8),
                    mx.zeros((1, 2, 2), dtype=mx.int32),
                    mx.array([2, 2, 2, 0, 32, 2], dtype=mx.int32),
                    mx.array([1.0], dtype=mx.float32),
                    mx.zeros((1, 32, 2, _D_PE), dtype=mx.bfloat16),
                    mx.zeros((1, 1, 2, _D_PE), dtype=mx.bfloat16),
                    mx.zeros((32,), dtype=mx.float32),
                    mx.zeros((2,), dtype=mx.int32),
                ],
                template=[("T", mx.bfloat16)],
                grid=(2 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, 32, 2, LATENT_DIM)],
                output_dtypes=[mx.bfloat16],
            )[0]
            mx.eval(probe_out)
            _nax_kernel = kernel
            _nax_ok = True
            return _nax_kernel
        except Exception as exc:
            logger.warning("Hy4 packed INT8 sparse MLA NAX probe failed: %s", exc)
            return None


def sparse_mla_attention_nax_packed(
    q_latent: mx.array,
    packed_kv: mx.array,
    topk_indices: mx.array,
    scale: float,
    *,
    q_pe: mx.array,
    k_pe: mx.array,
    sinks: mx.array,
    left_padding: mx.array | None = None,
    valid_k: int | None = None,
) -> mx.array | None:
    """Causal sparse MLA reading packed 516-byte INT8 latent KV in place (B >= 1)."""
    kernel = _get_nax_kernel()
    if kernel is None:
        return None
    if (
        q_latent.ndim != 4
        or packed_kv.ndim != 4
        or topk_indices.ndim != 4
        or q_pe.ndim != 4
        or k_pe.ndim != 4
        or packed_kv.dtype != mx.uint8
        or packed_kv.shape[-1] != ROW_BYTES
        or q_latent.dtype not in (mx.float16, mx.bfloat16)
        or q_latent.shape[0] != packed_kv.shape[0]
        or packed_kv.shape[1] != 1
        or topk_indices.shape[0] != q_latent.shape[0]
        or topk_indices.shape[1] != 1
        or q_latent.shape[-1] != LATENT_DIM
        or q_latent.shape[1] % _HEADS_PER_GROUP != 0
        or topk_indices.dtype not in (mx.int32, mx.uint32)
    ):
        return None
    batch, heads, length, _ = q_latent.shape
    kv_stride = packed_kv.shape[2]
    k_len = kv_stride if valid_k is None else int(valid_k)
    topk = topk_indices.shape[-1]
    if (
        length < 1
        or k_len < length
        or kv_stride < k_len
        or topk_indices.shape[2] != length
        or topk < 1
        or q_pe.shape != (batch, heads, length, _D_PE)
        or k_pe.shape != (batch, 1, kv_stride, _D_PE)
        or sinks.shape != (heads,)
    ):
        return None
    idx = topk_indices[:, 0]
    if idx.dtype != mx.int32:
        idx = idx.astype(mx.int32)
    lp = (
        mx.zeros((batch,), dtype=mx.int32)
        if left_padding is None
        else left_padding.astype(mx.int32).reshape(batch)
    )
    kv_in = mx.contiguous(packed_kv)
    pe_src = k_pe if k_pe.dtype == q_latent.dtype else k_pe.astype(q_latent.dtype)
    pe_in = mx.contiguous(pe_src)
    q_pe_src = q_pe if q_pe.dtype == q_latent.dtype else q_pe.astype(q_latent.dtype)
    params = mx.array([length, k_len, topk, k_len - length, heads, kv_stride], dtype=mx.int32)
    return kernel(
        inputs=[
            mx.contiguous(q_latent),
            kv_in,
            mx.contiguous(idx),
            params,
            mx.array([scale], mx.float32),
            mx.contiguous(q_pe_src),
            pe_in,
            mx.contiguous(sinks.astype(mx.float32)),
            lp,
        ],
        template=[("T", q_latent.dtype)],
        grid=(length * 256, heads // _HEADS_PER_GROUP, batch),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, heads, length, LATENT_DIM)],
        output_dtypes=[q_latent.dtype],
    )[0]
