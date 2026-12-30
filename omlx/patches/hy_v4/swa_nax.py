# SPDX-License-Identifier: Apache-2.0
"""Tensor-unit (NAX) causal sliding-window attention (D=256) for Hy4.1 on M5.

Replaces the legacy SIMD ``block_mask_attention`` path on Hy4.1 Flash's 30
sliding-window layers (H=64, D=256, window=512), which ran at ~9.2 TFLOPS on
M5 Max 40c. This kernel skips every 128-key tile outside the causal sliding
window ``[q_abs - window + 1, q_abs]`` and executes both QK^T and PV on M5
tensor units (``mpp::tensor_ops::matmul2d``) with fp32 accumulation, learned
sinks, and matched-dtype probability tiles (``PT = T``; ~8e-5 mean diff vs
exact fp16 hi+lo split at ~3.1x the speed of ``block_mask_attention``).
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

_D = 256
_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

# 8 simdgroups per threadgroup: 2 query groups (qg = 0..1, 16 rows each ->
# BQ = 32 queries per TG) x 4 quarters (j4 = 0..3: 32 keys each in QK^T for
# BK = 128, and 64 dims each in PV for D = 256).
_SOURCE = """
    constexpr int D = 256;
    constexpr int BQ = 32;
    constexpr int BK = 128;
    const int L = params[0];
    const int Kn = params[1];
    const int W = params[2];
    const int q_off = params[3];
    const int H = params[4];
    const float scale_log2 = scale[0] * 1.44269504088896341f;

    const int q_tile = int(threadgroup_position_in_grid.x);
    const int head = int(threadgroup_position_in_grid.y);
    const int batch = int(threadgroup_position_in_grid.z);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int qg = int(sg) / 4;
    const int j4 = int(sg) % 4;

    const int q_base = q_tile * BQ;
    const int q_group0 = q_base + qg * 16;
    const int q_abs_tg_lo = q_off + q_base;
    const int q_abs_tg_hi = q_off + min(q_base + BQ, L) - 1;
    const int k_lo = max(0, q_abs_tg_lo - (W - 1));
    const int k_hi = min(Kn - 1, q_abs_tg_hi);

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    const int qr0_i = q_group0 + int(fm);
    const int qr1_i = q_group0 + int(fm) + 8;
    const bool r0_ok = qr0_i < L;
    const bool r1_ok = qr1_i < L;
    const int q_abs0 = q_off + qr0_i;
    const int q_abs1 = q_off + qr1_i;

    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup PT p_hi[2][BK / 16][32 * 8];
#if SPLIT_P
    threadgroup PT p_lo[2][BK / 16][32 * 8];
#endif

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<PT, T, float>();
#if SPLIT_P
    auto pm = pv_op.template get_left_input_cooperative_tensor<PT, T, float>();
#endif
    auto pb = pv_op.template get_right_input_cooperative_tensor<PT, T, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = o0;
    for (short e = 0; e < 16; ++e) {
        o0[e] = 0.0f;
        o1[e] = 0.0f;
    }

    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};
#if HAS_SINKS
    const float s_val = float(sinks[head]) * 1.44269504088896341f;
    m_run[0] = s_val;
    m_run[1] = s_val;
    l_run[0] = 1.0f;
    l_run[1] = 1.0f;
#endif

    const ulong bh = ulong(batch) * ulong(H) + ulong(head);
    const device T* q_head = q + bh * ulong(L) * D;
    const device T* k_head = k + bh * ulong(Kn) * D;
    const device T* v_head = v + bh * ulong(Kn) * D;
    const device T* qr0 = q_head + ulong(min(qr0_i, L - 1)) * D + fn;
    const device T* qr1 = q_head + ulong(min(qr1_i, L - 1)) * D + fn;

    const int t_start = (k_lo / BK) * BK;
    for (int t0 = t_start; t0 <= k_hi; t0 += BK) {
        auto qa = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) {
            sc[e] = 0.0f;
        }
        const int kj_base = t0 + j4 * 32;
        const bool quarter_live = kj_base <= k_hi && (kj_base + 31) >= k_lo;
        if (quarter_live) {
            const device T* kr0 = k_head + ulong(min(max(kj_base + int(fm), 0), Kn - 1)) * D + fn;
            const device T* kr1 = k_head + ulong(min(max(kj_base + int(fm) + 8, 0), Kn - 1)) * D + fn;
            const device T* kr2 = k_head + ulong(min(max(kj_base + 16 + int(fm), 0), Kn - 1)) * D + fn;
            const device T* kr3 = k_head + ulong(min(max(kj_base + 16 + int(fm) + 8, 0), Kn - 1)) * D + fn;
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < D; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qr0[kk + j];
                    qa[4 + j] = qr1[kk + j];
                }
                for (short j = 0; j < 4; ++j) {
                    kb[j] = kr0[kk + j];
                    kb[4 + j] = kr1[kk + j];
                    kb[8 + j] = kr2[kk + j];
                    kb[12 + j] = kr3[kk + j];
                }
                qk_op.run(qa, kb, sc);
            }
        }
        const bool full_inside = (kj_base >= (q_abs_tg_hi - (W - 1)))
            && ((kj_base + 31) <= q_abs_tg_lo)
            && ((kj_base + 31) < Kn)
            && r0_ok && r1_ok;
        bool ok[2][2][4];
        if (!full_inside) {
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    const int kp = kj_base + tn * 16 + int(fn) + j;
                    const bool k_ok = (kp >= 0) && (kp < Kn);
                    ok[0][tn][j] = r0_ok && k_ok && (kp <= q_abs0) && (q_abs0 - kp < W);
                    ok[1][tn][j] = r1_ok && k_ok && (kp <= q_abs1) && (q_abs1 - kp < W);
                }
            }
        }
        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            if (quarter_live) {
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        if (full_inside || ok[i][tn][j]) {
                            m = max(m, float(sc[tn * 8 + i * 4 + j]));
                        }
                    }
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[qg][j4][fm] = pmx[0];
            red_max[qg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[qg][0][r], red_max[qg][1][r]),
                                max(red_max[qg][2][r], red_max[qg][3][r]));
            const float cand = m == -FLT_MAX ? -FLT_MAX : m * scale_log2;
            mnew[i] = max(m_run[i], cand);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<PT, 8> h;
#if SPLIT_P
            vec<PT, 8> lo;
#endif
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    const float e = (quarter_live && (full_inside || ok[i][tn][j]))
                        ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i])
                        : 0.0f;
                    const PT hi = PT(e);
                    h[i * 4 + j] = hi;
#if SPLIT_P
                    lo[i * 4 + j] = PT(e - float(hi));
#endif
                    rs[i] += e;
                }
            }
            const int ks = j4 * 2 + tn;
            *(threadgroup vec<PT, 8>*)(&p_hi[qg][ks][lane * 8]) = h;
#if SPLIT_P
            *(threadgroup vec<PT, 8>*)(&p_lo[qg][ks][lane * 8]) = lo;
#endif
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[qg][j4][fm] = rs[0];
            red_sum[qg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f;
                o1[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float tsum = ((red_sum[qg][0][r] + red_sum[qg][1][r]) + red_sum[qg][2][r]) + red_sum[qg][3][r];
            l_run[i] = l_run[i] * factor[i] + tsum;
        }
        const int n_ks = min(BK / 16, (k_hi - t0 + 16) / 16);
        const int k_skip_front = max(0, (k_lo - t0) / 16);
        for (short ks = short(k_skip_front); ks < n_ks; ++ks) {
            const vec<PT, 8> h = *(const threadgroup vec<PT, 8>*)(&p_hi[qg][ks][lane * 8]);
#if SPLIT_P
            const vec<PT, 8> lo = *(const threadgroup vec<PT, 8>*)(&p_lo[qg][ks][lane * 8]);
#endif
            for (short e = 0; e < 8; ++e) {
                pa[e] = h[e];
#if SPLIT_P
                pm[e] = lo[e];
#endif
            }
            const int kp0 = min(max(t0 + ks * 16 + int(fm), 0), Kn - 1);
            const int kp1 = min(max(t0 + ks * 16 + int(fm) + 8, 0), Kn - 1);
            const device T* v0 = v_head + ulong(kp0) * D + j4 * 64 + fn;
            const device T* v1 = v_head + ulong(kp1) * D + j4 * 64 + fn;
            for (short j = 0; j < 4; ++j) {
                pb[j] = v0[j];
                pb[4 + j] = v1[j];
                pb[8 + j] = v0[16 + j];
                pb[12 + j] = v1[16 + j];
            }
            pv_op.run(pa, pb, o0);
#if SPLIT_P
            pv_op.run(pm, pb, o0);
#endif
            for (short j = 0; j < 4; ++j) {
                pb[j] = v0[32 + j];
                pb[4 + j] = v1[32 + j];
                pb[8 + j] = v0[48 + j];
                pb[12 + j] = v1[48 + j];
            }
            pv_op.run(pa, pb, o1);
#if SPLIT_P
            pv_op.run(pm, pb, o1);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device T* o_head = out + bh * ulong(L) * D;
    for (short i = 0; i < 2; ++i) {
        const int r = q_group0 + int(fm) + i * 8;
        if (r >= L) continue;
        device T* orow = o_head + ulong(r) * D + j4 * 64 + fn;
        const float denom = l_run[i] > 0.0f ? l_run[i] : 1.0f;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                orow[tn * 16 + j] = T(o0[e] / denom);
                orow[32 + tn * 16 + j] = T(o1[e] / denom);
            }
        }
    }
"""


@lru_cache(maxsize=16)
def _kernel(has_sinks: bool, split_p: bool, match_p_dtype: bool):
    inputs = ["q", "k", "v", "params", "scale"]
    if has_sinks:
        inputs.append("sinks")
    hdr = (
        _HEADER
        + f"#define HAS_SINKS {1 if has_sinks else 0}\n"
        + f"#define SPLIT_P {1 if split_p else 0}\n"
        + ("#define PT T\n" if match_p_dtype else "#define PT half\n")
    )
    return mx.fast.metal_kernel(
        name=f"omlx_hy4_swa_nax_s{int(has_sinks)}_p{int(split_p)}_m{int(match_p_dtype)}",
        input_names=inputs,
        output_names=["out"],
        header=hdr,
        source=_SOURCE,
    )


@lru_cache(maxsize=1)
def available() -> bool:
    try:
        from omlx.custom_kernels.nax import is_nax_available

        return bool(is_nax_available())
    except Exception:  # noqa: BLE001
        return False


def swa_attention_nax(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    scale: float,
    window: int,
    sinks: mx.array | None = None,
    *,
    q_offset: int | None = None,
    split_p: bool = False,
) -> mx.array | None:
    """Causal sliding-window attention on M5 tensor units for ``D == 256``.

    Shapes: ``queries [B, H, L, 256]``, ``keys/values [B, H, Kn, 256]``.
    Query ``i`` sits at absolute cache position ``q_offset + i`` (default
    ``Kn - L + i``) and attends to ``[pos - window + 1, pos]``.
    """
    if not available() or mx.default_device() != mx.gpu:
        return None
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return None
    b, h, length, d = queries.shape
    bk, hk, kn, dk = keys.shape
    if (
        d != _D
        or dk != _D
        or values.shape != keys.shape
        or b != bk
        or h != hk
        or length <= 0
        or kn <= 0
        or window <= 0
        or queries.dtype not in (mx.bfloat16, mx.float16)
        or keys.dtype != queries.dtype
        or values.dtype != queries.dtype
    ):
        return None
    if q_offset is None:
        q_offset = kn - length
    if q_offset < 0:
        return None
    q_c = mx.contiguous(queries)
    k_c = mx.contiguous(keys)
    v_c = mx.contiguous(values)
    params = mx.array([length, kn, int(window), int(q_offset), h], dtype=mx.int32)
    scale_arr = mx.array([float(scale)], dtype=mx.float32)
    has_sinks = sinks is not None
    inputs = [q_c, k_c, v_c, params, scale_arr]
    if has_sinks:
        inputs.append(mx.contiguous(sinks.astype(mx.float32)))
    tiles = (length + 31) // 32
    return _kernel(has_sinks, bool(split_p), not split_p)(
        inputs=inputs,
        template=[("T", queries.dtype)],
        grid=(tiles * 256, h, b),
        threadgroup=(256, 1, 1),
        output_shapes=[q_c.shape],
        output_dtypes=[queries.dtype],
    )[0]


# Split-operand variant: reads q_nope[B,H,L,192] + q_pe[B,H,L,64] and
# k_nope[B,H,Kn,192] + k_pe[B,1,Kn,64] directly without concatenating or
# broadcasting k_pe 64x (eliminates ~40 ms/chunk copy across 30 SWA layers).
_SPLIT_SOURCE = (
    _SOURCE.replace(
        "    const device T* q_head = q + bh * ulong(L) * D;\n"
        "    const device T* k_head = k + bh * ulong(Kn) * D;\n"
        "    const device T* v_head = v + bh * ulong(Kn) * D;\n"
        "    const device T* qr0 = q_head + ulong(min(qr0_i, L - 1)) * D + fn;\n"
        "    const device T* qr1 = q_head + ulong(min(qr1_i, L - 1)) * D + fn;",
        "    constexpr int DN = 192;\n"
        "    constexpr int DP = 64;\n"
        "    const device T* qn_head = q_nope + bh * ulong(L) * DN;\n"
        "    const device T* qp_head = q_pe + bh * ulong(L) * DP;\n"
        "    const device T* kn_head = k_nope + bh * ulong(Kn) * DN;\n"
        "    const device T* kp_head = k_pe + ulong(batch) * ulong(Kn) * DP;\n"
        "    const device T* v_head = v + bh * ulong(Kn) * D;\n"
        "    const ulong qr0_idx = ulong(min(qr0_i, L - 1));\n"
        "    const ulong qr1_idx = ulong(min(qr1_i, L - 1));\n"
        "    const device T* qnr0 = qn_head + qr0_idx * DN + fn;\n"
        "    const device T* qnr1 = qn_head + qr1_idx * DN + fn;\n"
        "    const device T* qpr0 = qp_head + qr0_idx * DP + fn;\n"
        "    const device T* qpr1 = qp_head + qr1_idx * DP + fn;",
    )
    .replace(
        "            const device T* kr0 = k_head + ulong(min(max(kj_base + int(fm), 0), Kn - 1)) * D + fn;\n"
        "            const device T* kr1 = k_head + ulong(min(max(kj_base + int(fm) + 8, 0), Kn - 1)) * D + fn;\n"
        "            const device T* kr2 = k_head + ulong(min(max(kj_base + 16 + int(fm), 0), Kn - 1)) * D + fn;\n"
        "            const device T* kr3 = k_head + ulong(min(max(kj_base + 16 + int(fm) + 8, 0), Kn - 1)) * D + fn;\n"
        '            _Pragma("clang loop unroll_count(4)")\n'
        "            for (short kk = 0; kk < D; kk += 16) {\n"
        "                for (short j = 0; j < 4; ++j) {\n"
        "                    qa[j] = qr0[kk + j];\n"
        "                    qa[4 + j] = qr1[kk + j];\n"
        "                }\n"
        "                for (short j = 0; j < 4; ++j) {\n"
        "                    kb[j] = kr0[kk + j];\n"
        "                    kb[4 + j] = kr1[kk + j];\n"
        "                    kb[8 + j] = kr2[kk + j];\n"
        "                    kb[12 + j] = kr3[kk + j];\n"
        "                }\n"
        "                qk_op.run(qa, kb, sc);\n"
        "            }",
        "            const ulong ki0 = ulong(min(max(kj_base + int(fm), 0), Kn - 1));\n"
        "            const ulong ki1 = ulong(min(max(kj_base + int(fm) + 8, 0), Kn - 1));\n"
        "            const ulong ki2 = ulong(min(max(kj_base + 16 + int(fm), 0), Kn - 1));\n"
        "            const ulong ki3 = ulong(min(max(kj_base + 16 + int(fm) + 8, 0), Kn - 1));\n"
        "            const device T* knr0 = kn_head + ki0 * DN + fn;\n"
        "            const device T* knr1 = kn_head + ki1 * DN + fn;\n"
        "            const device T* knr2 = kn_head + ki2 * DN + fn;\n"
        "            const device T* knr3 = kn_head + ki3 * DN + fn;\n"
        '            _Pragma("clang loop unroll_count(4)")\n'
        "            for (short kk = 0; kk < DN; kk += 16) {\n"
        "                for (short j = 0; j < 4; ++j) {\n"
        "                    qa[j] = qnr0[kk + j];\n"
        "                    qa[4 + j] = qnr1[kk + j];\n"
        "                }\n"
        "                for (short j = 0; j < 4; ++j) {\n"
        "                    kb[j] = knr0[kk + j];\n"
        "                    kb[4 + j] = knr1[kk + j];\n"
        "                    kb[8 + j] = knr2[kk + j];\n"
        "                    kb[12 + j] = knr3[kk + j];\n"
        "                }\n"
        "                qk_op.run(qa, kb, sc);\n"
        "            }\n"
        "            const device T* kpr0 = kp_head + ki0 * DP + fn;\n"
        "            const device T* kpr1 = kp_head + ki1 * DP + fn;\n"
        "            const device T* kpr2 = kp_head + ki2 * DP + fn;\n"
        "            const device T* kpr3 = kp_head + ki3 * DP + fn;\n"
        '            _Pragma("clang loop unroll_count(4)")\n'
        "            for (short kk = 0; kk < DP; kk += 16) {\n"
        "                for (short j = 0; j < 4; ++j) {\n"
        "                    qa[j] = qpr0[kk + j];\n"
        "                    qa[4 + j] = qpr1[kk + j];\n"
        "                }\n"
        "                for (short j = 0; j < 4; ++j) {\n"
        "                    kb[j] = kpr0[kk + j];\n"
        "                    kb[4 + j] = kpr1[kk + j];\n"
        "                    kb[8 + j] = kpr2[kk + j];\n"
        "                    kb[12 + j] = kpr3[kk + j];\n"
        "                }\n"
        "                qk_op.run(qa, kb, sc);\n"
        "            }",
    )
)


@lru_cache(maxsize=8)
def _split_kernel(has_sinks: bool):
    inputs = ["q_nope", "q_pe", "k_nope", "k_pe", "v", "params", "scale"]
    if has_sinks:
        inputs.append("sinks")
    hdr = (
        _HEADER
        + f"#define HAS_SINKS {1 if has_sinks else 0}\n"
        + "#define SPLIT_P 0\n"
        + "#define PT T\n"
    )
    return mx.fast.metal_kernel(
        name=f"omlx_hy4_swa_nax_split_s{int(has_sinks)}",
        input_names=inputs,
        output_names=["out"],
        header=hdr,
        source=_SPLIT_SOURCE,
    )


def swa_attention_nax_split(
    q_nope: mx.array,
    q_pe: mx.array,
    k_nope: mx.array,
    k_pe: mx.array,
    values: mx.array,
    scale: float,
    window: int,
    sinks: mx.array | None = None,
    *,
    q_offset: int | None = None,
) -> mx.array | None:
    """Split-operand ``swa_attention_nax`` for ``nope=192, pe=64, D_v=256``."""
    if not available() or mx.default_device() != mx.gpu:
        return None
    if q_nope.ndim != 4 or q_pe.ndim != 4 or k_nope.ndim != 4 or k_pe.ndim != 4 or values.ndim != 4:
        return None
    b, h, length, dn = q_nope.shape
    kn = k_nope.shape[2]
    if (
        dn != 192
        or q_pe.shape != (b, h, length, 64)
        or k_nope.shape != (b, h, kn, 192)
        or k_pe.shape != (b, 1, kn, 64)
        or values.shape != (b, h, kn, _D)
        or length <= 0
        or kn <= 0
        or window <= 0
        or q_nope.dtype not in (mx.bfloat16, mx.float16)
        or q_pe.dtype != q_nope.dtype
        or k_nope.dtype != q_nope.dtype
        or k_pe.dtype != q_nope.dtype
        or values.dtype != q_nope.dtype
    ):
        return None
    if q_offset is None:
        q_offset = kn - length
    if q_offset < 0:
        return None
    params = mx.array([length, kn, int(window), int(q_offset), h], dtype=mx.int32)
    scale_arr = mx.array([float(scale)], dtype=mx.float32)
    has_sinks = sinks is not None
    inputs = [
        mx.contiguous(q_nope),
        mx.contiguous(q_pe),
        mx.contiguous(k_nope),
        mx.contiguous(k_pe),
        mx.contiguous(values),
        params,
        scale_arr,
    ]
    if has_sinks:
        inputs.append(mx.contiguous(sinks.astype(mx.float32)))
    tiles = (length + 31) // 32
    return _split_kernel(has_sinks)(
        inputs=inputs,
        template=[("T", q_nope.dtype)],
        grid=(tiles * 256, h, b),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, h, length, _D)],
        output_dtypes=[q_nope.dtype],
    )[0]
