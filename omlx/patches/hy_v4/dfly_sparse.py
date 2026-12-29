# SPDX-License-Identifier: Apache-2.0
"""Tensor-unit (NAX) zero-copy sparse MLA attention for DFly2 / DFly2.1 on M5.

Every row of a DFly draft block (width 1..8) attends to the same target top-k
history slots plus its own causal block keys, with learned sinks. Reading the
target ``KVCache`` rows directly through the shared index list avoids both the
5-layer ``kv[:, :, safe]`` gather copies and the ``2048 + width`` concat copies.

The 16x16 tensor-op layout and ``half`` hi/lo probability split follow
``omlx/patches/glm_moe_dsa/sparse_mla_nax.py``; up to 16 queries from the same
block (4 heads x 4 rows for width <= 4, 2 heads x 8 rows for width 5..8) share
one pass over the index list.
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import mlx.core as mx

from ...custom_kernels.nax import is_nax_available

_D_LATENT = 512
_D_PE = 64
_MAX_WIDTH = 8
_BLOCK_K = 128
_HG_PER_TG = 2


class SparseHistory(NamedTuple):
    """Un-gathered target cache reference for one DFly layer.

    ``latent`` and ``k_pe`` must be row-contiguous ``[1, 1, N, D]`` caches with
    ``strides[-1] == 1``; only slots in ``[first, min(end, N))`` are read.
    """

    latent: mx.array
    k_pe: mx.array
    index: mx.array
    first: int | mx.array
    end: int | mx.array


class SparseInt8History(NamedTuple):
    """Un-gathered INT8 target MLA cache reference for one DFly layer.

    ``q_latent`` is ``[1, 1, N, 512]`` int8, ``scales`` is ``[1, 1, N, 1]``
    per-token scale, and ``k_pe`` is ``[1, 1, N, 64]`` in the query dtype.
    """

    q_latent: mx.array
    scales: mx.array
    k_pe: mx.array
    index: mx.array
    first: int | mx.array
    end: int | mx.array


_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_SOURCE = r"""
    constexpr int D = 512;
    constexpr int DP = 64;
    constexpr int BK = 128;
    constexpr float LOG2E = 1.44269504088896341f;

    const int W = params[0];
    const int TOPK = params[1];
    const int cache_len = hist_latent_shape[2];
    const int first = max(first_arr[0], 0);
    const int end_pos = min(end_arr[0], cache_len);
    const float scale_log2 = scale_arr[0] * LOG2E;

    const int tg_h = int(threadgroup_position_in_grid.x);
    const int split = int(threadgroup_position_in_grid.y);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32 + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    constexpr int H_PER_HG = 16 / RPACK;
    const int h_base = (tg_h * HG_PER_TG + hg) * H_PER_HG;
    const int slot0 = fm;
    const int slot1 = fm + 8;
    const int qh0 = h_base + (slot0 / RPACK);
    const int qr_idx0 = slot0 % RPACK;
    const int qh1 = h_base + (slot1 / RPACK);
    const int qr_idx1 = slot1 % RPACK;
    const bool q_ok0 = (qr_idx0 < W) && (qh0 < HEADS);
    const bool q_ok1 = (qr_idx1 < W) && (qh1 < HEADS);
    const int q_off0 = q_ok0 ? (qh0 * W + qr_idx0) : 0;
    const int q_off1 = q_ok1 ? (qh1 * W + qr_idx1) : 0;

    threadgroup int sel[2][BK];
    threadgroup int live[2][BK / 32];
    threadgroup float red_max[HG_PER_TG][4][16];
    threadgroup float red_sum[HG_PER_TG][4][16];
    threadgroup half p_hi[HG_PER_TG][BK / 16][32 * 8];
    threadgroup half p_lo[HG_PER_TG][BK / 16][32 * 8];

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

    const float sink0 = (split == 0 && q_ok0) ? float(sinks[qh0]) : -INFINITY;
    const float sink1 = (split == 0 && q_ok1) ? float(sinks[qh1]) : -INFINITY;
    float m_run[2] = {
        isfinite(sink0) ? (sink0 * LOG2E) : -FLT_MAX,
        isfinite(sink1) ? (sink1 * LOG2E) : -FLT_MAX,
    };
    float l_run[2] = {
        isfinite(sink0) ? 1.0f : 0.0f,
        isfinite(sink1) ? 1.0f : 0.0f,
    };

    const device T* qr0 = q_latent + ulong(q_off0) * D + fn;
    const device T* qr1 = q_latent + ulong(q_off1) * D + fn;
    const device T* qp0 = q_pe + ulong(q_off0) * DP + fn;
    const device T* qp1 = q_pe + ulong(q_off1) * DP + fn;

    const int k_per_split = ((TOPK + NSPLITS - 1) / NSPLITS + BK - 1) / BK * BK;
    const int k_begin = split * k_per_split;
    const int k_end = min(TOPK, k_begin + k_per_split);
    const int n_hist_tiles = max(0, (k_end - k_begin + BK - 1) / BK);
    const bool do_own = (split == NSPLITS - 1);
    const int n_tiles = n_hist_tiles + (do_own ? 1 : 0);

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            int kp = -1;
            if (t < n_hist_tiles) {
                const int slot = k_begin + t * BK + int(tid);
                if (slot < k_end) {
                    const int idx = indices[slot];
                    if (idx >= first && idx < end_pos) {
                        kp = idx;
                    }
                }
            } else if (int(tid) < W) {
                // Encode own draft-block slot i as -2 - i (-1 stays invalid).
                kp = -2 - int(tid);
            }
            sel[b][tid] = kp;
            const bool any_live = simd_any(kp != -1);
            if (lane == 0) {
                live[b][sg] = any_live ? 1 : 0;
            }
        }
    };

    auto k_ptr_lat_own = [&](int kp) -> const device T* {
        return own_latent + ulong(-2 - kp) * D;
    };
    auto k_ptr_lat_hist = [&](int kp) -> const device KT* {
        return hist_latent + ulong(max(kp, 0)) * D;
    };
    auto k_ptr_pe = [&](int kp) -> const device T* {
        if (kp <= -2) return own_pe + ulong(-2 - kp) * DP;
        return hist_pe + ulong(max(kp, 0)) * DP;
    };

    if (n_tiles > 0) {
        stage(0, 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const bool is_own = (t == n_hist_tiles);
        const int tile_keys = is_own ? W : min(BK, k_end - (k_begin + t * BK));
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
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            const device T* pr[2][2];
            int kps_m[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const int kp = sel[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    kps_m[tn][i] = kp;
                    pr[tn][i] = k_ptr_pe(kp) + fn;
                }
            }
            if (is_own) {
                const device T* kr[2][2];
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        const int kp = kps_m[tn][i];
                        kr[tn][i] = (kp <= -2 ? k_ptr_lat_own(kp) : own_latent) + fn;
                    }
                }
                _Pragma("clang loop unroll_count(4)")
                for (short kk = 0; kk < D; kk += 16) {
                    vec<T, 4> qv0 = q_ok0 ? *(const device vec<T, 4>*)(qr0 + kk) : vec<T, 4>(T(0));
                    vec<T, 4> qv1 = q_ok1 ? *(const device vec<T, 4>*)(qr1 + kk) : vec<T, 4>(T(0));
                    for (short j = 0; j < 4; ++j) {
                        qa[j] = qv0[j];
                        qa[4 + j] = qv1[j];
                    }
                    for (short tn = 0; tn < 2; ++tn) {
                        for (short i = 0; i < 2; ++i) {
                            vec<T, 4> kv = *(const device vec<T, 4>*)(kr[tn][i] + kk);
                            for (short j = 0; j < 4; ++j) {
                                kb[tn * 8 + i * 4 + j] = kv[j];
                            }
                        }
                    }
                    qk_op.run(qa, kb, sc);
                }
            } else {
                const device KT* kr[2][2];
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        kr[tn][i] = k_ptr_lat_hist(kps_m[tn][i]) + fn;
                    }
                }
                _Pragma("clang loop unroll_count(4)")
                for (short kk = 0; kk < D; kk += 16) {
                    vec<T, 4> qv0 = q_ok0 ? *(const device vec<T, 4>*)(qr0 + kk) : vec<T, 4>(T(0));
                    vec<T, 4> qv1 = q_ok1 ? *(const device vec<T, 4>*)(qr1 + kk) : vec<T, 4>(T(0));
                    for (short j = 0; j < 4; ++j) {
                        qa[j] = qv0[j];
                        qa[4 + j] = qv1[j];
                    }
                    for (short tn = 0; tn < 2; ++tn) {
                        for (short i = 0; i < 2; ++i) {
                            if (QUANT) {
                                vec<char, 4> qkv = *(const device vec<char, 4>*)(kr[tn][i] + kk);
                                for (short j = 0; j < 4; ++j) {
                                    kb[tn * 8 + i * 4 + j] = T(float(qkv[j]));
                                }
                            } else {
                                vec<T, 4> kv = *(const device vec<T, 4>*)(kr[tn][i] + kk);
                                for (short j = 0; j < 4; ++j) {
                                    kb[tn * 8 + i * 4 + j] = kv[j];
                                }
                            }
                        }
                    }
                    qk_op.run(qa, kb, sc);
                }
                if (QUANT) {
                    for (short tn = 0; tn < 2; ++tn) {
                        for (short j = 0; j < 4; ++j) {
                            const int kp = sel[buf][j4 * 32 + tn * 16 + fn + j];
                            const float ks = (kp >= 0) ? float(hist_scales[kp]) : 0.0f;
                            sc[tn * 8 + j] *= ks;
                            sc[tn * 8 + 4 + j] *= ks;
                        }
                    }
                }
            }
            for (short kk = 0; kk < DP; kk += 16) {
                vec<T, 4> qv0 = q_ok0 ? *(const device vec<T, 4>*)(qp0 + kk) : vec<T, 4>(T(0));
                vec<T, 4> qv1 = q_ok1 ? *(const device vec<T, 4>*)(qp1 + kk) : vec<T, 4>(T(0));
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qv0[j];
                    qa[4 + j] = qv1[j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        vec<T, 4> kv = *(const device vec<T, 4>*)(pr[tn][i] + kk);
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = kv[j];
                        }
                    }
                }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][2][4];
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const int kp = sel[buf][j4 * 32 + tn * 16 + fn + j];
                ok[0][tn][j] = q_ok0 && ((kp >= 0) || (kp <= -2 && (-2 - kp) <= qr_idx0));
                ok[1][tn][j] = q_ok1 && ((kp >= 0) || (kp <= -2 && (-2 - kp) <= qr_idx1));
            }
        }
        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    m = ok[i][tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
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

        float factor[2], mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]),
                                max(red_max[hg][2][r], red_max[hg][3][r]));
            const float cand = m == -FLT_MAX ? -FLT_MAX : m * scale_log2;
            mnew[i] = max(m_run[i], cand);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h, lo;
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[i][tn][j]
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
            const float tsum = ((red_sum[hg][0][r] + red_sum[hg][1][r])
                              + red_sum[hg][2][r]) + red_sum[hg][3][r];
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
            if (is_own) {
                const device T* v0 = (kp0 <= -2 ? k_ptr_lat_own(kp0) : own_latent) + j4 * 128 + fn;
                const device T* v1 = (kp1 <= -2 ? k_ptr_lat_own(kp1) : own_latent) + j4 * 128 + fn;
                for (short np = 0; np < 4; ++np) {
                    for (short tn = 0; tn < 2; ++tn) {
                        vec<T, 4> vv0 = *(const device vec<T, 4>*)(v0 + np * 32 + tn * 16);
                        vec<T, 4> vv1 = *(const device vec<T, 4>*)(v1 + np * 32 + tn * 16);
                        for (short j = 0; j < 4; ++j) {
                            pb[tn * 8 + j] = vv0[j];
                            pb[tn * 8 + 4 + j] = vv1[j];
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
            } else {
                const device KT* v0 = k_ptr_lat_hist(kp0) + j4 * 128 + fn;
                const device KT* v1 = k_ptr_lat_hist(kp1) + j4 * 128 + fn;
                const T s0 = (QUANT && kp0 >= 0) ? T(float(hist_scales[kp0])) : T(1);
                const T s1 = (QUANT && kp1 >= 0) ? T(float(hist_scales[kp1])) : T(1);
                for (short np = 0; np < 4; ++np) {
                    for (short tn = 0; tn < 2; ++tn) {
                        if (QUANT) {
                            vec<char, 4> qv0 = *(const device vec<char, 4>*)(v0 + np * 32 + tn * 16);
                            vec<char, 4> qv1 = *(const device vec<char, 4>*)(v1 + np * 32 + tn * 16);
                            for (short j = 0; j < 4; ++j) {
                                pb[tn * 8 + j] = T(float(qv0[j])) * s0;
                                pb[tn * 8 + 4 + j] = T(float(qv1[j])) * s1;
                            }
                        } else {
                            vec<T, 4> vv0 = *(const device vec<T, 4>*)(v0 + np * 32 + tn * 16);
                            vec<T, 4> vv1 = *(const device vec<T, 4>*)(v1 + np * 32 + tn * 16);
                            for (short j = 0; j < 4; ++j) {
                                pb[tn * 8 + j] = vv0[j];
                                pb[tn * 8 + 4 + j] = vv1[j];
                            }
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
    }

    const int q_offs[2] = {q_off0, q_off1};
    const bool q_oks[2] = {q_ok0, q_ok1};
    const ulong hw = ulong(HEADS * W);
    for (short i = 0; i < 2; ++i) {
        if (!q_oks[i]) continue;
        if (NSPLITS == 1) {
            device T* orow = out + ulong(q_offs[i]) * D + j4 * 128 + fn;
            const float denom = l_run[i] > 0.0f ? l_run[i] : 1.0f;
            for (short tn = 0; tn < 2; ++tn) {
                vec<T, 4> v0, v1, v2, v3;
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    v0[j] = T(o0[e] / denom);
                    v1[j] = T(o1[e] / denom);
                    v2[j] = T(o2[e] / denom);
                    v3[j] = T(o3[e] / denom);
                }
                *(device vec<T, 4>*)(orow + tn * 16) = v0;
                *(device vec<T, 4>*)(orow + 32 + tn * 16) = v1;
                *(device vec<T, 4>*)(orow + 64 + tn * 16) = v2;
                *(device vec<T, 4>*)(orow + 96 + tn * 16) = v3;
            }
        } else {
            device PT* orow = out_p + (ulong(split) * hw + ulong(q_offs[i])) * D + j4 * 128 + fn;
            for (short tn = 0; tn < 2; ++tn) {
                vec<PT, 4> v0, v1, v2, v3;
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    v0[j] = PT(o0[e]);
                    v1[j] = PT(o1[e]);
                    v2[j] = PT(o2[e]);
                    v3[j] = PT(o3[e]);
                }
                *(device vec<PT, 4>*)(orow + tn * 16) = v0;
                *(device vec<PT, 4>*)(orow + 32 + tn * 16) = v1;
                *(device vec<PT, 4>*)(orow + 64 + tn * 16) = v2;
                *(device vec<PT, 4>*)(orow + 96 + tn * 16) = v3;
            }
            if (j4 == 0 && row_writer) {
                m_out[ulong(split) * hw + ulong(q_offs[i])] = m_run[i];
                l_out[ulong(split) * hw + ulong(q_offs[i])] = l_run[i];
            }
        }
    }
"""

_REDUCE = r"""
    constexpr int D = 512;
    const uint idx = thread_position_in_grid.x;
    const uint d4 = (idx % (D / 4)) * 4;
    const uint hr = idx / (D / 4);
    const uint hw = params[0];
    float m = -FLT_MAX;
    for (int s = 0; s < NSPLITS; ++s) {
        m = max(m, m_in[(size_t)s * hw + hr]);
    }
    float l = 0.0f;
    float4 o(0.0f);
    for (int s = 0; s < NSPLITS; ++s) {
        const float ls = l_in[(size_t)s * hw + hr];
        if (ls > 0.0f) {
            const float w = fast::exp2(m_in[(size_t)s * hw + hr] - m);
            l += ls * w;
            o += float4(*(const device vec<PT, 4>*)(o_in + ((size_t)s * hw + hr) * D + d4)) * w;
        }
    }
    *(device vec<T, 4>*)(out + (size_t)hr * D + d4) = vec<T, 4>(
        l > 0.0f ? (o / l) : float4(0.0f)
    );
"""

@cache
def _get_kernels():
    return (
        mx.fast.metal_kernel(
            name="hy4_dfly_sparse_mla_nax",
            input_names=[
                "q_latent",
                "q_pe",
                "hist_latent",
                "hist_scales",
                "hist_pe",
                "own_latent",
                "own_pe",
                "indices",
                "first_arr",
                "end_arr",
                "sinks",
                "scale_arr",
                "params",
            ],
            output_names=["out", "out_p", "m_out", "l_out"],
            header=_HEADER,
            source=_SOURCE,
        ),
        mx.fast.metal_kernel(
            name="hy4_dfly_sparse_mla_nax_reduce",
            input_names=["o_in", "m_in", "l_in", "params"],
            output_names=["out"],
            source=_REDUCE,
        ),
    )


def available() -> bool:
    """Whether the tensor-unit zero-copy DFly attention kernel can run here."""
    return mx.default_device() == mx.gpu and bool(is_nax_available())


def _as_index_scalar(value: int | mx.array) -> mx.array:
    if isinstance(value, mx.array):
        return value.reshape(1).astype(mx.int32)
    return mx.array([int(value)], dtype=mx.int32)


def attend_dfly_sparse(
    q_latent: mx.array,
    q_pe: mx.array,
    history: SparseHistory | SparseInt8History,
    own_latent: mx.array,
    own_pe: mx.array,
    sinks: mx.array,
    scale: float,
) -> mx.array | None:
    """Attend one DFly draft block over un-gathered BF16/FP16 or INT8 target KV."""
    if not available():
        return None
    is_int8 = isinstance(history, SparseInt8History)
    if is_int8:
        hist_latent, hist_scales, hist_pe, index, first, end = history
    else:
        hist_latent, hist_pe, index, first, end = history
        hist_scales = mx.zeros((1,), dtype=mx.bfloat16)
    dtype = q_latent.dtype
    if (
        dtype not in (mx.bfloat16, mx.float16)
        or q_pe.dtype != dtype
        or (hist_latent.dtype != mx.int8 if is_int8 else hist_latent.dtype != dtype)
        or (is_int8 and hist_scales.dtype not in (mx.bfloat16, mx.float16, mx.float32))
        or hist_pe.dtype != dtype
        or own_latent.dtype != dtype
        or own_pe.dtype != dtype
        or sinks.dtype != dtype
        or q_latent.ndim != 4
        or q_pe.ndim != 4
        or hist_latent.ndim != 4
        or (is_int8 and hist_scales.ndim != 4)
        or hist_pe.ndim != 4
        or own_latent.ndim != 4
        or own_pe.ndim != 4
        or index.ndim != 1
    ):
        return None
    batch, heads, width, d_lat = q_latent.shape
    topk = index.shape[0]
    if (
        batch != 1
        or heads < 1
        or not 1 <= width <= _MAX_WIDTH
        or d_lat != _D_LATENT
        or q_pe.shape != (1, heads, width, _D_PE)
        or hist_latent.shape[:2] != (1, 1)
        or hist_latent.shape[3] != _D_LATENT
        or (is_int8 and hist_scales.shape != (1, 1, hist_latent.shape[2], 1))
        or hist_pe.shape != (1, 1, hist_latent.shape[2], _D_PE)
        or own_latent.shape != (1, 1, width, _D_LATENT)
        or own_pe.shape != (1, 1, width, _D_PE)
        or sinks.shape != (heads,)
        or topk < 1
    ):
        return None

    rpack = 4 if width <= 4 else 8
    h_per_hg = 16 // rpack
    h_per_tg = h_per_hg * _HG_PER_TG
    tg_x = (heads + h_per_tg - 1) // h_per_tg
    threads = _HG_PER_TG * 128
    target_splits = 16 if width <= 4 else 8
    splits = max(1, min(target_splits, (topk + _BLOCK_K - 1) // _BLOCK_K))
    partial_dtype = mx.bfloat16 if dtype == mx.bfloat16 else mx.float32

    main_kernel, reduce_kernel = _get_kernels()
    inputs = [
        mx.contiguous(q_latent),
        mx.contiguous(q_pe),
        hist_latent,
        hist_scales,
        hist_pe,
        mx.contiguous(own_latent),
        mx.contiguous(own_pe),
        mx.contiguous(index.astype(mx.int32)),
        _as_index_scalar(first),
        _as_index_scalar(end),
        mx.contiguous(sinks),
        mx.array([float(scale)], dtype=mx.float32),
        mx.array([width, topk], dtype=mx.int32),
    ]
    template = [
        ("T", dtype),
        ("KT", mx.int8 if is_int8 else dtype),
        ("QUANT", 1 if is_int8 else 0),
        ("PT", partial_dtype),
        ("HEADS", heads),
        ("RPACK", rpack),
        ("HG_PER_TG", _HG_PER_TG),
        ("NSPLITS", splits),
    ]
    if splits == 1:
        out, _, _, _ = main_kernel(
            inputs=inputs,
            template=template,
            grid=(tg_x * threads, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(1, heads, width, _D_LATENT), (1,), (1,), (1,)],
            output_dtypes=[dtype, partial_dtype, mx.float32, mx.float32],
        )
        return out
    _, o_part, m_part, l_part = main_kernel(
        inputs=inputs,
        template=template,
        grid=(tg_x * threads, splits, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[
            (1,),
            (splits, heads, width, _D_LATENT),
            (splits, heads, width),
            (splits, heads, width),
        ],
        output_dtypes=[dtype, partial_dtype, mx.float32, mx.float32],
    )
    return reduce_kernel(
        inputs=[o_part, m_part, l_part, mx.array([heads * width], dtype=mx.int32)],
        template=[("T", dtype), ("PT", partial_dtype), ("NSPLITS", splits)],
        grid=(heads * width * (_D_LATENT // 4), 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, heads, width, _D_LATENT)],
        output_dtypes=[dtype],
    )[0]
