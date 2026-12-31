# SPDX-License-Identifier: Apache-2.0
"""Bias-free symmetric INT4 (g128, zero-point 8) routed MoE for Hy4.1 on M5.

Official ``Hy4.1-flash-INT4`` stores routed experts as 4-bit group-128 codes
with an implicit zero-point of 8 (``biases == -8 * scales``). Keeping ``biases``
materialized wastes 2.162 GiB of GPU memory and adds 1/3 extra scale/bias DRAM
traffic on every routed expert read.

This module provides:
- :class:`SymmetricInt4SwitchLinear`: holds ``weight`` (uint32) and ``scales``
  (bf16/fp16) only, saving 2.162 GiB GPU RAM across 41 MoE layers.
- Bias-free fused ``gate_up + ClampedSwiGLU`` and ``down`` Metal GEMV kernels
  for ``1 <= M <= 8`` (including ``M=1`` decode and DFly2.1 verify blocks).
- Bias-free SWAR-``v8`` ``W4A8 g128/g64`` NAX prefill kernels for ``M > 8``:
  - ``Stage A`` quantizes ``x`` per g128 group in ``v8`` order (no ``Ra``).
  - Fused ``gate_up`` applies ``ClampedSwiGLU``, computes per-g64 activation
    scales in registers via ``simd_shuffle_xor`` + 1 KiB threadgroup reduction,
    and writes ``int8`` ``h_q`` directly in ``v8`` order (no ``sa_R`` pass).
  - ``down`` reads ``h_q`` and ``sa_h`` with ``tile_idx`` on ``grid.x``
    (``BM=64, WN=2`` for ``R/E >= 32``, ``BM=32`` otherwise), reaching ~90 TOPS
    at ``M=4096`` on M5 Max (1.47x above the BF16 hardware peak, ~2x vs prod).
- Lossless ``A16`` prefill fallback using transient ``-8 * scales`` per
  projection (exact bitwise match to stock ``QuantizedSwitchLinear``).
"""

from __future__ import annotations

import logging
import math
import threading
from functools import cache

import mlx.core as mx
import mlx.nn as nn

from ...custom_kernels.nax import is_nax_available
from ...custom_kernels.quant_matmul import fast as quant_fast
from ..m5_gather_qmm_nax import (
    _MAX_EXPERTS,
    _MLX_MM_HEADERS,
    _read_mlx_headers,
    split_affine_swiglu,
)
from ..m5_gather_qmm_nax import _get_kernel as _get_nax_kernel
from ..moe_routes import sort_routes
from ..moe_verify_gather import pair_order
from .block_fp8 import resolve_parent

logger = logging.getLogger(__name__)

_INT4_ZERO_POINT = 8
_GROUP_SIZE = 128
_MAX_DECODE_ROWS = 8
_MAX_DECODE_ROWS_NON_NAX = 4
_MAX_K_GROUPS = 64  # meta_sg + meta_su = 2 * 64 * 64 * 2 B = 16 KiB

_w4a8_lock = threading.RLock()
_w4a8_kernels: tuple | None = None
_w4a8_failed = False
_dec_probe_lock = threading.RLock()
_dec_probed = False
_dec_probe_ok = False


@cache
def _is_nax_host() -> bool:
    return bool(is_nax_available())


def _symmetric_biases(scales: mx.array) -> mx.array:
    return mx.array(-float(_INT4_ZERO_POINT), dtype=scales.dtype) * scales


class SymmetricInt4SwitchLinear(nn.Module):
    """Quantized INT4 g128 switch linear without a persistent ``biases`` array."""

    def __init__(self, output_dims: int, input_dims: int, num_experts: int):
        super().__init__()
        self.weight = mx.zeros((num_experts, output_dims, input_dims // 8), dtype=mx.uint32)
        self.scales = mx.zeros(
            (num_experts, output_dims, input_dims // _GROUP_SIZE), dtype=mx.bfloat16
        )
        self.group_size = _GROUP_SIZE
        self.bits = 4
        self.mode = "sym4"
        self.use_w4a8: bool = False
        self.a8_min_tokens: int = 128
        self.freeze()

    @property
    def input_dims(self) -> int:
        return int(self.scales.shape[2]) * self.group_size

    @property
    def output_dims(self) -> int:
        return int(self.weight.shape[1])

    @property
    def num_experts(self) -> int:
        return int(self.weight.shape[0])

    def _has_sym4_metadata_dtype(self, dtype) -> bool:
        return (
            self.mode == "sym4"
            and self.bits == 4
            and self.group_size == _GROUP_SIZE
            and "bias" not in self
            and "biases" not in self
            and self["weight"].dtype == mx.uint32
            and self["scales"].dtype == dtype
        )

    def __call__(self, x, indices, sorted_indices: bool = False, block_plan=None):
        del block_plan
        scales = self["scales"]
        return mx.gather_qmm(
            x,
            self["weight"],
            scales,
            _symmetric_biases(scales),
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
            sorted_indices=sorted_indices,
        )


def install_sym4_experts(
    model: nn.Module,
    prefix: str,
    parts: dict[str, tuple[mx.array, mx.array]],
) -> bool:
    """Replace ``prefix.switch_mlp.{gate,up,down}_proj`` with bias-free modules."""
    if not isinstance(model, nn.Module):
        return False
    target_path = f"{prefix}.switch_mlp"
    parent, attr = resolve_parent(model, target_path)
    switch = getattr(parent, attr, None) if parent is not None and attr is not None else None
    if switch is None and not target_path.startswith("language_model."):
        parent, attr = resolve_parent(model, f"language_model.{target_path}")
        switch = getattr(parent, attr, None) if parent is not None and attr is not None else None
    if switch is None or "gate_up_proj" in switch:
        return False
    for _, (codes, scales) in parts.items():
        if (
            codes.ndim != 3
            or scales.ndim != 3
            or scales.dtype not in (mx.bfloat16, mx.float16)
            or codes.shape[0] != scales.shape[0]
            or codes.shape[1] != scales.shape[1]
            or codes.shape[2] * 8 != scales.shape[2] * _GROUP_SIZE
        ):
            return False
    for name, (codes, scales) in parts.items():
        num_experts, out_dim, packed_k = codes.shape
        mod = SymmetricInt4SwitchLinear(out_dim, packed_k * 8, num_experts)
        mod.scales = mx.zeros_like(scales)
        switch[name] = mod
    return True


def is_sym4_switch(switch) -> bool:
    """True when ``switch`` holds three bias-free ``SymmetricInt4SwitchLinear``s."""
    if "gate_up_proj" in switch or "oqh_experts" in switch:
        return False
    projs = switch.projections()
    return len(projs) == 3 and all(
        type(p) is SymmetricInt4SwitchLinear for p in projs
    )


# ---------------------------------------------------------------------------
# Decode / verify bias-free Metal GEMV kernels (1 <= M <= 8)
# ---------------------------------------------------------------------------

_SYM4_DEC_HEADER = r"""
using namespace metal;
constant constexpr int kVPT = 16;
constant constexpr int kBlock = 512;

template <typename T>
inline float load_x16(const device T* xp, thread float* xt) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(xp + i);
        const float f0 = float(v[0]), f1 = float(v[1]), f2 = float(v[2]), f3 = float(v[3]);
        s += (f0 + f1) + (f2 + f3);
        xt[i + 0] = f0;
        xt[i + 1] = f1 * (1.0f / 16.0f);
        xt[i + 2] = f2 * (1.0f / 256.0f);
        xt[i + 3] = f3 * (1.0f / 4096.0f);
    }
    return s;
}

inline float qdot_sym4_u2(uint2 w, const thread float* xt, float sc, float sum_x) {
    const uint16_t s0 = uint16_t(w.x & 0xffffu);
    const uint16_t s1 = uint16_t(w.x >> 16);
    const uint16_t s2 = uint16_t(w.y & 0xffffu);
    const uint16_t s3 = uint16_t(w.y >> 16);
    float acc = 0.0f;
    acc += xt[0] * (s0 & 0x000fu) + xt[1] * (s0 & 0x00f0u) + xt[2] * (s0 & 0x0f00u) + xt[3] * (s0 & 0xf000u);
    acc += xt[4] * (s1 & 0x000fu) + xt[5] * (s1 & 0x00f0u) + xt[6] * (s1 & 0x0f00u) + xt[7] * (s1 & 0xf000u);
    acc += xt[8] * (s2 & 0x000fu) + xt[9] * (s2 & 0x00f0u) + xt[10] * (s2 & 0x0f00u) + xt[11] * (s2 & 0xf000u);
    acc += xt[12] * (s3 & 0x000fu) + xt[13] * (s3 & 0x00f0u) + xt[14] * (s3 & 0x0f00u) + xt[15] * (s3 & 0xf000u);
    return sc * (acc - 8.0f * sum_x);
}
"""

_SYM4_DEC_GU_SRC = r"""
    constexpr int kWRow = K / 8;
    constexpr int kSRow = K / 128;
    const int p = USE_ORDER ? int(order[threadgroup_position_in_grid.y])
                            : int(threadgroup_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int out = int(threadgroup_position_in_grid.z) * (COLS * GROUPS) + sg * COLS;
    const size_t e = size_t(rhs[p]);
    const size_t row_off = e * size_t(N) + size_t(out);
    const device uint32_t* gwp = gw + row_off * size_t(kWRow) + size_t(lane * 2);
    const device uint32_t* uwp = uw + row_off * size_t(kWRow) + size_t(lane * 2);
    const device T* gsp = gs + row_off * size_t(kSRow) + size_t(lane >> 3);
    const device T* usp = us + row_off * size_t(kSRow) + size_t(lane >> 3);
    const device T* xp = x + size_t(p / TOP) * size_t(K) + size_t(lane * kVPT);

    float gate[COLS] = {0.0f};
    float up[COLS] = {0.0f};
    for (int k = 0; k < K; k += kBlock) {
        float xt[kVPT];
        const float sum_x = load_x16<T>(xp + k, xt);
        const int wk = k >> 3;
        const int sk = k >> 7;
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const uint2 wg = *reinterpret_cast<const device uint2*>(gwp + c * kWRow + wk);
            const uint2 wu = *reinterpret_cast<const device uint2*>(uwp + c * kWRow + wk);
            gate[c] += qdot_sym4_u2(wg, xt, float(gsp[c * kSRow + sk]), sum_x);
            up[c] += qdot_sym4_u2(wu, xt, float(usp[c * kSRow + sk]), sum_x);
        }
    }
    const float lim = limit[0];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const float g1 = simd_sum(gate[c]);
        const float u1 = simd_sum(up[c]);
        if (lane == 0) {
            const T g = metal::min(T(g1), T(lim));
            const T u = metal::min(metal::max(T(u1), T(-lim)), T(lim));
            const float a = 1.0f / (1.0f + metal::precise::exp(metal::abs(float(g))));
            const T sig = T((float(g) < 0.0f) ? a : 1.0f - a);
            y[size_t(p) * size_t(N) + size_t(out + c)] = T(T(g * sig) * u);
        }
    }
"""

_SYM4_DEC_DN_SRC = r"""
    constexpr int kWRow = K / 8;
    constexpr int kSRow = K / 128;
    const int p = USE_ORDER ? int(order[threadgroup_position_in_grid.y])
                            : int(threadgroup_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int out = int(threadgroup_position_in_grid.z) * (COLS * GROUPS) + sg * COLS;
    const size_t e = size_t(rhs[p]);
    const size_t row_off = e * size_t(N) + size_t(out);
    const device uint32_t* wp = dw + row_off * size_t(kWRow) + size_t(lane * 2);
    const device T* sp = ds + row_off * size_t(kSRow) + size_t(lane >> 3);
    const device T* xp = x + size_t(p) * size_t(K) + size_t(lane * kVPT);

    float acc[COLS] = {0.0f};
    for (int k = 0; k < K; k += kBlock) {
        float xt[kVPT];
        const float sum_x = load_x16<T>(xp + k, xt);
        const int wk = k >> 3;
        const int sk = k >> 7;
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const uint2 wv = *reinterpret_cast<const device uint2*>(wp + c * kWRow + wk);
            acc[c] += qdot_sym4_u2(wv, xt, float(sp[c * kSRow + sk]), sum_x);
        }
    }
    #pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const float v = simd_sum(acc[c]);
        if (lane == 0) {
            y[size_t(p) * size_t(N) + size_t(out + c)] = static_cast<T>(v);
        }
    }
"""


@cache
def _dec_gu_kernel():
    return mx.fast.metal_kernel(
        name="hy4_sym4_dec_gu",
        input_names=["x", "gw", "gs", "uw", "us", "rhs", "order", "limit"],
        output_names=["y"],
        header=_SYM4_DEC_HEADER,
        source=_SYM4_DEC_GU_SRC,
    )


@cache
def _dec_dn_kernel():
    return mx.fast.metal_kernel(
        name="hy4_sym4_dec_dn",
        input_names=["x", "dw", "ds", "rhs", "order"],
        output_names=["y"],
        header=_SYM4_DEC_HEADER,
        source=_SYM4_DEC_DN_SRC,
    )


@cache
def _limit_array(limit: float) -> mx.array:
    return mx.array([limit], dtype=mx.float32)


def _dec_kernels_available() -> bool:
    global _dec_probed, _dec_probe_ok
    if _dec_probed:
        return _dec_probe_ok and mx.default_device() == mx.gpu
    with _dec_probe_lock:
        if _dec_probed:
            return _dec_probe_ok and mx.default_device() == mx.gpu
        _dec_probed = True
        if mx.default_device() != mx.gpu:
            return False
        try:
            k_dim, n_dim = 512, 512
            x = mx.zeros((1, k_dim), dtype=mx.bfloat16)
            w = mx.zeros((1, n_dim, k_dim // 8), dtype=mx.uint32)
            s = mx.ones((1, n_dim, k_dim // _GROUP_SIZE), dtype=mx.bfloat16)
            rhs = mx.zeros((1,), dtype=mx.uint32)
            h = _dec_gu_kernel()(
                inputs=[x, w, s, w, s, rhs, rhs, _limit_array(7.0)],
                template=[
                    ("T", mx.bfloat16),
                    ("K", k_dim),
                    ("N", n_dim),
                    ("TOP", 1),
                    ("COLS", 1),
                    ("GROUPS", 4),
                    ("USE_ORDER", 0),
                ],
                grid=(128, 1, n_dim // 4),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, n_dim)],
                output_dtypes=[mx.bfloat16],
            )[0]
            y = _dec_dn_kernel()(
                inputs=[h, w, s, rhs, rhs],
                template=[
                    ("T", mx.bfloat16),
                    ("K", n_dim),
                    ("N", k_dim),
                    ("COLS", 2),
                    ("GROUPS", 4),
                    ("USE_ORDER", 0),
                ],
                grid=(128, 1, k_dim // 8),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, k_dim)],
                output_dtypes=[mx.bfloat16],
            )[0]
            mx.eval(y)
            _dec_probe_ok = True
        except Exception as exc:
            logger.warning("Hy4 sym4 decode Metal kernel probe failed: %s", exc)
            _dec_probe_ok = False
        return _dec_probe_ok


def w4a8_available() -> bool:
    """Whether the M5 NAX W4A8 MoE prefill kernels compiled and probed cleanly."""
    return _get_w4a8_kernels() is not None


def routed_experts_sym4(
    switch,
    routed: mx.array,
    indices: mx.array,
    scores: mx.array,
    limit: float,
    *,
    exact: bool = False,
):
    """Run bias-free symmetric INT4 routed experts for ``1 <= M <= 8``."""
    m = int(routed.shape[0])
    k = int(routed.shape[-1])
    max_rows = (
        _MAX_DECODE_ROWS if (exact or _is_nax_host()) else _MAX_DECODE_ROWS_NON_NAX
    )
    if (
        switch.training
        or not (1 <= m <= max_rows)
        or routed.dtype not in (mx.bfloat16, mx.float16)
        or not _dec_kernels_available()
        or not is_sym4_switch(switch)
        or limit is None
        or not math.isfinite(limit)
    ):
        return None
    gate, up, down = switch.gate_proj, switch.up_proj, switch.down_proj
    n = gate.output_dims
    if (
        up.output_dims != n
        or down.input_dims != n
        or down.output_dims != k
        or k % 512 != 0
        or n % 512 != 0
        or n % 8 != 0
        or k % 8 != 0
        or not all(p._has_sym4_metadata_dtype(routed.dtype) for p in (gate, up, down))
    ):
        return None

    top_k = int(indices.shape[-1])
    rhs = indices.astype(mx.uint32).reshape(-1)
    use_order = 1 if m > 1 else 0
    order = pair_order(rhs) if use_order else rhs
    cols_gu, groups_gu = (1, 4) if m == 1 else (2, 2)
    cols_dn, groups_dn = (2, 4)
    lim_arr = _limit_array(float(limit))

    hidden = _dec_gu_kernel()(
        inputs=[
            routed,
            gate["weight"],
            gate["scales"],
            up["weight"],
            up["scales"],
            rhs,
            order,
            lim_arr,
        ],
        template=[
            ("T", routed.dtype),
            ("K", k),
            ("N", n),
            ("TOP", top_k),
            ("COLS", cols_gu),
            ("GROUPS", groups_gu),
            ("USE_ORDER", use_order),
        ],
        grid=(32 * groups_gu, int(rhs.size), n // (cols_gu * groups_gu)),
        threadgroup=(32 * groups_gu, 1, 1),
        output_shapes=[(int(rhs.size), n)],
        output_dtypes=[routed.dtype],
    )[0]
    values = _dec_dn_kernel()(
        inputs=[hidden, down["weight"], down["scales"], rhs, order],
        template=[
            ("T", routed.dtype),
            ("K", n),
            ("N", k),
            ("COLS", cols_dn),
            ("GROUPS", groups_dn),
            ("USE_ORDER", use_order),
        ],
        grid=(32 * groups_dn, int(rhs.size), k // (cols_dn * groups_dn)),
        threadgroup=(32 * groups_dn, 1, 1),
        output_shapes=[(int(rhs.size), k)],
        output_dtypes=[routed.dtype],
    )[0]
    if (
        not exact
        and m > 1
        and scores.dtype == mx.float32
        and scores.shape[-1] in quant_fast.moe_weighted_sum_top_ks()
        and quant_fast.has_symbol("moe_weighted_sum")
    ):
        identity = mx.arange(int(rhs.size), dtype=mx.uint32)
        return quant_fast.moe_weighted_sum(
            values.reshape(int(rhs.size), 1, k), identity, scores
        )
    return values.reshape(*indices.shape, k)


# ---------------------------------------------------------------------------
# Prefill fused W4A8 g128/g64 NAX kernels (M > 8)
# ---------------------------------------------------------------------------

_STAGE_A_SRC = r"""
    const size_t t_rows = size_t(params[0]);
    const uint row = threadgroup_position_in_grid.x;
    const uint n_tg = threads_per_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const device T* xr = x + size_t(row) * K;
    device int8_t* qr = qa + size_t(row) * K;
    for (uint g = sg; g < KG; g += (n_tg >> 5)) {
        const uint base = g * 128 + lane * 4;
        const vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(xr + base);
        float f[4] = {float(v[0]), float(v[1]), float(v[2]), float(v[3])};
        float amax = metal::max(metal::max(metal::abs(f[0]), metal::abs(f[1])),
                                metal::max(metal::abs(f[2]), metal::abs(f[3])));
        amax = simd_max(amax);
        const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv_s = amax > 0.0f ? 127.0f / amax : 0.0f;
        if (lane == 0) {
            sa[size_t(g) * t_rows + row] = static_cast<bfloat>(s);
        }
        char4 me;
        me.x = static_cast<int8_t>(metal::clamp(metal::rint(f[0] * inv_s), -127.0f, 127.0f));
        me.y = static_cast<int8_t>(metal::clamp(metal::rint(f[1] * inv_s), -127.0f, 127.0f));
        me.z = static_cast<int8_t>(metal::clamp(metal::rint(f[2] * inv_s), -127.0f, 127.0f));
        me.w = static_cast<int8_t>(metal::clamp(metal::rint(f[3] * inv_s), -127.0f, 127.0f));
        const char4 pe = as_type<char4>(simd_shuffle_xor(as_type<uint32_t>(me), 1));
        const char4 out_q = (lane & 1) == 0
            ? char4(me.x, me.z, pe.x, pe.z)
            : char4(pe.y, pe.w, me.y, me.w);
        *reinterpret_cast<device uint32_t*>(qr + base) = as_type<uint32_t>(out_q);
    }
"""

_W4A8_HEADER_TAIL = r"""
using namespace metal;
using namespace mlx::steel;
constant constexpr int kFragM = 16;
constant constexpr int kFragN = 32;
constant constexpr int kFragK = 16;
constant constexpr int kElems = BaseNAXFrag::kElemsPerFrag;
constant constexpr int kDest = 2 * kElems;
constant constexpr int kG = 128;

inline char4 unpack_s4(uint32_t word_shifted) {
    return as_type<char4>(((word_shifted & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
}
"""

_W4A8_GU_SRC = r"""
    constexpr int TM = 2;
    constexpr int WN = 4;
    constexpr int BN_OUT = WN * 16;
    constexpr int kThreads = WM * WN * 32;
    constexpr int K_GROUPS = K / kG;
    constexpr int words_per_g = kG / 8;
    constexpr int w_row = K / 8;
    const size_t n_tok = size_t(shape_params[0]);
    const size_t r_total = size_t(shape_params[1]);

    const int tile_idx = int(threadgroup_position_in_grid.x);
    const int col_tile = int(threadgroup_position_in_grid.y);
    if (tile_idx >= int(tile_count[0])) return;
    const uint4 tile = *((const device uint4*)tiles + tile_idx);
    const int row_start = int(tile.x);
    const int expert = int(tile.y);
    const int tile_rows = int(tile.z);

    const int sgid = int(simdgroup_index_in_threadgroup);
    const int sg_m = sgid / WN;
    const int sg_n = sgid % WN;
    const int tl = int(thread_index_in_threadgroup);
    const int row_base = sg_m * (TM * kFragM);
    const int col_base = col_tile * BN_OUT + sg_n * kFragM;
    const short2 coord = BaseNAXFrag::get_coord();
    const int cx = int(coord.x) >> 2;

    threadgroup T meta_sg[K_GROUPS * 64];
    threadgroup T meta_su[K_GROUPS * 64];
    threadgroup float amax_tg[WM * 32][4];
    const size_t s_exp = size_t(expert) * size_t(N) * size_t(K_GROUPS);
    const device uint2* gs4 = reinterpret_cast<const device uint2*>(gs + s_exp);
    const device uint2* us4 = reinterpret_cast<const device uint2*>(us + s_exp);
    const int q4 = K_GROUPS / 4;
    const int total_s = 64 * q4;
    for (int e = tl; e < total_s; e += kThreads) {
        const int lr = e / q4;
        const int c = e - lr * q4;
        const int wr = col_tile * BN_OUT + lr;
        const size_t at = size_t(wr) * size_t(q4) + size_t(c);
        const vec<T, 4> vg = as_type<vec<T, 4>>(gs4[at]);
        const vec<T, 4> vu = as_type<vec<T, 4>>(us4[at]);
        STEEL_PRAGMA_UNROLL
        for (int k = 0; k < 4; ++k) {
            meta_sg[(c * 4 + k) * 64 + lr] = vg[k];
            meta_su[(c * 4 + k) * 64 + lr] = vu[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        kFragM, kFragN, kFragK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
        kFragM, kFragN, kFragK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();

    float Cf[TM][kDest];
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i)
        STEEL_PRAGMA_UNROLL
        for (int e = 0; e < kDest; ++e) Cf[i][e] = 0.0f;

    const int n_lane = col_base + int(coord.y);
    const size_t w_exp = size_t(expert) * size_t(N) * size_t(w_row);
    const device uint32_t* gbase = gw + w_exp + size_t(n_lane) * size_t(w_row);
    const device uint32_t* ubase = uw + w_exp + size_t(n_lane) * size_t(w_row);
    const int w_stride8 = 8 * w_row;
    const int lr0 = sg_n * kFragM + int(coord.x);

    int mt_row[TM][2];
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i)
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int ms = min(row_base + i * kFragM + r * 8 + int(coord.y), tile_rows - 1);
            mt_row[i][r] = int(rmap[row_start + ms]);
        }

    const bool active_sg = row_base < tile_rows;
    if (active_sg) {
        for (int g = 0; g < K_GROUPS; ++g) {
            STEEL_PRAGMA_UNROLL
            for (int gh = 0; gh < 2; ++gh) {
                uint2 wg[4];
                uint4 qa_v[2][2];
                const int a_off_g = g * kG + gh * 64 + cx * 16;
                STEEL_PRAGMA_UNROLL
                for (int q = 0; q < 4; ++q) {
                    const device uint32_t* wr = ((q >> 1) ? ubase : gbase)
                        + (q & 1) * w_stride8 + size_t(g) * words_per_g + gh * 8;
                    wg[q] = reinterpret_cast<const device uint2*>(wr)[cx];
                }
                STEEL_PRAGMA_UNROLL
                for (int hf = 0; hf < 2; ++hf)
                    STEEL_PRAGMA_UNROLL
                    for (int r = 0; r < 2; ++r)
                        qa_v[hf][r] = *reinterpret_cast<const device uint4*>(
                            qa + size_t(mt_row[hf][r]) * size_t(K) + size_t(a_off_g));
                STEEL_PRAGMA_UNROLL
                for (int t = 0; t < 4; ++t) {
                    STEEL_PRAGMA_UNROLL
                    for (int q = 0; q < 4; ++q) {
                        const int base = (q >> 1) * kElems + (q & 1) * 4;
                        const uint32_t word = wg[q][t >> 1];
                        const char4 quad = unpack_s4((t & 1) ? (word >> 4) : word);
                        ct_b[base + 0] = quad.x; ct_b[base + 1] = quad.y;
                        ct_b[base + 2] = quad.z; ct_b[base + 3] = quad.w;
                    }
                    STEEL_PRAGMA_UNROLL
                    for (int hf = 0; hf < 2; ++hf) {
                        STEEL_PRAGMA_UNROLL
                        for (int r = 0; r < 2; ++r) {
                            const char4 quad = as_type<char4>(qa_v[hf][r][t]);
                            ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y;
                            ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
                        }
                        if (gh == 0 && t == 0) {
                            if (hf == 0) op_set.run(ct_a, ct_b, acc0);
                            else op_set.run(ct_a, ct_b, acc1);
                        } else {
                            if (hf == 0) op.run(ct_a, ct_b, acc0);
                            else op.run(ct_a, ct_b, acc1);
                        }
                    }
                }
            }
            const vec<T, 4> svg = *reinterpret_cast<const threadgroup vec<T, 4>*>(meta_sg + g * 64 + lr0);
            const vec<T, 4> svu = *reinterpret_cast<const threadgroup vec<T, 4>*>(meta_su + g * 64 + lr0);
            float s_g[TM][2];
            STEEL_PRAGMA_UNROLL
            for (int i = 0; i < TM; ++i)
                STEEL_PRAGMA_UNROLL
                for (int r = 0; r < 2; ++r)
                    s_g[i][r] = float(sa[size_t(g) * n_tok + size_t(mt_row[i][r])]);
            STEEL_PRAGMA_UNROLL
            for (int e = 0; e < kDest; ++e) {
                const int r = (e & 7) >> 2;
                const float swc = float((e >> 3) ? svu[e & 3] : svg[e & 3]);
                Cf[0][e] = metal::fma(swc * s_g[0][r], float(acc0[e]), Cf[0][e]);
                Cf[1][e] = metal::fma(swc * s_g[1][r], float(acc1[e]), Cf[1][e]);
            }
        }
    }

    float h_val[TM][kElems];
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i) {
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
            float m = 0.0f;
            if (active_sg) {
                STEEL_PRAGMA_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const int e = r * 4 + j;
                    float g = metal::min(Cf[i][e], limit[0]);
                    float u = metal::clamp(Cf[i][e + kElems], -limit[0], limit[0]);
                    const float a = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
                    float hv = (g * (g < 0.0f ? a : 1.0f - a)) * u;
                    h_val[i][e] = hv;
                    m = metal::max(m, metal::abs(hv));
                }
                m = metal::max(m, simd_shuffle_xor(m, 1));
                m = metal::max(m, simd_shuffle_xor(m, 8));
            }
            if (cx == 0) {
                amax_tg[row_base + i * kFragM + r * 8 + int(coord.y)][sg_n] = m;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active_sg) return;
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i) {
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int ms = row_base + i * kFragM + r * 8 + int(coord.y);
            if (ms < tile_rows) {
                const float amax = metal::max(
                    metal::max(amax_tg[ms][0], amax_tg[ms][1]),
                    metal::max(amax_tg[ms][2], amax_tg[ms][3]));
                const float s_out = amax > 0.0f ? amax / 127.0f : 0.0f;
                const float inv_s = amax > 0.0f ? 127.0f / amax : 0.0f;
                const int m = row_start + ms;
                if (sg_n == 0 && cx == 0) {
                    sa_h[size_t(col_tile) * r_total + size_t(m)] = static_cast<bfloat>(s_out);
                }
                char4 me;
                me.x = static_cast<int8_t>(metal::clamp(metal::rint(h_val[i][r * 4 + 0] * inv_s), -127.0f, 127.0f));
                me.y = static_cast<int8_t>(metal::clamp(metal::rint(h_val[i][r * 4 + 1] * inv_s), -127.0f, 127.0f));
                me.z = static_cast<int8_t>(metal::clamp(metal::rint(h_val[i][r * 4 + 2] * inv_s), -127.0f, 127.0f));
                me.w = static_cast<int8_t>(metal::clamp(metal::rint(h_val[i][r * 4 + 3] * inv_s), -127.0f, 127.0f));
                const char4 pe = as_type<char4>(simd_shuffle_xor(as_type<uint32_t>(me), 1));
                const char4 out_q = (cx & 1) == 0
                    ? char4(me.x, me.z, pe.x, pe.z)
                    : char4(pe.y, pe.w, me.y, me.w);
                *reinterpret_cast<device uint32_t*>(
                    hq + size_t(m) * size_t(N) + size_t(col_base) + size_t(cx) * 4) = as_type<uint32_t>(out_q);
            }
        }
    }
"""

_W4A8_DN_SRC = r"""
    constexpr int TM = 2;
    constexpr int WN = 2;
    constexpr int BN = WN * kFragN;
    constexpr int kThreads = WM * WN * 32;
    constexpr int K_GROUPS = N / kG;
    constexpr int words_per_g = kG / 8;
    constexpr int w_row = N / 8;
    const size_t r_total = size_t(shape_params[0]);

    const int tile_idx = int(threadgroup_position_in_grid.x);
    const int col_tile = int(threadgroup_position_in_grid.y);
    if (tile_idx >= int(tile_count[0])) return;
    const uint4 tile = *((const device uint4*)tiles + tile_idx);
    const int row_start = int(tile.x);
    const int expert = int(tile.y);
    const int tile_rows = int(tile.z);

    const int sgid = int(simdgroup_index_in_threadgroup);
    const int sg_m = sgid / WN;
    const int sg_n = sgid % WN;
    const int row_base = sg_m * (TM * kFragM);
    const int tl = int(thread_index_in_threadgroup);
    const int col_base = col_tile * BN + sg_n * kFragN;
    const short2 coord = BaseNAXFrag::get_coord();
    const int cx = int(coord.x) >> 2;

    threadgroup T meta_s[K_GROUPS * BN];
    const size_t s_exp = size_t(expert) * size_t(K) * size_t(K_GROUPS);
    const device uint2* s4 = reinterpret_cast<const device uint2*>(ds + s_exp);
    const int q4 = K_GROUPS / 4;
    const int total_s = BN * q4;
    for (int e = tl; e < total_s; e += kThreads) {
        const int lr = e / q4;
        const int c = e - lr * q4;
        const int wr = col_tile * BN + lr;
        const vec<T, 4> vs = as_type<vec<T, 4>>(s4[size_t(wr) * size_t(q4) + size_t(c)]);
        STEEL_PRAGMA_UNROLL
        for (int k = 0; k < 4; ++k) {
            meta_s[(c * 4 + k) * BN + lr] = vs[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_base >= tile_rows) return;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        kFragM, kFragN, kFragK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
        kFragM, kFragN, kFragK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();

    float Cf[TM][kDest];
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i)
        STEEL_PRAGMA_UNROLL
        for (int e = 0; e < kDest; ++e) Cf[i][e] = 0.0f;

    const int n_lane = col_base + int(coord.y);
    const size_t w_exp = size_t(expert) * size_t(K) * size_t(w_row);
    const device uint32_t* wbase0 = dw + w_exp + size_t(n_lane) * size_t(w_row);
    const int w_stride8 = 8 * w_row;
    const device uint32_t* wbase1 = wbase0 + size_t(kFragM) * size_t(w_row);
    const int lr0 = sg_n * kFragN + int(coord.x);

    int m_row[TM][2];
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i)
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int ms = min(row_base + i * kFragM + r * 8 + int(coord.y), tile_rows - 1);
            m_row[i][r] = row_start + ms;
        }

    for (int g = 0; g < K_GROUPS; ++g) {
        const vec<T, 4> sv0 = *reinterpret_cast<const threadgroup vec<T, 4>*>(meta_s + g * BN + lr0);
        const vec<T, 4> sv1 = *reinterpret_cast<const threadgroup vec<T, 4>*>(meta_s + g * BN + lr0 + kFragM);
        STEEL_PRAGMA_UNROLL
        for (int gh = 0; gh < 2; ++gh) {
            uint2 wg[4];
            uint4 hq_v[2][2];
            const int a_off_g = g * kG + gh * 64 + cx * 16;
            STEEL_PRAGMA_UNROLL
            for (int q = 0; q < 4; ++q) {
                const device uint32_t* wr = ((q >> 1) ? wbase1 : wbase0)
                    + (q & 1) * w_stride8 + size_t(g) * words_per_g + gh * 8;
                wg[q] = reinterpret_cast<const device uint2*>(wr)[cx];
            }
            STEEL_PRAGMA_UNROLL
            for (int hf = 0; hf < 2; ++hf)
                STEEL_PRAGMA_UNROLL
                for (int r = 0; r < 2; ++r)
                    hq_v[hf][r] = *reinterpret_cast<const device uint4*>(
                        hq + size_t(m_row[hf][r]) * size_t(N) + size_t(a_off_g));
            STEEL_PRAGMA_UNROLL
            for (int t = 0; t < 4; ++t) {
                STEEL_PRAGMA_UNROLL
                for (int q = 0; q < 4; ++q) {
                    const int base = (q >> 1) * kElems + (q & 1) * 4;
                    const uint32_t word = wg[q][t >> 1];
                    const char4 quad = unpack_s4((t & 1) ? (word >> 4) : word);
                    ct_b[base + 0] = quad.x; ct_b[base + 1] = quad.y;
                    ct_b[base + 2] = quad.z; ct_b[base + 3] = quad.w;
                }
                STEEL_PRAGMA_UNROLL
                for (int hf = 0; hf < 2; ++hf) {
                    STEEL_PRAGMA_UNROLL
                    for (int r = 0; r < 2; ++r) {
                        const char4 quad = as_type<char4>(hq_v[hf][r][t]);
                        ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y;
                        ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
                    }
                    if (t == 0) {
                        if (hf == 0) op_set.run(ct_a, ct_b, acc0);
                        else op_set.run(ct_a, ct_b, acc1);
                    } else {
                        if (hf == 0) op.run(ct_a, ct_b, acc0);
                        else op.run(ct_a, ct_b, acc1);
                    }
                }
            }
            const int g64 = g * 2 + gh;
            float s_h[TM][2];
            STEEL_PRAGMA_UNROLL
            for (int i = 0; i < TM; ++i)
                STEEL_PRAGMA_UNROLL
                for (int r = 0; r < 2; ++r)
                    s_h[i][r] = float(sa_h[size_t(g64) * r_total + size_t(m_row[i][r])]);
            STEEL_PRAGMA_UNROLL
            for (int e = 0; e < kDest; ++e) {
                const int r = (e & 7) >> 2;
                const float swc = float((e >> 3) ? sv1[e & 3] : sv0[e & 3]);
                Cf[0][e] = metal::fma(swc * s_h[0][r], float(acc0[e]), Cf[0][e]);
                Cf[1][e] = metal::fma(swc * s_h[1][r], float(acc1[e]), Cf[1][e]);
            }
        }
    }

    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i) {
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int ms = row_base + i * kFragM + r * 8 + int(coord.y);
            if (ms < tile_rows) {
                const int m = row_start + ms;
                device T* dst = out + size_t(m) * size_t(K) + size_t(col_base) + size_t(coord.x);
                const int e0 = r * 4;
                const vec<T, 4> v0 = {T(Cf[i][e0]), T(Cf[i][e0+1]), T(Cf[i][e0+2]), T(Cf[i][e0+3])};
                const vec<T, 4> v1 = {T(Cf[i][e0+8]), T(Cf[i][e0+9]), T(Cf[i][e0+10]), T(Cf[i][e0+11])};
                *reinterpret_cast<device vec<T, 4>*>(dst) = v0;
                *reinterpret_cast<device vec<T, 4>*>(dst + kFragM) = v1;
            }
        }
    }
"""


def _get_w4a8_kernels():
    global _w4a8_kernels, _w4a8_failed
    if _w4a8_kernels is not None or _w4a8_failed:
        return _w4a8_kernels
    with _w4a8_lock:
        if _w4a8_kernels is not None or _w4a8_failed:
            return _w4a8_kernels
        if not is_nax_available():
            _w4a8_failed = True
            return None
        scan_k = _get_nax_kernel("scan")
        mlx_src = _read_mlx_headers(_MLX_MM_HEADERS)
        if scan_k is None or mlx_src is None:
            _w4a8_failed = True
            logger.warning("Hy4 sym4 W4A8: NAX headers or scan kernel unavailable")
            return None
        header = mlx_src + _W4A8_HEADER_TAIL
        try:
            k_sa = mx.fast.metal_kernel(
                name="hy4_sym4_w4a8_stage_a",
                input_names=["x", "params"],
                output_names=["qa", "sa"],
                source=_STAGE_A_SRC,
            )
            k_gu = mx.fast.metal_kernel(
                name="hy4_sym4_w4a8_gu_fused",
                input_names=[
                    "qa",
                    "sa",
                    "gw",
                    "gs",
                    "uw",
                    "us",
                    "rmap",
                    "tiles",
                    "tile_count",
                    "limit",
                    "shape_params",
                ],
                output_names=["hq", "sa_h"],
                header=header,
                source=_W4A8_GU_SRC,
            )
            k_dn = mx.fast.metal_kernel(
                name="hy4_sym4_w4a8_dn_g64",
                input_names=["hq", "sa_h", "dw", "ds", "tiles", "tile_count", "shape_params"],
                output_names=["out"],
                header=header,
                source=_W4A8_DN_SRC,
            )
            # First-launch compile probe: force Metal compilation before caching so
            # any MLX/Metal header incompatibility falls back cleanly to lossless A16.
            # Keep route buffers >= 8 KiB so MLX binds them in device address space.
            p_m, p_e, p_k, p_n, p_r = 4, 2, 512, 512, 2048
            p_kg = p_k // _GROUP_SIZE
            p_idx = mx.zeros((p_r,), dtype=mx.uint32)
            p_rmap = mx.zeros((p_r,), dtype=mx.uint32)
            p_max_tiles = (p_r + 31) // 32 + p_e
            p_tiles, p_tcount = scan_k(
                inputs=[p_idx, mx.array([p_r, p_e, p_max_tiles], dtype=mx.int32)],
                template=[("BM", 32), ("MAXE", p_e)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(p_max_tiles, 4), (1,)],
                output_dtypes=[mx.uint32, mx.uint32],
            )
            p_x = mx.zeros((p_m, p_k), dtype=mx.bfloat16)
            p_qa, p_sa = k_sa(
                inputs=[p_x, mx.array([p_m], dtype=mx.int32)],
                template=[("T", mx.bfloat16), ("K", p_k), ("KG", p_kg)],
                grid=(p_m * p_kg * 32, 1, 1),
                threadgroup=(p_kg * 32, 1, 1),
                output_shapes=[(p_m, p_k), (p_kg, p_m)],
                output_dtypes=[mx.int8, mx.bfloat16],
            )
            p_w = mx.zeros((p_e, p_n, p_k // 8), dtype=mx.uint32)
            p_s = mx.ones((p_e, p_n, p_kg), dtype=mx.bfloat16)
            p_hq, p_sah = k_gu(
                inputs=[
                    p_qa,
                    p_sa,
                    p_w,
                    p_s,
                    p_w,
                    p_s,
                    p_rmap,
                    p_tiles,
                    p_tcount,
                    mx.array([7.0], dtype=mx.float32),
                    mx.array([p_m, p_r], dtype=mx.int32),
                ],
                template=[("T", mx.bfloat16), ("WM", 1), ("K", p_k), ("N", p_n)],
                grid=(p_max_tiles * 128, p_n // 64, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(p_r, p_n), (p_n // 64, p_r)],
                output_dtypes=[mx.int8, mx.bfloat16],
            )
            p_out = k_dn(
                inputs=[
                    p_hq,
                    p_sah,
                    p_w,
                    p_s,
                    p_tiles,
                    p_tcount,
                    mx.array([p_r], dtype=mx.int32),
                ],
                template=[("T", mx.bfloat16), ("WM", 1), ("K", p_k), ("N", p_n)],
                grid=(p_max_tiles * 64, p_k // 64, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(p_r, p_k)],
                output_dtypes=[mx.bfloat16],
            )[0]
            mx.eval(p_out)
            _w4a8_kernels = (scan_k, k_sa, k_gu, k_dn)
            return _w4a8_kernels
        except Exception as exc:
            _w4a8_failed = True
            logger.warning("Hy4 sym4 W4A8 kernel build failed: %s", exc)
            return None


def _weighted_reduce(values: mx.array, inv_order: mx.array, indices: mx.array, scores: mx.array, dtype):
    r_total, k = values.shape
    if (
        scores.dtype == mx.float32
        and scores.shape[-1] in (6, 8, 16)
        and scores.shape[-1] in quant_fast.moe_weighted_sum_top_ks()
        and quant_fast.has_symbol("moe_weighted_sum")
    ):
        return quant_fast.moe_weighted_sum(
            values.reshape(r_total, 1, k), inv_order, scores
        ).astype(dtype)
    y = values[inv_order].reshape(*indices.shape, k)
    return (y * scores[..., None].astype(y.dtype)).sum(axis=-2)


def prefill_experts_sym4(
    switch,
    routed: mx.array,
    indices: mx.array,
    scores: mx.array,
    limit: float | None,
):
    """Run prefill (``M > 8``) for bias-free symmetric INT4 routed experts.

    Uses fused ``W4A8 g128/g64`` when ``gate.use_w4a8`` is enabled and
    eligible, otherwise falls back to exact bias-free ``A16`` (``split_affine_swiglu``
    plus ``gather_qmm`` using transient ``-8 * scales`` per projection).
    """
    m = int(routed.shape[0])
    k = int(routed.shape[-1])
    if (
        switch.training
        or m <= _MAX_DECODE_ROWS
        or routed.dtype not in (mx.bfloat16, mx.float16)
        or mx.default_device() != mx.gpu
        or not is_sym4_switch(switch)
    ):
        return None
    gate, up, down = switch.gate_proj, switch.up_proj, switch.down_proj
    e = gate.num_experts
    n = gate.output_dims
    if not (
        up.num_experts == down.num_experts == e
        and up.output_dims == n
        and down.input_dims == n
        and down.output_dims == k
        and all(p._has_sym4_metadata_dtype(routed.dtype) for p in (gate, up, down))
    ):
        return None

    r_total = int(indices.size)
    if r_total == 0:
        return None

    # Lossless A16 fallback uses transient -8 * scales per projection so we keep
    # zero persistent biases and exact bitwise parity with stock QuantizedSwitchLinear.
    k_groups = k // _GROUP_SIZE
    n_groups = n // _GROUP_SIZE
    use_w4a8 = (
        bool(gate.use_w4a8)
        and m >= max(int(gate.a8_min_tokens), 1)
        and limit is not None
        and math.isfinite(limit)
        and e <= _MAX_EXPERTS
        and k % _GROUP_SIZE == 0
        and n % _GROUP_SIZE == 0
        and k_groups % 4 == 0
        and n_groups % 4 == 0
        and 1 <= k_groups <= _MAX_K_GROUPS
        and 1 <= n_groups <= _MAX_K_GROUPS
        and r_total >= 4 * e
    )
    if use_w4a8:
        kernels = _get_w4a8_kernels()
        if kernels is not None:
            scan_k, k_sa, k_gu, k_dn = kernels
            _, row_map, idx, inv_order = sort_routes(routed[:, None, None, :], indices)
            idx_u = idx.astype(mx.uint32)
            rmap_u = row_map.astype(mx.uint32)
            wm = 2 if (r_total // max(e, 1)) >= 32 else 1
            bm = wm * 32
            max_tiles = (r_total + bm - 1) // bm + min(e, r_total)
            params = mx.array([r_total, e, max_tiles], dtype=mx.int32)
            tiles, tile_count = scan_k(
                inputs=[idx_u, params],
                template=[("BM", bm), ("MAXE", e)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(max_tiles, 4), (1,)],
                output_dtypes=[mx.uint32, mx.uint32],
            )
            n_sg_a = min(k_groups, 12)
            tg_a = n_sg_a * 32
            sa_params = mx.array([m], dtype=mx.int32)
            gu_params = mx.array([m, r_total], dtype=mx.int32)
            dn_params = mx.array([r_total], dtype=mx.int32)
            qa, sa = k_sa(
                inputs=[mx.contiguous(routed), sa_params],
                template=[("T", routed.dtype), ("K", k), ("KG", k_groups)],
                grid=(m * tg_a, 1, 1),
                threadgroup=(tg_a, 1, 1),
                output_shapes=[(m, k), (k_groups, m)],
                output_dtypes=[mx.int8, mx.bfloat16],
            )
            lim_arr = mx.array([float(limit)], dtype=mx.float32)
            hq, sa_h = k_gu(
                inputs=[
                    qa,
                    sa,
                    gate["weight"],
                    gate["scales"],
                    up["weight"],
                    up["scales"],
                    rmap_u,
                    tiles,
                    tile_count,
                    lim_arr,
                    gu_params,
                ],
                template=[
                    ("T", routed.dtype),
                    ("WM", wm),
                    ("K", k),
                    ("N", n),
                ],
                grid=(max_tiles * (wm * 128), n // 64, 1),
                threadgroup=(wm * 128, 1, 1),
                output_shapes=[(r_total, n), (n // 64, r_total)],
                output_dtypes=[mx.int8, mx.bfloat16],
            )
            values = k_dn(
                inputs=[hq, sa_h, down["weight"], down["scales"], tiles, tile_count, dn_params],
                template=[
                    ("T", routed.dtype),
                    ("WM", wm),
                    ("K", k),
                    ("N", n),
                ],
                grid=(max_tiles * (wm * 64), k // 64, 1),
                threadgroup=(wm * 64, 1, 1),
                output_shapes=[(r_total, k)],
                output_dtypes=[routed.dtype],
            )[0]
            return _weighted_reduce(values, inv_order, indices, scores, routed.dtype)

    if limit is not None and math.isfinite(limit) and r_total // max(e, 1) >= 16 and k % 64 == 0:
        x_tok, row_map, idx, inv_order = sort_routes(routed[:, None, None, :], indices)
        idx_u = idx.astype(mx.uint32)
        rmap_u = row_map.astype(mx.uint32)
        gs, us = gate["scales"], up["scales"]
        h = split_affine_swiglu(
            x_tok,
            (gate["weight"], gs, _symmetric_biases(gs)),
            (up["weight"], us, _symmetric_biases(us)),
            idx_u,
            rmap_u,
            limit,
            bits=4,
            group_size=_GROUP_SIZE,
        )
        if h is not None:
            ds = down["scales"]
            y = mx.gather_qmm(
                h,
                down["weight"],
                ds,
                _symmetric_biases(ds),
                rhs_indices=idx,
                transpose=True,
                group_size=_GROUP_SIZE,
                bits=4,
                mode="affine",
                sorted_indices=True,
            )
            return _weighted_reduce(
                y.reshape(r_total, k), inv_order, indices, scores, routed.dtype
            )
    return None
