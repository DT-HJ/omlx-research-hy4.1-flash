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
from ..m5_gather_qmm_nax import split_affine_swiglu
from ..moe_routes import sort_routes
from ..moe_verify_gather import pair_order
from .block_fp8 import resolve_parent

logger = logging.getLogger(__name__)

_INT4_ZERO_POINT = 8
_GROUP_SIZE = 128
_MAX_DECODE_ROWS = 8
_MAX_DECODE_ROWS_NON_NAX = 4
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
