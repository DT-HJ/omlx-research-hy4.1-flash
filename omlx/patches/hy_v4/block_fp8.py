# SPDX-License-Identifier: Apache-2.0
"""Native 128x128 block-FP8 (E4M3FN) linear layer for Hy4.1 on M5/Metal.

Official ``Hy4.1-flash-INT4`` stores 123 backbone attention projections
(3.883 GiB) and 30 DFly2.1 projections (0.669 GiB) as ``F8_E4M3`` with BF16
``[ceil(N/128), ceil(K/128)]`` block scales (plus an optional 0.346 GiB
``dfly_lm_head``). Dequantizing these to BF16 at load time wastes +4.552 GiB
of unified memory and doubles decode/verify DRAM reads (+4.17 GB/tok at M=1,
+4.89 GB/cycle with DFly2.1).

``BlockFP8Linear`` keeps the raw ``uint8`` E4M3 weights and BF16 block scales:
- For ``1 <= M <= 8`` (decode and DFly2.1 verify), a 2-cap Metal QMV kernel
  (``M_CAP=1`` and ``M_CAP=4``) reads ``uint8`` directly with a 256-entry exact
  constant LUT (~1.3-2.0x faster than BF16 on M4/M5 Max, FP32 accumulation).
- For ``M > 8`` (prefill), a vectorized ``uint4`` Metal LUT kernel expands
  one layer's weights into a short-lived BF16 buffer fed straight into MLX's
  NAX GEMM (~56-60 TFLOPS, bit-identical to ``dequantize_block_fp8``, zero
  persistent BF16 weight RAM).
"""

from __future__ import annotations

import logging
import threading
from functools import cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...custom_kernels.nax import is_nax_available

logger = logging.getLogger(__name__)

_BLOCK = 128
_MAX_QMV_ROWS_NAX = 8
_MAX_QMV_ROWS_NON_NAX = 4

_probe_lock = threading.RLock()
_probed = False
_probe_ok = False


@cache
def _is_nax_host() -> bool:
    return bool(is_nax_available())


@cache
def _e4m3_lut_header() -> str:
    raw = mx.arange(256, dtype=mx.uint8)
    vals = np.array(mx.from_fp8(raw, dtype=mx.float32).tolist(), dtype=np.float32)
    parts = []
    for v in vals:
        if not np.isfinite(v):
            parts.append("0.0f")
        else:
            s = f"{float(v):.9g}"
            if "." not in s and "e" not in s and "E" not in s:
                s += ".0"
            parts.append(s + "f")
    return "constant constexpr float kE4M3[256] = { " + ", ".join(parts) + " };\n"


@cache
def _dq_kernel():
    return mx.fast.metal_kernel(
        name="omlx_hy4_block_fp8_dq_bf16",
        input_names=["w", "scales", "params"],
        output_names=["out"],
        header=_e4m3_lut_header(),
        source=r"""
    const int N = params[0];
    const int K = params[1];
    const int Kblk = K >> 7;
    const uint col16 = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const int k0 = int(col16) * 16;
    if (int(row) >= N || k0 >= K) return;
    const float sc = float(scales[ulong(row >> 7) * Kblk + (k0 >> 7)]);
    const uint4 p = *(const device uint4*)(w + ulong(row) * K + k0);
    const uchar4 b0 = as_type<uchar4>(p.x);
    const uchar4 b1 = as_type<uchar4>(p.y);
    const uchar4 b2 = as_type<uchar4>(p.z);
    const uchar4 b3 = as_type<uchar4>(p.w);
    vec<bfloat16_t, 8> o0, o1;
    o0[0] = bfloat16_t(kE4M3[b0.x] * sc);
    o0[1] = bfloat16_t(kE4M3[b0.y] * sc);
    o0[2] = bfloat16_t(kE4M3[b0.z] * sc);
    o0[3] = bfloat16_t(kE4M3[b0.w] * sc);
    o0[4] = bfloat16_t(kE4M3[b1.x] * sc);
    o0[5] = bfloat16_t(kE4M3[b1.y] * sc);
    o0[6] = bfloat16_t(kE4M3[b1.z] * sc);
    o0[7] = bfloat16_t(kE4M3[b1.w] * sc);
    o1[0] = bfloat16_t(kE4M3[b2.x] * sc);
    o1[1] = bfloat16_t(kE4M3[b2.y] * sc);
    o1[2] = bfloat16_t(kE4M3[b2.z] * sc);
    o1[3] = bfloat16_t(kE4M3[b2.w] * sc);
    o1[4] = bfloat16_t(kE4M3[b3.x] * sc);
    o1[5] = bfloat16_t(kE4M3[b3.y] * sc);
    o1[6] = bfloat16_t(kE4M3[b3.z] * sc);
    o1[7] = bfloat16_t(kE4M3[b3.w] * sc);
    device bfloat16_t* dst = out + ulong(row) * K + k0;
    *(device vec<bfloat16_t, 8>*)(dst) = o0;
    *(device vec<bfloat16_t, 8>*)(dst + 8) = o1;
""",
    )


@cache
def _qmv_kernel(m_cap: int, rps: int):
    nsg = 8
    hdr = (
        _e4m3_lut_header()
        + f"#define M_CAP {m_cap}\n#define RPS {rps}\n#define NSG {nsg}\n"
    )
    src = r"""
    const int K = params[0];
    const int N = params[1];
    const int M = params[2];
    const int Kblk = K >> 7;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int n_base = int(threadgroup_position_in_grid.x) * (NSG * RPS) + int(sg) * RPS;
    const int m_base = int(threadgroup_position_in_grid.y) * M_CAP;
    if (n_base >= N) return;
    const int lane_k0 = int(lane) * 16;
    const int sub_blk = int(lane) >> 3;
    const ulong s_row = ulong(n_base >> 7) * Kblk;
    const device T* xp[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        const int mi = m_base + m;
        xp[m] = x + ulong(mi < M ? mi : (M - 1)) * K + lane_k0;
    }
    float acc[M_CAP][RPS];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m)
        #pragma unroll
        for (int r = 0; r < RPS; ++r)
            acc[m][r] = 0.0f;
    for (int k = 0; k < K; k += 512) {
        const float sc = float(scales[s_row + (k >> 7) + sub_blk]);
        const device uchar* wp_base = w + ulong(n_base) * K + k + lane_k0;
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            const uint4 packed = *(const device uint4*)(wp_base + ulong(r) * K);
            const uchar4 b0 = as_type<uchar4>(packed.x);
            const uchar4 b1 = as_type<uchar4>(packed.y);
            const uchar4 b2 = as_type<uchar4>(packed.z);
            const uchar4 b3 = as_type<uchar4>(packed.w);
            float wf[16];
            wf[0] = kE4M3[b0.x]; wf[1] = kE4M3[b0.y]; wf[2] = kE4M3[b0.z]; wf[3] = kE4M3[b0.w];
            wf[4] = kE4M3[b1.x]; wf[5] = kE4M3[b1.y]; wf[6] = kE4M3[b1.z]; wf[7] = kE4M3[b1.w];
            wf[8] = kE4M3[b2.x]; wf[9] = kE4M3[b2.y]; wf[10] = kE4M3[b2.z]; wf[11] = kE4M3[b2.w];
            wf[12] = kE4M3[b3.x]; wf[13] = kE4M3[b3.y]; wf[14] = kE4M3[b3.z]; wf[15] = kE4M3[b3.w];
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                const vec<T, 8> v0 = *(const device vec<T, 8>*)(xp[m] + k);
                const vec<T, 8> v1 = *(const device vec<T, 8>*)(xp[m] + k + 8);
                float d = (float(v0[0]) * wf[0] + float(v0[1]) * wf[1])
                        + (float(v0[2]) * wf[2] + float(v0[3]) * wf[3])
                        + (float(v0[4]) * wf[4] + float(v0[5]) * wf[5])
                        + (float(v0[6]) * wf[6] + float(v0[7]) * wf[7])
                        + (float(v1[0]) * wf[8] + float(v1[1]) * wf[9])
                        + (float(v1[2]) * wf[10] + float(v1[3]) * wf[11])
                        + (float(v1[4]) * wf[12] + float(v1[5]) * wf[13])
                        + (float(v1[6]) * wf[14] + float(v1[7]) * wf[15]);
                acc[m][r] += sc * d;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        const int mi = m_base + m;
        if (mi < M) {
            #pragma unroll
            for (int r = 0; r < RPS; ++r) {
                const float val = simd_sum(acc[m][r]);
                if (lane == 0) out[ulong(mi) * N + n_base + r] = T(val);
            }
        }
    }
"""
    return mx.fast.metal_kernel(
        name=f"omlx_hy4_block_fp8_qmv_c{m_cap}_r{rps}",
        input_names=["x", "w", "scales", "params"],
        output_names=["out"],
        header=hdr,
        source=src,
    )


@cache
def _shape_params(k: int, n: int, m: int = 0) -> mx.array:
    if m:
        return mx.array([k, n, m], dtype=mx.int32)
    return mx.array([k, n], dtype=mx.int32)


def _kernels_available() -> bool:
    global _probed, _probe_ok
    if _probed:
        return _probe_ok and mx.default_device() == mx.gpu
    with _probe_lock:
        if _probed:
            return _probe_ok and mx.default_device() == mx.gpu
        _probed = True
        if mx.default_device() != mx.gpu:
            return False
        try:
            w = mx.zeros((128, 512), dtype=mx.uint8)
            s = mx.ones((1, 4), dtype=mx.bfloat16)
            x1 = mx.zeros((1, 512), dtype=mx.bfloat16)
            x2 = mx.zeros((2, 512), dtype=mx.bfloat16)
            dq = _dq_kernel()(
                inputs=[w, s, _shape_params(128, 512)],
                grid=(512 // 16, 128, 1),
                threadgroup=(32, 4, 1),
                output_shapes=[(128, 512)],
                output_dtypes=[mx.bfloat16],
            )[0]
            q1 = _qmv_kernel(1, 4)(
                inputs=[x1, w, s, _shape_params(512, 128, 1)],
                template=[("T", mx.bfloat16)],
                grid=(4 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, 128)],
                output_dtypes=[mx.bfloat16],
            )[0]
            q2 = _qmv_kernel(4, 4)(
                inputs=[x2, w, s, _shape_params(512, 128, 2)],
                template=[("T", mx.bfloat16)],
                grid=(4 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(2, 128)],
                output_dtypes=[mx.bfloat16],
            )[0]
            mx.eval(dq, q1, q2)
            _probe_ok = True
        except Exception as exc:
            logger.warning("Hy4 BlockFP8 Metal kernel probe failed: %s", exc)
            _probe_ok = False
        return _probe_ok


def dequant_fast_bf16(weight: mx.array, scale: mx.array) -> mx.array:
    """Fast LUT expansion of ``[N, K]`` E4M3 + BF16 ``[N/128, K/128]`` scales."""
    if not _kernels_available():
        return _dequant_fallback(weight, scale)
    n, k = weight.shape
    params = _shape_params(n, k)
    return _dq_kernel()(
        inputs=[mx.contiguous(weight), mx.contiguous(scale.astype(mx.bfloat16)), params],
        grid=(k // 16, n, 1),
        threadgroup=(min(64, k // 16), 4, 1),
        output_shapes=[(n, k)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _dequant_fallback(weight: mx.array, scale: mx.array) -> mx.array:
    rows, cols = weight.shape
    pad_r, pad_c = (-rows) % _BLOCK, (-cols) % _BLOCK
    w = mx.from_fp8(weight, dtype=mx.float32)
    if pad_r or pad_c:
        w = mx.pad(w, [(0, pad_r), (0, pad_c)])
    w = w.reshape(
        (rows + pad_r) // _BLOCK, _BLOCK, (cols + pad_c) // _BLOCK, _BLOCK
    )
    w = w * scale.astype(mx.float32)[:, None, :, None]
    return w.reshape(rows + pad_r, cols + pad_c)[:rows, :cols].astype(mx.bfloat16)


class BlockFP8Linear(nn.Module):
    """Bias-free linear storing 128x128 block-quantized E4M3 weights natively."""

    def __init__(self, output_dims: int, input_dims: int):
        super().__init__()
        self.input_dims = int(input_dims)
        self.output_dims = int(output_dims)
        n_blk = (output_dims + _BLOCK - 1) // _BLOCK
        k_blk = (input_dims + _BLOCK - 1) // _BLOCK
        self.weight = mx.zeros((output_dims, input_dims), dtype=mx.uint8)
        self.weight_scale = mx.ones((n_blk, k_blk), dtype=mx.bfloat16)
        self.use_w8a8: bool = False
        self.a8_min_tokens: int = 128
        self._a8_call = None

    @property
    def scales(self) -> mx.array:
        return self.weight_scale

    def w8a8_active(self) -> bool:
        return bool(self.use_w8a8 and callable(self._a8_call))

    def _is_qmv_aligned(self, x: mx.array) -> bool:
        n, k = self.weight.shape
        return (
            _kernels_available()
            and x.dtype in (mx.bfloat16, mx.float16)
            and n % _BLOCK == 0
            and k % 512 == 0
            and self.weight.dtype == mx.uint8
            and self.weight_scale.dtype == mx.bfloat16
        )

    def _qmv_forward(self, x: mx.array, m: int) -> mx.array:
        n, k = self.weight.shape
        lead = x.shape[:-1]
        x2d = mx.contiguous(x.reshape(m, k))
        params = _shape_params(k, n, m)
        m_cap = 1 if m == 1 else 4
        rps = 4
        tgs_x = (n + 8 * rps - 1) // (8 * rps)
        tgs_y = (m + m_cap - 1) // m_cap
        y = _qmv_kernel(m_cap, rps)(
            inputs=[x2d, self.weight, self.weight_scale, params],
            template=[("T", x.dtype)],
            grid=(tgs_x * 256, tgs_y, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[x.dtype],
        )[0]
        return y.reshape(*lead, n)

    def exact_linear(self, x: mx.array) -> mx.array | None:
        """Row-exact forward matching ``M=1`` decode bits for ``1 <= M <= 16``."""
        lead = x.shape[:-1]
        m = 1
        for dim in lead:
            m *= dim
        if m == 0:
            return mx.zeros((*lead, self.weight.shape[0]), dtype=x.dtype)
        if 1 <= m <= 16 and self._is_qmv_aligned(x):
            return self._qmv_forward(x, m)
        return None

    def __call__(self, x: mx.array) -> mx.array:
        n, k = self.weight.shape
        lead = x.shape[:-1]
        m = 1
        for dim in lead:
            m *= dim
        if m == 0:
            return mx.zeros((*lead, n), dtype=x.dtype)
        if not self._is_qmv_aligned(x):
            w = _dequant_fallback(self.weight, self.weight_scale).astype(x.dtype)
            return x @ w.T
        max_qmv = _MAX_QMV_ROWS_NAX if _is_nax_host() else _MAX_QMV_ROWS_NON_NAX
        if 1 <= m <= max_qmv:
            return self._qmv_forward(x, m)
        a8_call = self._a8_call
        if self.use_w8a8 and callable(a8_call):
            y_w8a8 = a8_call(
                x,
                self.weight,
                self.weight_scale,
                enabled=self.use_w8a8,
                min_tokens=self.a8_min_tokens,
            )
            if y_w8a8 is not None:
                return y_w8a8
        w_bf16 = dequant_fast_bf16(self.weight, self.weight_scale)
        if x.dtype != mx.bfloat16:
            w_bf16 = w_bf16.astype(x.dtype)
        return x @ w_bf16.T


def resolve_parent(root: nn.Module, path: str) -> tuple[nn.Module | None, str | None]:
    parts = path.split(".")
    cur = root
    for part in parts[:-1]:
        if isinstance(cur, (list, tuple)):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None, None
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return None, None
    return cur, parts[-1]


def install_block_fp8(root: nn.Module, weight_path: str, weight: mx.array, scale: mx.array) -> bool:
    """Replace a bias-free ``nn.Linear`` at ``weight_path`` with ``BlockFP8Linear``."""
    if (
        not weight_path.endswith(".weight")
        or weight.ndim != 2
        or weight.dtype != mx.uint8
        or scale.ndim != 2
    ):
        return False
    n, k = weight.shape
    if n % _BLOCK != 0 or k % _BLOCK != 0:
        return False
    if scale.shape != (n // _BLOCK, k // _BLOCK):
        return False
    mod_path = weight_path[: -len(".weight")]
    parent, attr = resolve_parent(root, mod_path)
    if parent is None or attr is None:
        return False
    existing = getattr(parent, attr, None)
    if not isinstance(existing, nn.Linear) or "bias" in existing:
        return False
    if existing.weight.shape != (n, k):
        return False
    setattr(parent, attr, BlockFP8Linear(n, k))
    return True
