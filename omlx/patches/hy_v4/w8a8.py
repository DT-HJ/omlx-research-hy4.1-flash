# SPDX-License-Identifier: Apache-2.0
"""Dense W8A8 INT8 NAX GEMM for Hy4.1 128x128 block-FP8 prefill on M5.

Hy4.1 Flash's official ``config.json`` specifies dynamic group-128 8-bit input
activations for ``linear_fp8``. During prefill (``M >= 128``), converting the
128x128 block-FP8 weights and activations to per-row/g128 ``int8`` inside a
short-lived temp buffer and running Apple M5's ``int8 x int8 -> int32`` tensor
op (``mpp::tensor_ops::matmul2d``) reaches 100-115 TOPS (1.4-1.7x faster than
BF16 GEMM, 1.87x above the 61.2 TFLOPS BF16 hardware peak) with zero extra
persistent RAM and ~0.99994 cosine similarity.

Also provides ``linear_fp8_gated`` which fuses ``values.swapaxes(1, 2) * gate``
directly into the ``x -> int8`` quantization pass for ``o_proj``, removing
the 134 MiB intermediate write+read per SWA layer at ``M=4096``.
"""

from __future__ import annotations

import logging
import threading
from functools import cache

import mlx.core as mx

from ...custom_kernels.nax import is_nax_available
from ..m5_gather_qmm_nax import _MLX_MM_HEADERS, _read_mlx_headers

logger = logging.getLogger(__name__)

_MIN_ROWS = 128
_lock = threading.RLock()
_kernels: tuple | None = None
_failed = False


def _fmt_f(v: float) -> str:
    s = f"{v:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


@cache
def _e4m3_lut_literal() -> str:
    vals = mx.from_fp8(mx.arange(256, dtype=mx.uint8), dtype=mx.float32).tolist()
    return ", ".join(
        "0.0f" if (i & 0x7F) == 0x7F else _fmt_f(float(v))
        for i, v in enumerate(vals)
    )


_FP8_TO_I8_SRC = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n = threadgroup_position_in_grid.x * 8 + sg;
    const uint g = threadgroup_position_in_grid.y;
    if (n >= N) return;
    const size_t base = size_t(n) * size_t(K) + size_t(g) * 128 + size_t(lane) * 4;
    const uchar4 raw = *reinterpret_cast<const device uchar4*>(w_fp8 + base);
    const float bscale = float(w_scale[size_t(n >> 7) * size_t(KG) + size_t(g)]);
    const float f0 = kE4M3[raw.x];
    const float f1 = kE4M3[raw.y];
    const float f2 = kE4M3[raw.z];
    const float f3 = kE4M3[raw.w];
    float amax = metal::max(metal::max(metal::abs(f0), metal::abs(f1)),
                            metal::max(metal::abs(f2), metal::abs(f3)));
    amax = simd_max(amax);
    const float inv_s = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (lane == 0) {
        sw[size_t(g) * size_t(N) + size_t(n)] = static_cast<bfloat>((amax / 127.0f) * bscale);
    }
    char4 q;
    q.x = static_cast<int8_t>(metal::clamp(metal::rint(f0 * inv_s), -127.0f, 127.0f));
    q.y = static_cast<int8_t>(metal::clamp(metal::rint(f1 * inv_s), -127.0f, 127.0f));
    q.z = static_cast<int8_t>(metal::clamp(metal::rint(f2 * inv_s), -127.0f, 127.0f));
    q.w = static_cast<int8_t>(metal::clamp(metal::rint(f3 * inv_s), -127.0f, 127.0f));
    *reinterpret_cast<device uint32_t*>(wi8 + base) = as_type<uint32_t>(q);
"""

_X_TO_I8_SRC = r"""
    const uint M = uint(params[0]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint m = threadgroup_position_in_grid.x * 8 + sg;
    const uint g = threadgroup_position_in_grid.y;
    if (m >= M) return;
    const size_t base = size_t(m) * size_t(K) + size_t(g) * 128 + size_t(lane) * 4;
    const vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(x + base);
    const float f0 = float(v[0]), f1 = float(v[1]), f2 = float(v[2]), f3 = float(v[3]);
    float amax = metal::max(metal::max(metal::abs(f0), metal::abs(f1)),
                            metal::max(metal::abs(f2), metal::abs(f3)));
    amax = simd_max(amax);
    const float inv_s = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (lane == 0) {
        sx[size_t(g) * size_t(M) + size_t(m)] = static_cast<bfloat>(amax / 127.0f);
    }
    char4 q;
    q.x = static_cast<int8_t>(metal::clamp(metal::rint(f0 * inv_s), -127.0f, 127.0f));
    q.y = static_cast<int8_t>(metal::clamp(metal::rint(f1 * inv_s), -127.0f, 127.0f));
    q.z = static_cast<int8_t>(metal::clamp(metal::rint(f2 * inv_s), -127.0f, 127.0f));
    q.w = static_cast<int8_t>(metal::clamp(metal::rint(f3 * inv_s), -127.0f, 127.0f));
    *reinterpret_cast<device uint32_t*>(xa + base) = as_type<uint32_t>(q);
"""

# Fused values[B, H, L, D] * gate[B, L, H, D] -> int8 xa[B*L, H*D] + sx[H*D/128, B*L].
# D is 256 (Hy4.1) so each 128-col group lies strictly inside one head!
_GATED_X_TO_I8_SRC = r"""
    const uint M = uint(params[0]);
    const uint L = uint(params[1]);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint m = threadgroup_position_in_grid.x * 8 + sg;
    const uint g = threadgroup_position_in_grid.y;
    if (m >= M) return;
    const uint bi = m / L;
    const uint li = m - bi * L;
    const uint col = g * 128 + lane * 4;
    const uint h = col / D;
    const uint d = col - h * D;
    const size_t v_off =
        ((size_t(bi) * size_t(H) + size_t(h)) * size_t(L) + size_t(li)) * size_t(D)
        + size_t(d);
    const size_t g_off = size_t(m) * size_t(H) * size_t(D) + size_t(col);
    const vec<T, 4> vv = *reinterpret_cast<const device vec<T, 4>*>(values + v_off);
    const vec<T, 4> vg = *reinterpret_cast<const device vec<T, 4>*>(gate + g_off);
    float f[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float gv = float(vg[i]);
        if (APPLY_SIG) {
            const float a = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            gv = gv < 0.0f ? a : 1.0f - a;
        }
        f[i] = float(vv[i]) * gv;
    }
    const float f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
    float amax = metal::max(metal::max(metal::abs(f0), metal::abs(f1)),
                            metal::max(metal::abs(f2), metal::abs(f3)));
    amax = simd_max(amax);
    const float inv_s = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (lane == 0) {
        sx[size_t(g) * size_t(M) + size_t(m)] = static_cast<bfloat>(amax / 127.0f);
    }
    char4 q;
    q.x = static_cast<int8_t>(metal::clamp(metal::rint(f0 * inv_s), -127.0f, 127.0f));
    q.y = static_cast<int8_t>(metal::clamp(metal::rint(f1 * inv_s), -127.0f, 127.0f));
    q.z = static_cast<int8_t>(metal::clamp(metal::rint(f2 * inv_s), -127.0f, 127.0f));
    q.w = static_cast<int8_t>(metal::clamp(metal::rint(f3 * inv_s), -127.0f, 127.0f));
    *reinterpret_cast<device uint32_t*>(xa + size_t(m) * size_t(K) + size_t(col)) = as_type<uint32_t>(q);
"""

_GEMM_HEADER_TAIL = r"""
using namespace metal;
using namespace mlx::steel;
constant constexpr int kFragM = 16;
constant constexpr int kFragN = 32;
constant constexpr int kFragK = 16;
constant constexpr int kElems = BaseNAXFrag::kElemsPerFrag;
constant constexpr int kDest = 2 * kElems;
"""

_GEMM_SRC = r"""
    constexpr int TM = 2;
    constexpr int BM = WM * TM * kFragM;
    constexpr int BN = WN * kFragN;
    constexpr int KG = K / 128;
    const int M = params[0];

    const int sgid = int(simdgroup_index_in_threadgroup);
    const int sg_m = sgid / WN;
    const int sg_n = sgid % WN;
    const int m0 = int(threadgroup_position_in_grid.y) * BM + sg_m * (TM * kFragM);
    const int n0 = int(threadgroup_position_in_grid.x) * BN + sg_n * kFragN;
    const short2 coord = BaseNAXFrag::get_coord();
    const int cx = int(coord.x) >> 2;
    if (m0 >= M || n0 >= N) return;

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

    const int n_lane = n0 + int(coord.y);
    const device int8_t* xb_row[TM][2];
    int m_idx[TM][2];
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i)
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int mm = min(m0 + i * kFragM + r * 8 + int(coord.y), M - 1);
            m_idx[i][r] = mm;
            xb_row[i][r] = xa + size_t(mm) * size_t(K) + size_t(cx) * 4;
        }
    const device int8_t* wb0 = wi8 + size_t(n_lane) * size_t(K) + size_t(cx) * 4;
    const device int8_t* wb1 = wb0 + size_t(8) * size_t(K);
    const device int8_t* wb2 = wb0 + size_t(16) * size_t(K);
    const device int8_t* wb3 = wb0 + size_t(24) * size_t(K);

    for (int g = 0; g < KG; ++g) {
        const size_t goff = size_t(g) * 128;
        STEEL_PRAGMA_UNROLL
        for (int t = 0; t < 8; ++t) {
            const size_t koff = goff + size_t(t) * 16;
            const char4 b0 = as_type<char4>(*reinterpret_cast<const device uint32_t*>(wb0 + koff));
            const char4 b1 = as_type<char4>(*reinterpret_cast<const device uint32_t*>(wb1 + koff));
            const char4 b2 = as_type<char4>(*reinterpret_cast<const device uint32_t*>(wb2 + koff));
            const char4 b3 = as_type<char4>(*reinterpret_cast<const device uint32_t*>(wb3 + koff));
            ct_b[0]=b0.x; ct_b[1]=b0.y; ct_b[2]=b0.z; ct_b[3]=b0.w;
            ct_b[4]=b1.x; ct_b[5]=b1.y; ct_b[6]=b1.z; ct_b[7]=b1.w;
            ct_b[8]=b2.x; ct_b[9]=b2.y; ct_b[10]=b2.z; ct_b[11]=b2.w;
            ct_b[12]=b3.x; ct_b[13]=b3.y; ct_b[14]=b3.z; ct_b[15]=b3.w;
            STEEL_PRAGMA_UNROLL
            for (int i = 0; i < TM; ++i) {
                const char4 a0 = as_type<char4>(*reinterpret_cast<const device uint32_t*>(xb_row[i][0] + koff));
                const char4 a1 = as_type<char4>(*reinterpret_cast<const device uint32_t*>(xb_row[i][1] + koff));
                ct_a[0]=a0.x; ct_a[1]=a0.y; ct_a[2]=a0.z; ct_a[3]=a0.w;
                ct_a[4]=a1.x; ct_a[5]=a1.y; ct_a[6]=a1.z; ct_a[7]=a1.w;
                if (t == 0) {
                    if (i == 0) op_set.run(ct_a, ct_b, acc0);
                    else op_set.run(ct_a, ct_b, acc1);
                } else {
                    if (i == 0) op.run(ct_a, ct_b, acc0);
                    else op.run(ct_a, ct_b, acc1);
                }
            }
        }
        const vec<bfloat, 4> sv0 = *reinterpret_cast<const device vec<bfloat, 4>*>(sw + size_t(g) * size_t(N) + size_t(n0) + size_t(coord.x));
        const vec<bfloat, 4> sv1 = *reinterpret_cast<const device vec<bfloat, 4>*>(sw + size_t(g) * size_t(N) + size_t(n0) + kFragM + size_t(coord.x));
        STEEL_PRAGMA_UNROLL
        for (int i = 0; i < TM; ++i) {
            const float s0 = float(sx[size_t(g) * size_t(M) + size_t(m_idx[i][0])]);
            const float s1 = float(sx[size_t(g) * size_t(M) + size_t(m_idx[i][1])]);
            STEEL_PRAGMA_UNROLL
            for (int e = 0; e < kDest; ++e) {
                const int r = (e & 7) >> 2;
                const float swc = float((e >> 3) ? sv1[e & 3] : sv0[e & 3]);
                const float sa_v = r ? s1 : s0;
                const float av = float(i == 0 ? acc0[e] : acc1[e]);
                Cf[i][e] = metal::fma(swc * sa_v, av, Cf[i][e]);
            }
        }
    }

    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i) {
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int mm = m0 + i * kFragM + r * 8 + int(coord.y);
            if (mm < M) {
                device T* dst = out + size_t(mm) * size_t(N) + size_t(n0) + size_t(coord.x);
                const int e0 = r * 4;
                const vec<T, 4> v0 = {T(Cf[i][e0]), T(Cf[i][e0+1]), T(Cf[i][e0+2]), T(Cf[i][e0+3])};
                const vec<T, 4> v1 = {T(Cf[i][e0+8]), T(Cf[i][e0+9]), T(Cf[i][e0+10]), T(Cf[i][e0+11])};
                *reinterpret_cast<device vec<T, 4>*>(dst) = v0;
                *reinterpret_cast<device vec<T, 4>*>(dst + kFragM) = v1;
            }
        }
    }
"""


def _get_kernels():
    global _kernels, _failed
    if _kernels is not None or _failed:
        return _kernels
    with _lock:
        if _kernels is not None or _failed:
            return _kernels
        if not is_nax_available():
            _failed = True
            return None
        mlx_src = _read_mlx_headers(_MLX_MM_HEADERS)
        if mlx_src is None:
            _failed = True
            return None
        try:
            k_w2i8 = mx.fast.metal_kernel(
                name="hy4_fp8_to_i8_g128",
                input_names=["w_fp8", "w_scale"],
                output_names=["wi8", "sw"],
                header=f"using namespace metal;\nconstant constexpr float kE4M3[256] = {{{_e4m3_lut_literal()}}};\n",
                source=_FP8_TO_I8_SRC,
            )
            k_x2i8 = mx.fast.metal_kernel(
                name="hy4_x_to_i8_g128",
                input_names=["x", "params"],
                output_names=["xa", "sx"],
                source=_X_TO_I8_SRC,
            )
            k_gx2i8 = mx.fast.metal_kernel(
                name="hy4_gated_x_to_i8_g128",
                input_names=["values", "gate", "params"],
                output_names=["xa", "sx"],
                source=_GATED_X_TO_I8_SRC,
            )
            k_gemm = mx.fast.metal_kernel(
                name="hy4_fp8_w8a8_gemm",
                input_names=["xa", "sx", "wi8", "sw", "params"],
                output_names=["out"],
                header=mlx_src + _GEMM_HEADER_TAIL,
                source=_GEMM_SRC,
            )
            # First-launch compile probe: force Metal compilation before caching so
            # any future MLX/Metal header incompatibility falls back cleanly.
            probe_w = mx.zeros((128, 128), dtype=mx.uint8)
            probe_ws = mx.ones((1, 1), dtype=mx.bfloat16)
            probe_x = mx.zeros((16, 128), dtype=mx.bfloat16)
            probe_v = mx.zeros((1, 1, 16, 128), dtype=mx.bfloat16)
            probe_g = mx.zeros((1, 16, 1, 128), dtype=mx.bfloat16)
            probe_m = mx.array([16], dtype=mx.int32)
            probe_ml = mx.array([16, 16], dtype=mx.int32)
            wi8, sw = k_w2i8(
                inputs=[probe_w, probe_ws],
                template=[("N", 128), ("K", 128), ("KG", 1)],
                grid=(16 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(128, 128), (1, 128)],
                output_dtypes=[mx.int8, mx.bfloat16],
            )
            xa, sx = k_x2i8(
                inputs=[probe_x, probe_m],
                template=[("T", mx.bfloat16), ("K", 128)],
                grid=(2 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(16, 128), (1, 16)],
                output_dtypes=[mx.int8, mx.bfloat16],
            )
            gxa, gsx = k_gx2i8(
                inputs=[probe_v, probe_g, probe_ml],
                template=[
                    ("T", mx.bfloat16),
                    ("K", 128),
                    ("H", 1),
                    ("D", 128),
                    ("APPLY_SIG", 0),
                ],
                grid=(2 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(16, 128), (1, 16)],
                output_dtypes=[mx.int8, mx.bfloat16],
            )
            out = k_gemm(
                inputs=[xa, sx, wi8, sw, probe_m],
                template=[("T", mx.bfloat16), ("N", 128), ("K", 128), ("WM", 1), ("WN", 4)],
                grid=(128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(16, 128)],
                output_dtypes=[mx.bfloat16],
            )[0]
            mx.eval(gxa, gsx, out)
            _kernels = (k_w2i8, k_x2i8, k_gx2i8, k_gemm)
            return _kernels
        except Exception as exc:
            _failed = True
            logger.warning("Hy4 FP8 W8A8 kernel build failed: %s", exc)
            return None


def available() -> bool:
    """Whether the M5 NAX FP8 W8A8 prefill kernels compiled and probed cleanly."""
    return _get_kernels() is not None


def _run_gemm(
    xa: mx.array,
    sx: mx.array,
    w_fp8: mx.array,
    w_scale: mx.array,
    m: int,
    m_param: mx.array,
    dtype,
) -> mx.array | None:
    kernels = _get_kernels()
    if kernels is None:
        return None
    k_w2i8, _, _, k_gemm = kernels
    n, k = w_fp8.shape
    kg = k // 128
    wi8, sw = k_w2i8(
        inputs=[mx.contiguous(w_fp8), mx.contiguous(w_scale)],
        template=[("N", n), ("K", k), ("KG", kg)],
        grid=(((n + 7) // 8) * 256, kg, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, k), (kg, n)],
        output_dtypes=[mx.int8, mx.bfloat16],
    )
    # 64x128 wins when N is large (q_b, linear_gate); 32x128 wins when K is large (o_proj).
    wm = 2 if n >= k else 1
    wn = 4
    bm = wm * 32
    bn = wn * 32
    tg = wm * wn * 32
    gx = (n + bn - 1) // bn
    gy = (m + bm - 1) // bm
    return k_gemm(
        inputs=[xa, sx, wi8, sw, m_param],
        template=[("T", dtype), ("N", n), ("K", k), ("WM", wm), ("WN", wn)],
        grid=(gx * tg, gy, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[dtype],
    )[0]


def linear_fp8_w8a8(
    x: mx.array,
    w_fp8: mx.array,
    w_scale: mx.array,
    *,
    enabled: bool = False,
    min_tokens: int = _MIN_ROWS,
) -> mx.array | None:
    """Compute ``x @ dequant(w_fp8, w_scale).T`` via W8A8 INT8 NAX for ``M >= min_tokens``."""
    n, k = w_fp8.shape
    lead = x.shape[:-1]
    m = 1
    for dim in lead:
        m *= dim
    if (
        not enabled
        or m < max(int(min_tokens), 1)
        or mx.default_device() != mx.gpu
        or x.dtype not in (mx.bfloat16, mx.float16)
        or n % 128 != 0
        or k % 128 != 0
        or w_fp8.dtype != mx.uint8
        or w_scale.dtype != mx.bfloat16
    ):
        return None
    kernels = _get_kernels()
    if kernels is None:
        return None
    _, k_x2i8, _, _ = kernels
    kg = k // 128
    m_param = mx.array([m], dtype=mx.int32)
    xa, sx = k_x2i8(
        inputs=[mx.contiguous(x.reshape(m, k)), m_param],
        template=[("T", x.dtype), ("K", k)],
        grid=(((m + 7) // 8) * 256, kg, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, k), (kg, m)],
        output_dtypes=[mx.int8, mx.bfloat16],
    )
    y = _run_gemm(xa, sx, w_fp8, w_scale, m, m_param, x.dtype)
    return None if y is None else y.reshape(*lead, n)


def linear_fp8_gated_w8a8(
    values: mx.array,
    gate: mx.array,
    w_fp8: mx.array,
    w_scale: mx.array,
    *,
    apply_sigmoid: bool = False,
    enabled: bool = False,
    min_tokens: int = _MIN_ROWS,
) -> mx.array | None:
    """Fused ``(values.swapaxes(1,2) * gate).reshape(B, L, H*D) @ w.T`` via W8A8."""
    if values.ndim != 4 or gate.ndim != 4 or values.shape[0] <= 0:
        return None
    b, h, length, d = values.shape
    m = b * length
    if d % 128 != 0 or gate.shape != (b, length, h, d):
        return None
    n, k = w_fp8.shape
    if (
        not enabled
        or m < max(int(min_tokens), 1)
        or k != h * d
        or mx.default_device() != mx.gpu
        or values.dtype not in (mx.bfloat16, mx.float16)
        or gate.dtype != values.dtype
        or n % 128 != 0
        or k % 128 != 0
        or w_fp8.dtype != mx.uint8
        or w_scale.dtype != mx.bfloat16
    ):
        return None
    kernels = _get_kernels()
    if kernels is None:
        return None
    _, _, k_gx2i8, _ = kernels
    kg = k // 128
    ml_param = mx.array([m, length], dtype=mx.int32)
    m_param = mx.array([m], dtype=mx.int32)
    xa, sx = k_gx2i8(
        inputs=[mx.contiguous(values), mx.contiguous(gate), ml_param],
        template=[
            ("T", values.dtype),
            ("K", k),
            ("H", h),
            ("D", d),
            ("APPLY_SIG", 1 if apply_sigmoid else 0),
        ],
        grid=(((m + 7) // 8) * 256, kg, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, k), (kg, m)],
        output_dtypes=[mx.int8, mx.bfloat16],
    )
    y = _run_gemm(xa, sx, w_fp8, w_scale, m, m_param, values.dtype)
    return None if y is None else y.reshape(b, length, n)
