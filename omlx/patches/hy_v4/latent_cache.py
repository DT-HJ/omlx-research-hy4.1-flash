# SPDX-License-Identifier: Apache-2.0
"""Opt-in symmetric INT8 cache for Hy4 MLA latent keys (keeping k_pe BF16)."""

from __future__ import annotations

from functools import cache

import mlx.core as mx
from mlx_lm.models.cache import _BaseCache, create_attention_mask

_STEP = 256
_MAX_GROW_STEP = 65536
_EPS = 1e-12
_D_LATENT = 512

_RMSNORM_QUANT_SRC = r"""
    constexpr int D = 512;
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
    device int8_t* q_row = q_out + ulong(tok) * D;
    for (int c = 0; c < 4; ++c) {
        const uint idx = c * 128 + lane * 4;
        vec<int8_t, 4> qv;
        for (int j = 0; j < 4; ++j) {
            qv[j] = int8_t(clamp(rint(nv[c * 4 + j] * inv_sc), -127.0f, 127.0f));
        }
        *(device vec<int8_t, 4>*)(q_row + idx) = qv;
    }
    if (lane == 0) {
        sc_out[tok] = sc;
    }
"""


@cache
def _rmsnorm_quant_kernel():
    return mx.fast.metal_kernel(
        name="hy4_mla_rmsnorm_quant_int8",
        input_names=["x", "weight", "eps_arr", "params"],
        output_names=["q_out", "sc_out", "normed"],
        source=_RMSNORM_QUANT_SRC,
    )


def rmsnorm_quant_latent_int8(
    raw_latent: mx.array,
    weight: mx.array,
    eps: float,
    *,
    emit_bf16: bool = False,
) -> tuple[mx.array, mx.array, mx.array | None]:
    """Fused RMSNorm + per-token symmetric INT8 quant (optionally emitting BF16)."""
    if (
        mx.default_device() != mx.gpu
        or raw_latent.shape[-1] != _D_LATENT
        or raw_latent.dtype not in (mx.bfloat16, mx.float16)
        or weight.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        x = mx.fast.rms_norm(raw_latent.astype(mx.float32), weight.astype(mx.float32), eps).astype(
            raw_latent.dtype
        )
        codes, scale = quantize_latent_int8(x)
        return codes, scale, (x if emit_bf16 else None)
    orig_shape = raw_latent.shape
    x_2d = mx.contiguous(raw_latent.reshape(-1, _D_LATENT))
    n_tok = int(x_2d.shape[0])
    if n_tok == 0:
        q_empty = mx.zeros(orig_shape, dtype=mx.int8)
        s_empty = mx.zeros((*orig_shape[:-1], 1), dtype=mx.bfloat16)
        n_empty = mx.zeros(orig_shape, dtype=raw_latent.dtype) if emit_bf16 else None
        return q_empty, s_empty, n_empty
    sg_per_tg = 4 if n_tok >= 4 else 1
    n_tg = (n_tok + sg_per_tg - 1) // sg_per_tg
    threads = sg_per_tg * 32
    q_out, sc_out, normed = _rmsnorm_quant_kernel()(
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
            (n_tok, _D_LATENT),
            (n_tok, 1),
            (n_tok, _D_LATENT) if emit_bf16 else (1,),
        ],
        output_dtypes=[mx.int8, mx.bfloat16, raw_latent.dtype],
    )
    q_out = q_out.reshape(orig_shape)
    sc_out = sc_out.reshape(*orig_shape[:-1], 1)
    return q_out, sc_out, (normed.reshape(orig_shape) if emit_bf16 else None)


def _align_up(value: int, step: int) -> int:
    return ((value + step - 1) // step) * step


def _grow_capacity(current: int, needed: int, step: int) -> int:
    """Grow cache capacity geometrically during bulk appends to avoid O(K^2)
    buffer copies and stranded Metal cache-pool buckets, while keeping
    small decode appends linear.
    """
    target = _align_up(needed, step)
    if current <= 0 or needed - current < step * 2:
        return target
    return max(target, _align_up(current + min(current, _MAX_GROW_STEP), step))


def quantize_latent_int8(latent: mx.array) -> tuple[mx.array, mx.array]:
    """Per-token symmetric INT8 quantization with BF16 scale."""
    xf = latent.astype(mx.float32)
    scale = (mx.max(mx.abs(xf), axis=-1, keepdims=True) / 127.0).astype(mx.bfloat16)
    inv = mx.maximum(scale.astype(mx.float32), _EPS)
    codes = mx.clip(mx.round(xf / inv), -127.0, 127.0).astype(mx.int8)
    return codes, scale


def dequantize_latent_int8(
    codes: mx.array, scale: mx.array, dtype: mx.Dtype = mx.bfloat16
) -> mx.array:
    return (codes.astype(mx.float32) * scale.astype(mx.float32)).astype(dtype)


class MLALatentInt8Cache(_BaseCache):
    """Single-sequence MLA cache storing latent vectors as INT8 + BF16 scale."""

    def __init__(self, step: int = _STEP):
        self.step = max(int(step), 1)
        self._q_latent: mx.array | None = None
        self._scales: mx.array | None = None
        self._k_pe: mx.array | None = None
        self.offset = 0

    @property
    def keys(self) -> mx.array | None:
        return None if self._q_latent is None else self._q_latent[..., : self.offset, :]

    @property
    def values(self) -> mx.array | None:
        return None if self._k_pe is None else self._k_pe[..., : self.offset, :]

    @property
    def scales(self) -> mx.array | None:
        return None if self._scales is None else self._scales[..., : self.offset, :]

    def _ensure_capacity(self, new_end: int, latent_dim: int, pe_dim: int, pe_dtype):
        if self._q_latent is None or new_end > self._q_latent.shape[2]:
            current = 0 if self._q_latent is None else int(self._q_latent.shape[2])
            alloc = _grow_capacity(current, new_end, self.step)
            if self._q_latent is None:
                self._q_latent = mx.zeros((1, 1, alloc, latent_dim), dtype=mx.int8)
                self._scales = mx.zeros((1, 1, alloc, 1), dtype=mx.bfloat16)
                self._k_pe = mx.zeros((1, 1, alloc, pe_dim), dtype=pe_dtype)
            else:
                add = alloc - self._q_latent.shape[2]
                self._q_latent = mx.concatenate(
                    [self._q_latent, mx.zeros((1, 1, add, latent_dim), dtype=mx.int8)],
                    axis=2,
                )
                self._scales = mx.concatenate(
                    [self._scales, mx.zeros((1, 1, add, 1), dtype=mx.bfloat16)],
                    axis=2,
                )
                self._k_pe = mx.concatenate(
                    [self._k_pe, mx.zeros((1, 1, add, pe_dim), dtype=self._k_pe.dtype)],
                    axis=2,
                )

    def update_quant(self, latent: mx.array, k_pe: mx.array) -> None:
        """Append ``latent [1, 1, L, D]`` quantized and raw ``k_pe [1, 1, L, R]``."""
        if latent.shape[0] != 1:
            raise ValueError(f"MLALatentInt8Cache expects batch 1, got {latent.shape[0]}")
        length = latent.shape[2]
        prev = self.offset
        end = prev + length
        codes, scale = quantize_latent_int8(latent)
        self._ensure_capacity(end, latent.shape[-1], k_pe.shape[-1], k_pe.dtype)
        self._q_latent[:, :, prev:end, :] = codes
        self._scales[:, :, prev:end, :] = scale
        self._k_pe[:, :, prev:end, :] = k_pe
        self.offset = end

    def update_rmsnorm_quant(
        self,
        raw_latent: mx.array,
        weight: mx.array,
        eps: float,
        k_pe: mx.array,
        *,
        emit_bf16: bool = False,
    ) -> mx.array | None:
        """Fused RMSNorm + INT8 quant append, optionally returning normed BF16."""
        if raw_latent.shape[0] != 1:
            raise ValueError(
                f"MLALatentInt8Cache expects batch 1, got {raw_latent.shape[0]}"
            )
        length = raw_latent.shape[2]
        prev = self.offset
        end = prev + length
        codes, scale, normed = rmsnorm_quant_latent_int8(
            raw_latent, weight, eps, emit_bf16=emit_bf16
        )
        self._ensure_capacity(end, raw_latent.shape[-1], k_pe.shape[-1], k_pe.dtype)
        self._q_latent[:, :, prev:end, :] = codes
        self._scales[:, :, prev:end, :] = scale
        self._k_pe[:, :, prev:end, :] = k_pe
        self.offset = end
        return normed

    def dequant_all(self, dtype: mx.Dtype | None = None) -> tuple[mx.array, mx.array]:
        out_dtype = self._k_pe.dtype if dtype is None else dtype
        lat = dequantize_latent_int8(
            self._q_latent[..., : self.offset, :],
            self._scales[..., : self.offset, :],
            dtype=out_dtype,
        )
        return lat, self._k_pe[..., : self.offset, :]

    def gather_slots(
        self, indices: mx.array, dtype: mx.Dtype | None = None
    ) -> tuple[mx.array, mx.array]:
        """Gather and dequantize only ``indices`` (1D or ND slot tensor)."""
        out_dtype = self._k_pe.dtype if dtype is None else dtype
        q = self._q_latent[..., : self.offset, :]
        s = self._scales[..., : self.offset, :]
        p = self._k_pe[..., : self.offset, :]
        flat = indices.reshape(-1)
        q_sel = mx.take(q, flat, axis=2)
        s_sel = mx.take(s, flat, axis=2)
        p_sel = mx.take(p, flat, axis=2)
        lat_sel = dequantize_latent_int8(q_sel, s_sel, dtype=out_dtype)
        if indices.ndim > 1:
            lat_sel = lat_sel.reshape(1, 1, *indices.shape, q.shape[-1])
            p_sel = p_sel.reshape(1, 1, *indices.shape, p.shape[-1])
        return lat_sel, p_sel

    def update_and_fetch(
        self, latent: mx.array, k_pe: mx.array
    ) -> tuple[mx.array, mx.array]:
        self.update_quant(latent, k_pe)
        return self.dequant_all(dtype=latent.dtype)

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(max(int(n), 0), self.offset)
        self.offset -= n
        if self.offset == 0:
            self._q_latent = None
            self._scales = None
            self._k_pe = None
        return n

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    @property
    def nbytes(self) -> int:
        total = 0
        for arr in (self._q_latent, self._scales, self._k_pe):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    @property
    def state(self):
        if self._q_latent is None:
            return (
                mx.zeros((1, 1, 0, 0), dtype=mx.int8),
                mx.zeros((1, 1, 0, 0), dtype=mx.bfloat16),
                mx.zeros((1, 1, 0, 0), dtype=mx.bfloat16),
            )
        return (
            self._q_latent[..., : self.offset, :],
            self._scales[..., : self.offset, :],
            self._k_pe[..., : self.offset, :],
        )

    @state.setter
    def state(self, v):
        q, s, p = v
        if q is not None and q.ndim == 4 and q.shape[2] > 0:
            self._q_latent = q
            self._scales = s
            self._k_pe = p
            self.offset = int(q.shape[2])
        else:
            self._q_latent = None
            self._scales = None
            self._k_pe = None
            self.offset = 0

    def filter(self, batch_indices):
        n = (
            int(batch_indices.size)
            if isinstance(batch_indices, mx.array)
            else len(batch_indices)
        )
        if n == 0:
            self._q_latent = None
            self._scales = None
            self._k_pe = None
            self.offset = 0
            return
        if n == 1:
            return
        raise NotImplementedError(
            "MLALatentInt8Cache.filter only supports singleton pass-through; "
            "convert to BatchMLALatentInt8Cache before keeping multiple rows."
        )

    def extend(self, other):
        raise NotImplementedError(
            "MLALatentInt8Cache.extend requires batched conversion first"
        )

    def extract(self, idx: int):
        if int(idx) != 0:
            raise IndexError(f"Single-sequence cache has no row {idx}")
        return self

    def to_batch(self, left_padding=None):
        batch = BatchMLALatentInt8Cache.merge([self])
        if left_padding is not None and any(int(x) for x in left_padding):
            batch.prepare(left_padding=left_padding)
        return batch

    @classmethod
    def merge(cls, caches):
        return BatchMLALatentInt8Cache.merge(caches)

    @property
    def meta_state(self):
        return (self.offset,)

    @meta_state.setter
    def meta_state(self, v):
        self.offset = int(v[0])

    @classmethod
    def from_state(cls, state, meta_state=None):
        obj = cls()
        obj.state = state
        return obj


class BatchMLALatentInt8Cache(_BaseCache):
    """Batched INT8 MLA latent cache with per-row left padding."""

    def __init__(self, left_padding: list[int] | mx.array, step: int = _STEP):
        self.step = max(int(step), 1)
        if isinstance(left_padding, mx.array):
            self._left_pad_py = [int(x) for x in left_padding.tolist()]
            self.left_padding = left_padding.astype(mx.int32)
        else:
            self._left_pad_py = [int(x) for x in left_padding]
            self.left_padding = mx.array(self._left_pad_py, dtype=mx.int32)
        self.offset = -self.left_padding
        self._q_latent: mx.array | None = None
        self._scales: mx.array | None = None
        self._k_pe: mx.array | None = None
        self._idx = 0
        self._right_padding: mx.array | None = None
        self._right_pad_py: list[int] | None = None

    @property
    def batch_size(self) -> int:
        return len(self._left_pad_py)

    @property
    def keys(self) -> mx.array | None:
        return None if self._q_latent is None else self._q_latent[..., : self._idx, :]

    @property
    def values(self) -> mx.array | None:
        return None if self._k_pe is None else self._k_pe[..., : self._idx, :]

    @property
    def scales(self) -> mx.array | None:
        return None if self._scales is None else self._scales[..., : self._idx, :]

    def _ensure_capacity(self, new_end: int, b: int, lat_d: int, pe_d: int, pe_dtype):
        if self._q_latent is None or new_end > self._q_latent.shape[2]:
            current = 0 if self._q_latent is None else int(self._q_latent.shape[2])
            alloc = _grow_capacity(current, new_end, self.step)
            if self._q_latent is None:
                self._q_latent = mx.zeros((b, 1, alloc, lat_d), dtype=mx.int8)
                self._scales = mx.zeros((b, 1, alloc, 1), dtype=mx.bfloat16)
                self._k_pe = mx.zeros((b, 1, alloc, pe_d), dtype=pe_dtype)
            else:
                add = alloc - self._q_latent.shape[2]
                self._q_latent = mx.concatenate(
                    [self._q_latent, mx.zeros((b, 1, add, lat_d), dtype=mx.int8)],
                    axis=2,
                )
                self._scales = mx.concatenate(
                    [self._scales, mx.zeros((b, 1, add, 1), dtype=mx.bfloat16)],
                    axis=2,
                )
                self._k_pe = mx.concatenate(
                    [self._k_pe, mx.zeros((b, 1, add, pe_d), dtype=self._k_pe.dtype)],
                    axis=2,
                )

    def update_quant(self, latent: mx.array, k_pe: mx.array) -> None:
        b, _, length, lat_d = latent.shape
        prev = self._idx
        end = prev + length
        codes, scale = quantize_latent_int8(latent)
        self._ensure_capacity(end, b, lat_d, k_pe.shape[-1], k_pe.dtype)
        self._q_latent[:, :, prev:end, :] = codes
        self._scales[:, :, prev:end, :] = scale
        self._k_pe[:, :, prev:end, :] = k_pe
        self._idx = end
        self.offset = self.offset + length

    def update_rmsnorm_quant(
        self,
        raw_latent: mx.array,
        weight: mx.array,
        eps: float,
        k_pe: mx.array,
        *,
        emit_bf16: bool = False,
    ) -> mx.array | None:
        b, _, length, lat_d = raw_latent.shape
        prev = self._idx
        end = prev + length
        codes, scale, normed = rmsnorm_quant_latent_int8(
            raw_latent, weight, eps, emit_bf16=emit_bf16
        )
        self._ensure_capacity(end, b, lat_d, k_pe.shape[-1], k_pe.dtype)
        self._q_latent[:, :, prev:end, :] = codes
        self._scales[:, :, prev:end, :] = scale
        self._k_pe[:, :, prev:end, :] = k_pe
        self._idx = end
        self.offset = self.offset + length
        return normed

    def dequant_all(self, dtype: mx.Dtype | None = None) -> tuple[mx.array, mx.array]:
        out_dtype = self._k_pe.dtype if dtype is None else dtype
        lat = dequantize_latent_int8(
            self._q_latent[..., : self._idx, :],
            self._scales[..., : self._idx, :],
            dtype=out_dtype,
        )
        return lat, self._k_pe[..., : self._idx, :]

    def gather_slots(
        self, indices: mx.array, dtype: mx.Dtype | None = None
    ) -> tuple[mx.array, mx.array]:
        out_dtype = self._k_pe.dtype if dtype is None else dtype
        q = self._q_latent[..., : self._idx, :]
        s = self._scales[..., : self._idx, :]
        p = self._k_pe[..., : self._idx, :]
        flat = indices.reshape(-1)
        q_sel = mx.take(q, flat, axis=2)
        s_sel = mx.take(s, flat, axis=2)
        p_sel = mx.take(p, flat, axis=2)
        lat_sel = dequantize_latent_int8(q_sel, s_sel, dtype=out_dtype)
        if indices.ndim > 1:
            lat_sel = lat_sel.reshape(self.batch_size, 1, *indices.shape, q.shape[-1])
            p_sel = p_sel.reshape(self.batch_size, 1, *indices.shape, p.shape[-1])
        return lat_sel, p_sel

    def update_and_fetch(
        self, latent: mx.array, k_pe: mx.array
    ) -> tuple[mx.array, mx.array]:
        self.update_quant(latent, k_pe)
        return self.dequant_all(dtype=latent.dtype)

    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        from mlx_lm.models.base import create_causal_mask

        return create_causal_mask(
            N, offset=self._idx, left_padding=self.left_padding, **kwargs
        )

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(max(int(n), 0), self._idx)
        self._idx -= n
        self.offset = self.offset - n
        if self._idx == 0:
            self._q_latent = None
            self._scales = None
            self._k_pe = None
        return n

    def size(self) -> int:
        return self._idx

    def empty(self) -> bool:
        return self._idx == 0

    @property
    def nbytes(self) -> int:
        return sum(
            int(a.nbytes) for a in (self._q_latent, self._scales, self._k_pe) if a is not None
        )

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            if self._q_latent is not None:
                raise ValueError("Left padding requires empty BatchMLALatentInt8Cache")
            pad_py = (
                [int(x) for x in left_padding.tolist()]
                if isinstance(left_padding, mx.array)
                else [int(x) for x in left_padding]
            )
            pad = mx.array(pad_py, dtype=mx.int32)
            self._left_pad_py = [a + b for a, b in zip(self._left_pad_py, pad_py)]
            self.left_padding = self.left_padding + pad
            self.offset = self.offset - pad
        if right_padding is not None and max(right_padding) > 0:
            self._right_pad_py = [int(x) for x in right_padding]
            self._right_padding = mx.array(self._right_pad_py, dtype=mx.int32)

    def finalize(self):
        if self._right_padding is not None:
            from mlx_lm.models.cache import dynamic_roll

            padding = self._right_padding
            pad_py = self._right_pad_py or [int(x) for x in padding.tolist()]
            if self._q_latent is not None and self._idx > 0:
                self._q_latent = dynamic_roll(
                    self._q_latent[..., : self._idx, :], padding[:, None], axis=2
                )
                self._scales = dynamic_roll(
                    self._scales[..., : self._idx, :], padding[:, None], axis=2
                )
                self._k_pe = dynamic_roll(
                    self._k_pe[..., : self._idx, :], padding[:, None], axis=2
                )
            self.offset = self.offset - padding
            self._left_pad_py = [a + b for a, b in zip(self._left_pad_py, pad_py)]
            self.left_padding = self.left_padding + padding
            self._right_padding = None
            self._right_pad_py = None

    def extend(self, other: BatchMLALatentInt8Cache):
        if self._q_latent is None and other._q_latent is None:
            self._left_pad_py = self._left_pad_py + other._left_pad_py
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return
        max_idx = max(self._idx, other._idx)
        src = self._q_latent if self._q_latent is not None else other._q_latent
        s_src = self._scales if self._scales is not None else other._scales
        p_src = self._k_pe if self._k_pe is not None else other._k_pe
        q_parts, s_parts, p_parts, new_lefts = [], [], [], []
        for c in (self, other):
            shift = max_idx - c._idx
            new_lefts.append(c.left_padding + shift)
            if c._q_latent is None or c._idx == 0:
                q_parts.append(
                    mx.zeros((c.batch_size, 1, max_idx, src.shape[-1]), dtype=mx.int8)
                )
                s_parts.append(
                    mx.zeros((c.batch_size, 1, max_idx, 1), dtype=s_src.dtype)
                )
                p_parts.append(
                    mx.zeros((c.batch_size, 1, max_idx, p_src.shape[-1]), dtype=p_src.dtype)
                )
            else:
                cur_q = c._q_latent[..., : c._idx, :]
                cur_s = c._scales[..., : c._idx, :]
                cur_p = c._k_pe[..., : c._idx, :]
                if shift > 0:
                    cur_q = mx.pad(cur_q, [(0, 0), (0, 0), (shift, 0), (0, 0)])
                    cur_s = mx.pad(cur_s, [(0, 0), (0, 0), (shift, 0), (0, 0)])
                    cur_p = mx.pad(cur_p, [(0, 0), (0, 0), (shift, 0), (0, 0)])
                q_parts.append(cur_q)
                s_parts.append(cur_s)
                p_parts.append(cur_p)
        self._q_latent = mx.concatenate(q_parts, axis=0)
        self._scales = mx.concatenate(s_parts, axis=0)
        self._k_pe = mx.concatenate(p_parts, axis=0)
        self._left_pad_py = [
            a + (max_idx - self._idx) for a in self._left_pad_py
        ] + [a + (max_idx - other._idx) for a in other._left_pad_py]
        self.left_padding = mx.concatenate(new_lefts, axis=0)
        self.offset = mx.concatenate([self.offset, other.offset], axis=0)
        self._idx = max_idx

    def filter(self, batch_indices):
        idx_list = (
            [int(i) for i in batch_indices.tolist()]
            if isinstance(batch_indices, mx.array)
            else [int(i) for i in batch_indices]
        )
        idx = mx.array(idx_list, dtype=mx.int32)
        if self._q_latent is not None:
            self._q_latent = self._q_latent[idx]
            self._scales = self._scales[idx]
            self._k_pe = self._k_pe[idx]
        self._left_pad_py = [self._left_pad_py[i] for i in idx_list]
        self.left_padding = self.left_padding[idx]
        self.offset = self.offset[idx]
        min_left = min(self._left_pad_py) if self._left_pad_py else 0
        if min_left > 0:
            self._left_pad_py = [a - min_left for a in self._left_pad_py]
            self.left_padding = self.left_padding - min_left
            self._idx -= min_left
            if self._q_latent is not None:
                self._q_latent = self._q_latent[..., min_left:, :]
                self._scales = self._scales[..., min_left:, :]
                self._k_pe = self._k_pe[..., min_left:, :]

    def extract(self, idx: int) -> MLALatentInt8Cache:
        left = self._left_pad_py[int(idx)]
        out = MLALatentInt8Cache(step=self.step)
        if self._q_latent is not None and self._idx > left:
            out._q_latent = mx.contiguous(
                self._q_latent[idx : idx + 1, :, left : self._idx, :]
            )
            out._scales = mx.contiguous(
                self._scales[idx : idx + 1, :, left : self._idx, :]
            )
            out._k_pe = mx.contiguous(
                self._k_pe[idx : idx + 1, :, left : self._idx, :]
            )
            out.offset = self._idx - left
        return out

    @classmethod
    def merge(cls, caches: list[MLALatentInt8Cache]) -> BatchMLALatentInt8Cache:
        max_len = max(c.offset for c in caches)
        left = [max_len - c.offset for c in caches]
        batch = cls(left, step=caches[0].step)
        batch._idx = max_len
        batch.offset = max_len - batch.left_padding
        src = next((c._q_latent for c in caches if c._q_latent is not None), None)
        if max_len > 0 and src is not None:
            p_src = next(c._k_pe for c in caches if c._k_pe is not None)
            s_src = next(c._scales for c in caches if c._scales is not None)
            b = len(caches)
            q_arr = mx.zeros((b, 1, max_len, src.shape[-1]), dtype=mx.int8)
            s_arr = mx.zeros((b, 1, max_len, 1), dtype=s_src.dtype)
            p_arr = mx.zeros((b, 1, max_len, p_src.shape[-1]), dtype=p_src.dtype)
            for i, c in enumerate(caches):
                if c._q_latent is not None and c.offset > 0:
                    start = max_len - c.offset
                    q_arr[i : i + 1, :, start:max_len, :] = c._q_latent[
                        ..., : c.offset, :
                    ]
                    s_arr[i : i + 1, :, start:max_len, :] = c._scales[
                        ..., : c.offset, :
                    ]
                    p_arr[i : i + 1, :, start:max_len, :] = c._k_pe[
                        ..., : c.offset, :
                    ]
            batch._q_latent = q_arr
            batch._scales = s_arr
            batch._k_pe = p_arr
        return batch
