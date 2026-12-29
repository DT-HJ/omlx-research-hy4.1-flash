# SPDX-License-Identifier: Apache-2.0
"""Opt-in symmetric INT8 cache for Hy4 MLA latent keys (keeping k_pe BF16)."""

from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.cache import _BaseCache, create_attention_mask

_STEP = 256
_EPS = 1e-12


def _align_up(value: int, step: int) -> int:
    return ((value + step - 1) // step) * step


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
            alloc = _align_up(new_end, self.step)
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
        if q is not None and q.size > 0:
            self._q_latent = q
            self._scales = s
            self._k_pe = p
            self.offset = int(q.shape[2])
        else:
            self._q_latent = None
            self._scales = None
            self._k_pe = None
            self.offset = 0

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
        if meta_state is not None:
            obj.offset = int(meta_state[0])
        return obj
