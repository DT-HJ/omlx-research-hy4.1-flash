# SPDX-License-Identifier: Apache-2.0
"""Cache type handler for Hy4 opt-in MLALatentInt8Cache."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from omlx.cache.type_handlers import CacheStateAxisInfo, CacheType, CacheTypeHandler


def _is_4d_nonempty(arr: Any) -> bool:
    return arr is not None and getattr(arr, "ndim", 0) == 4 and int(arr.shape[2]) > 0


class MLALatentInt8CacheHandler(CacheTypeHandler):
    @property
    def cache_type(self) -> CacheType:
        return CacheType.HY4_MLA_LATENT_INT8_CACHE

    @property
    def supports_block_slicing(self) -> bool:
        return True

    def serialize_meta_state(self, cache_obj: Any) -> tuple[int, ...]:
        return cache_obj.meta_state

    def extract_state(self, cache_obj: Any) -> dict[str, Any]:
        q_latent, scales, k_pe = self.serialize_state(cache_obj)
        return {
            "q_latent": q_latent,
            "scales": scales,
            "k_pe": k_pe,
            "offset": int(cache_obj.offset),
            "cache_type": self.cache_type.value,
        }

    def get_seq_len(self, state: dict[str, Any]) -> int:
        q = state.get("q_latent")
        if _is_4d_nonempty(q):
            return int(q.shape[2])
        return int(state.get("offset", 0) or 0)

    def slice_state(
        self, state: dict[str, Any], start_idx: int, end_idx: int
    ) -> dict[str, Any] | None:
        q = state.get("q_latent")
        s = state.get("scales")
        p = state.get("k_pe")
        if not (_is_4d_nonempty(q) and _is_4d_nonempty(s) and _is_4d_nonempty(p)):
            return None
        return {
            "q_latent": q[:, :, start_idx:end_idx, :],
            "scales": s[:, :, start_idx:end_idx, :],
            "k_pe": p[:, :, start_idx:end_idx, :],
            "offset": int(end_idx - start_idx),
            "cache_type": self.cache_type.value,
        }

    def concatenate_states(self, states: list[dict[str, Any]]) -> dict[str, Any]:
        if not states:
            return {}
        q_parts = [s["q_latent"] for s in states if _is_4d_nonempty(s.get("q_latent"))]
        s_parts = [s["scales"] for s in states if _is_4d_nonempty(s.get("scales"))]
        p_parts = [s["k_pe"] for s in states if _is_4d_nonempty(s.get("k_pe"))]
        if not (q_parts and s_parts and p_parts):
            return {}
        q_cat = mx.concatenate(q_parts, axis=2)
        s_cat = mx.concatenate(s_parts, axis=2)
        p_cat = mx.concatenate(p_parts, axis=2)
        return {
            "q_latent": q_cat,
            "scales": s_cat,
            "k_pe": p_cat,
            "offset": int(q_cat.shape[2]),
            "cache_type": self.cache_type.value,
        }

    def get_state_axis_info(self) -> tuple[CacheStateAxisInfo, ...]:
        return (
            CacheStateAxisInfo(name="q_latent", sequence_axis=2, sliceable=True),
            CacheStateAxisInfo(name="scales", sequence_axis=2, sliceable=True),
            CacheStateAxisInfo(name="k_pe", sequence_axis=2, sliceable=True),
        )

    def deserialize_state(
        self, elements: tuple[Any, ...], meta_state: Any | None = None
    ) -> Any:
        from .latent_cache import MLALatentInt8Cache

        return MLALatentInt8Cache.from_state(elements, meta_state)

    def reconstruct_cache(
        self, state: dict[str, Any], meta_state: Any | None = None
    ) -> Any:
        return self.deserialize_state(
            (state.get("q_latent"), state.get("scales"), state.get("k_pe")), meta_state
        )

    def _get_state_keys(self) -> tuple[str, ...]:
        return ("q_latent", "scales", "k_pe")

    def _get_meta_state_keys(self) -> tuple[str, ...]:
        return ("offset",)
