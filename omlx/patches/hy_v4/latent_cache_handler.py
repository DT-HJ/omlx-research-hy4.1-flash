# SPDX-License-Identifier: Apache-2.0
"""Cache type handler for Hy4 opt-in MLALatentInt8Cache."""

from __future__ import annotations

from typing import Any

from omlx.cache.type_handlers import CacheStateAxisInfo, CacheType, CacheTypeHandler


class MLALatentInt8CacheHandler(CacheTypeHandler):
    @property
    def cache_type(self) -> CacheType:
        return CacheType.HY4_MLA_LATENT_INT8_CACHE

    @property
    def supports_block_slicing(self) -> bool:
        return False

    def serialize_meta_state(self, cache_obj: Any) -> tuple[int, ...]:
        return cache_obj.meta_state

    def extract_state(self, cache_obj: Any) -> dict[str, Any]:
        q_latent, scales, k_pe = self.serialize_state(cache_obj)
        return {
            "q_latent": q_latent,
            "scales": scales,
            "k_pe": k_pe,
            "cache_type": self.cache_type.value,
            "is_full_state": True,
        }

    def get_seq_len(self, state: dict[str, Any]) -> int:
        q = state.get("q_latent")
        if q is not None and hasattr(q, "shape") and len(q.shape) >= 3:
            return int(q.shape[2])
        return 0

    def slice_state(
        self, state: dict[str, Any], start_idx: int, end_idx: int
    ) -> dict[str, Any] | None:
        return {**state, "is_full_state": True}

    def concatenate_states(self, states: list[dict[str, Any]]) -> dict[str, Any]:
        return states[-1] if states else {}

    def get_state_axis_info(self) -> tuple[CacheStateAxisInfo, ...]:
        return (
            CacheStateAxisInfo(name="q_latent", sequence_axis=2, sliceable=False),
            CacheStateAxisInfo(name="scales", sequence_axis=2, sliceable=False),
            CacheStateAxisInfo(name="k_pe", sequence_axis=2, sliceable=False),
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
