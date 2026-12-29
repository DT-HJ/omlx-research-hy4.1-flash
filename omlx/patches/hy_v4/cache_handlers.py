# SPDX-License-Identifier: Apache-2.0
"""Cache type handler for Hy4-flash CompressedIndexCache."""

from __future__ import annotations

from typing import Any

from omlx.cache.type_handlers import CacheStateAxisInfo, CacheType, CacheTypeHandler


class CompressedIndexCacheHandler(CacheTypeHandler):
    """Non-sliceable handler persisting closed groups and rolling raw tail."""

    @property
    def cache_type(self) -> CacheType:
        return CacheType.HY4_COMPRESSED_INDEX_CACHE

    @property
    def supports_block_slicing(self) -> bool:
        return False

    def serialize_meta_state(self, cache_obj: Any) -> tuple[int, ...]:
        return cache_obj.meta_state

    def extract_state(self, cache_obj: Any) -> dict[str, Any]:
        groups, tail = self.serialize_state(cache_obj)
        return {
            "groups": groups,
            "tail": tail,
            "cache_type": self.cache_type.value,
            "is_full_state": True,
        }

    def get_seq_len(self, state: dict[str, Any]) -> int:
        return 0

    def slice_state(
        self,
        state: dict[str, Any],
        start_idx: int,
        end_idx: int,
    ) -> dict[str, Any] | None:
        return {**state, "is_full_state": True}

    def concatenate_states(self, states: list[dict[str, Any]]) -> dict[str, Any]:
        return states[-1] if states else {}

    def get_state_axis_info(self) -> tuple[CacheStateAxisInfo, ...]:
        return (
            CacheStateAxisInfo(name="groups", sequence_axis=2, sliceable=False),
            CacheStateAxisInfo(name="tail", sequence_axis=2, sliceable=False),
        )

    def deserialize_state(
        self,
        elements: tuple[Any, ...],
        meta_state: Any | None = None,
    ) -> Any:
        from .index_cache import CompressedIndexCache

        return CompressedIndexCache.from_state(elements, meta_state)

    def reconstruct_cache(
        self,
        state: dict[str, Any],
        meta_state: Any | None = None,
    ) -> Any:
        return self.deserialize_state(
            (state.get("groups"), state.get("tail")), meta_state
        )

    def _get_state_keys(self) -> tuple[str, ...]:
        return ("groups", "tail")

    def _get_meta_state_keys(self) -> tuple[str, ...]:
        return ("offset", "num_groups", "tail_len", "ratio", "tail_limit")
