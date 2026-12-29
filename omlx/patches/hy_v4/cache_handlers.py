# SPDX-License-Identifier: Apache-2.0
"""Cache type handler for Hy4-flash CompressedIndexCache."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from omlx.cache.type_handlers import CacheStateAxisInfo, CacheType, CacheTypeHandler


def _is_4d_nonempty(arr: Any) -> bool:
    return arr is not None and getattr(arr, "ndim", 0) == 4 and int(arr.shape[2]) > 0


class CompressedIndexCacheHandler(CacheTypeHandler):
    """Block-sliceable handler storing contiguous closed groups and final tail."""

    @property
    def cache_type(self) -> CacheType:
        return CacheType.HY4_COMPRESSED_INDEX_CACHE

    @property
    def supports_block_slicing(self) -> bool:
        return True

    def serialize_meta_state(self, cache_obj: Any) -> tuple[int, ...]:
        return cache_obj.meta_state

    def extract_state(self, cache_obj: Any) -> dict[str, Any]:
        groups, tail = self.serialize_state(cache_obj)
        ratio = int(cache_obj.ratio)
        offset = int(cache_obj.offset)
        if _is_4d_nonempty(tail):
            drop = (int(tail.shape[2]) - (offset % ratio)) % ratio
            if drop:
                tail = tail[:, :, drop:, :]
        return {
            "groups": groups,
            "tail": tail,
            "offset": offset,
            "ratio": ratio,
            "tail_limit": int(cache_obj.tail_limit),
            "cache_type": self.cache_type.value,
        }

    def get_seq_len(self, state: dict[str, Any]) -> int:
        if "offset" in state and state["offset"] is not None:
            return int(state["offset"])
        ratio = int(state.get("ratio", 4))
        groups = state.get("groups")
        tail = state.get("tail")
        g_len = int(groups.shape[2]) if _is_4d_nonempty(groups) else 0
        t_len = int(tail.shape[2]) if _is_4d_nonempty(tail) else 0
        return g_len * ratio + (t_len % ratio)

    def slice_state(
        self,
        state: dict[str, Any],
        start_idx: int,
        end_idx: int,
    ) -> dict[str, Any] | None:
        ratio = int(state.get("ratio", 4))
        tail_limit = int(state.get("tail_limit", 512))
        if start_idx % ratio != 0 or end_idx < start_idx:
            return None
        groups = state.get("groups")
        tail = state.get("tail")
        dtype = (
            groups.dtype
            if _is_4d_nonempty(groups)
            else (tail.dtype if _is_4d_nonempty(tail) else mx.bfloat16)
        )
        dim = (
            int(groups.shape[-1])
            if _is_4d_nonempty(groups)
            else (int(tail.shape[-1]) if _is_4d_nonempty(tail) else 0)
        )
        g0 = start_idx // ratio
        g1 = end_idx // ratio
        if _is_4d_nonempty(groups) and g1 > g0:
            groups_slice = groups[:, :, g0:g1, :]
        else:
            groups_slice = mx.zeros((1, 1, 0, dim), dtype=dtype)

        rem = end_idx % ratio
        total_offset = state.get("offset")
        if rem == 0:
            tail_slice = mx.zeros((1, 1, 0, dim), dtype=dtype)
        elif (
            _is_4d_nonempty(tail)
            and (total_offset is None or end_idx == int(total_offset))
        ):
            # Keep tail_len % ratio == end_idx % ratio so reconstruct_cache can
            # derive the exact offset purely from tensor shapes.
            keep = min(int(tail.shape[2]), end_idx - start_idx, tail_limit)
            keep -= (keep - rem) % ratio
            tail_slice = (
                tail[:, :, int(tail.shape[2]) - keep :, :]
                if keep > 0
                else mx.zeros((1, 1, 0, dim), dtype=dtype)
            )
        else:
            return None

        return {
            "groups": groups_slice,
            "tail": tail_slice,
            "offset": int(end_idx - start_idx),
            "ratio": ratio,
            "tail_limit": tail_limit,
            "cache_type": self.cache_type.value,
        }

    def concatenate_states(self, states: list[dict[str, Any]]) -> dict[str, Any]:
        if not states:
            return {}
        ratio = int(states[0].get("ratio", 4))
        tail_limit = int(states[0].get("tail_limit", 512))
        g_parts = [s["groups"] for s in states if _is_4d_nonempty(s.get("groups"))]
        if g_parts:
            groups = mx.concatenate(g_parts, axis=2)
        else:
            groups = mx.zeros((1, 1, 0, 0), dtype=mx.bfloat16)
        last_tail = states[-1].get("tail")
        if _is_4d_nonempty(last_tail):
            tail = last_tail
        else:
            tail = mx.zeros((1, 1, 0, 0), dtype=mx.bfloat16)
        g_len = int(groups.shape[2]) if _is_4d_nonempty(groups) else 0
        t_len = int(tail.shape[2]) if _is_4d_nonempty(tail) else 0
        return {
            "groups": groups,
            "tail": tail,
            "offset": g_len * ratio + (t_len % ratio),
            "ratio": ratio,
            "tail_limit": tail_limit,
            "cache_type": self.cache_type.value,
        }

    def get_state_axis_info(self) -> tuple[CacheStateAxisInfo, ...]:
        return (
            CacheStateAxisInfo(name="groups", sequence_axis=2, sliceable=True),
            CacheStateAxisInfo(name="tail", sequence_axis=2, sliceable=False),
        )

    def deserialize_state(
        self,
        elements: tuple[Any, ...],
        meta_state: Any | None = None,
    ) -> Any:
        from .index_cache import CompressedIndexCache

        ratio = int(meta_state[3]) if meta_state is not None and len(meta_state) >= 5 else 4
        tail_limit = (
            int(meta_state[4]) if meta_state is not None and len(meta_state) >= 5 else 512
        )
        groups, tail = elements
        obj = CompressedIndexCache(ratio=ratio, tail_limit=tail_limit)
        obj.state = (groups, tail)
        # Always derive offset from tensor shapes because meta_state may reflect
        # a longer cache than the concatenated prefix blocks.
        obj.offset = obj.num_groups * obj.ratio + (obj.tail_len % obj.ratio)
        return obj

    def reconstruct_cache(
        self,
        state: dict[str, Any],
        meta_state: Any | None = None,
    ) -> Any:
        from .index_cache import CompressedIndexCache

        ratio = int(
            state.get("ratio")
            if state.get("ratio") is not None
            else (meta_state[3] if meta_state is not None and len(meta_state) >= 5 else 4)
        )
        tail_limit = int(
            state.get("tail_limit")
            if state.get("tail_limit") is not None
            else (meta_state[4] if meta_state is not None and len(meta_state) >= 5 else 512)
        )
        obj = CompressedIndexCache(ratio=ratio, tail_limit=tail_limit)
        obj.state = (state.get("groups"), state.get("tail"))
        obj.offset = obj.num_groups * obj.ratio + (obj.tail_len % obj.ratio)
        return obj

    def _get_state_keys(self) -> tuple[str, ...]:
        return ("groups", "tail")

    def _get_meta_state_keys(self) -> tuple[str, ...]:
        return ("offset", "num_groups", "tail_len", "ratio", "tail_limit")
