# SPDX-License-Identifier: Apache-2.0
"""Compact cache for Hy4-flash's CompressedIndexer.

Stores closed ``ratio``-token groups contiguously and retains only a bounded
rolling window of raw token keys so rollback/``trim()`` can reopen recent
groups without keeping every historical raw key or three-quarters-zero pooled
buffer.
"""

from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.cache import _BaseCache, dynamic_roll

_DEFAULT_TAIL_LIMIT = 512
_TAIL_SLACK = 128
_GROUP_STEP = 64
_MAX_GROUP_GROW_STEP = 16384


def _align_up(value: int, step: int) -> int:
    return ((value + step - 1) // step) * step


def _grow_capacity(current: int, needed: int, step: int) -> int:
    target = _align_up(needed, step)
    if current <= 0 or needed - current < step * 2:
        return target
    return max(target, _align_up(current + min(current, _MAX_GROUP_GROW_STEP), step))


class CompressedIndexCache(_BaseCache):
    """Single-sequence cache holding contiguous closed groups and a raw tail."""

    def __init__(
        self,
        ratio: int = 4,
        tail_limit: int = _DEFAULT_TAIL_LIMIT,
        tail_slack: int = _TAIL_SLACK,
        group_step: int = _GROUP_STEP,
    ):
        if ratio < 1:
            raise ValueError(f"ratio must be >= 1, got {ratio}")
        self.ratio = int(ratio)
        self.tail_limit = _align_up(max(int(tail_limit), self.ratio), self.ratio)
        self.tail_slack = max(int(tail_slack), 0)
        self.group_step = max(int(group_step), 1)
        self._groups: mx.array | None = None
        self._tail: mx.array | None = None
        self.num_groups = 0
        self.tail_len = 0
        self.offset = 0

    @property
    def tail_start(self) -> int:
        return self.offset - self.tail_len

    @property
    def keys(self) -> mx.array | None:
        return None if self._tail is None else self._tail[..., : self.tail_len, :]

    @property
    def values(self) -> mx.array | None:
        return (
            None if self._groups is None else self._groups[..., : self.num_groups, :]
        )

    def groups_view(self, count: int | None = None) -> mx.array | None:
        if self._groups is None:
            return None
        end = self.num_groups if count is None else count
        return self._groups[:, 0, :end, :]

    def tail_keys(self, count: int) -> mx.array | None:
        if count <= 0 or self._tail is None:
            return None
        if count > self.tail_len:
            raise ValueError(f"Requested {count} tail keys, only {self.tail_len} held")
        return self._tail[:, 0, self.tail_len - count : self.tail_len, :]

    def append(
        self, tokens: mx.array, closed_groups: mx.array | None
    ) -> mx.array | None:
        """Append raw token keys ``[1, L, D]`` and closed groups ``[1, G, D]``."""
        if tokens.ndim == 3:
            tokens = tokens[:, None]
        b, _, length, d = tokens.shape
        if b != 1:
            raise ValueError(f"CompressedIndexCache expects batch 1, got {b}")

        if closed_groups is not None and closed_groups.shape[1] > 0:
            if closed_groups.ndim == 3:
                closed_groups = closed_groups[:, None]
            g_add = closed_groups.shape[2]
            prev_g = self.num_groups
            new_g = prev_g + g_add
            if self._groups is None or new_g > self._groups.shape[2]:
                current_g = 0 if self._groups is None else int(self._groups.shape[2])
                alloc = _grow_capacity(current_g, new_g, self.group_step)
                if self._groups is None:
                    self._groups = mx.zeros(
                        (1, 1, alloc, closed_groups.shape[-1]),
                        dtype=closed_groups.dtype,
                    )
                else:
                    pad = mx.zeros(
                        (1, 1, alloc - self._groups.shape[2], self._groups.shape[-1]),
                        dtype=self._groups.dtype,
                    )
                    self._groups = mx.concatenate([self._groups, pad], axis=2)
            self._groups[:, :, prev_g:new_g, :] = closed_groups
            self.num_groups = new_g

        if length > 0:
            new_offset = self.offset + length
            rem = new_offset % self.ratio
            if length >= self.tail_limit:
                keep = self.tail_limit - ((self.tail_limit - rem) % self.ratio)
                self._tail = mx.contiguous(tokens[:, :, -keep:, :]) if keep > 0 else None
                self.tail_len = keep
            else:
                new_t = self.tail_len + length
                if new_t > self.tail_limit + self.tail_slack:
                    target_t = self.tail_limit - ((self.tail_limit - rem) % self.ratio)
                    keep = max(0, target_t - length)
                    prefix = (
                        self._tail[:, :, self.tail_len - keep : self.tail_len, :]
                        if keep > 0 and self._tail is not None
                        else None
                    )
                    merged = (
                        tokens if prefix is None else mx.concatenate([prefix, tokens], axis=2)
                    )
                    cap = self.tail_limit + self.tail_slack
                    if merged.shape[2] < cap:
                        pad = mx.zeros(
                            (1, 1, cap - merged.shape[2], d), dtype=tokens.dtype
                        )
                        self._tail = mx.concatenate([merged, pad], axis=2)
                    else:
                        self._tail = mx.contiguous(merged)
                    self.tail_len = merged.shape[2]
                else:
                    if self._tail is None or new_t > self._tail.shape[2]:
                        cap = min(
                            self.tail_limit + self.tail_slack,
                            _align_up(new_t, 64),
                        )
                        if self._tail is None:
                            self._tail = mx.zeros((1, 1, cap, d), dtype=tokens.dtype)
                        else:
                            pad = mx.zeros(
                                (1, 1, cap - self._tail.shape[2], d),
                                dtype=self._tail.dtype,
                            )
                            self._tail = mx.concatenate([self._tail, pad], axis=2)
                    self._tail[:, :, self.tail_len : new_t, :] = tokens
                    self.tail_len = new_t
            self.offset = new_offset

        return self.groups_view()

    def is_trimmable(self) -> bool:
        return True

    def can_trim(self, n: int) -> bool:
        n = int(n)
        if n <= 0:
            return True
        if n > self.offset:
            return False
        return self.tail_start <= 0 or n <= self.tail_len

    def trim(self, n: int) -> int:
        n = int(n)
        if n <= 0:
            return 0
        if n > self.offset:
            n = self.offset
        if self.tail_start > 0 and n > self.tail_len:
            return 0
        self.offset -= n
        self.tail_len -= n
        self.num_groups = self.offset // self.ratio
        if self.offset == 0:
            self._groups = None
            self._tail = None
            self.num_groups = 0
            self.tail_len = 0
        return n

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    @property
    def nbytes(self) -> int:
        total = 0
        if self._groups is not None:
            total += int(self._groups.nbytes)
        if self._tail is not None:
            total += int(self._tail.nbytes)
        return total

    @property
    def state(self):
        groups = (
            self._groups[:, :, : self.num_groups, :]
            if self._groups is not None
            else mx.zeros((1, 1, 0, 0), dtype=mx.bfloat16)
        )
        tail = (
            self._tail[:, :, : self.tail_len, :]
            if self._tail is not None
            else mx.zeros((1, 1, 0, 0), dtype=mx.bfloat16)
        )
        return groups, tail

    @state.setter
    def state(self, v):
        groups, tail = v
        if groups is not None and groups.ndim == 4 and groups.shape[2] > 0:
            self._groups = groups
            self.num_groups = int(groups.shape[2])
        else:
            self._groups = None
            self.num_groups = 0
        if tail is not None and tail.ndim == 4 and tail.shape[2] > 0:
            self._tail = tail
            self.tail_len = int(tail.shape[2])
        else:
            self._tail = None
            self.tail_len = 0

    @property
    def meta_state(self):
        return (self.offset, self.num_groups, self.tail_len, self.ratio, self.tail_limit)

    @meta_state.setter
    def meta_state(self, v):
        self.offset, self.num_groups, self.tail_len, self.ratio, self.tail_limit = (
            int(v[0]),
            int(v[1]),
            int(v[2]),
            int(v[3]),
            int(v[4]),
        )

    @classmethod
    def from_state(cls, state, meta_state=None):
        if meta_state is not None:
            offset, num_groups, tail_len, ratio, tail_limit = meta_state
            obj = cls(ratio=int(ratio), tail_limit=int(tail_limit))
            obj.state = state
            obj.offset = int(offset)
            obj.num_groups = int(num_groups)
            obj.tail_len = int(tail_len)
            return obj
        obj = cls()
        obj.state = state
        obj.offset = obj.num_groups * obj.ratio + (obj.tail_len % obj.ratio)
        return obj

    def filter(self, batch_indices):
        n = int(batch_indices.size) if isinstance(batch_indices, mx.array) else len(batch_indices)
        if n == 0:
            self._groups = None
            self._tail = None
            self.num_groups = 0
            self.tail_len = 0
            self.offset = 0
            return
        if n == 1:
            return
        raise NotImplementedError(
            "CompressedIndexCache.filter only supports singleton pass-through; "
            "convert to BatchCompressedIndexCache before keeping multiple rows."
        )

    def extend(self, other):
        raise NotImplementedError(
            "CompressedIndexCache.extend requires batched conversion first"
        )

    def to_batch(self, left_padding=None):
        batch = BatchCompressedIndexCache.merge([self])
        if left_padding is not None and any(int(x) for x in left_padding):
            batch.prepare(left_padding=left_padding)
        return batch

    def extract(self, idx: int):
        if int(idx) != 0:
            raise IndexError(f"Single-sequence cache has no row {idx}")
        return self

    @classmethod
    def merge(cls, caches):
        return BatchCompressedIndexCache.merge(caches)


class BatchCompressedIndexCache(_BaseCache):
    """Batched compact indexer cache with per-row left padding.

    Each row's closed groups are stored left-aligned at group index 0 (group
    ``g`` covers logical slots ``[g*ratio, (g+1)*ratio)`` of that row). Raw
    token tails are right-aligned to the end of the shared tail buffer.
    """

    def __init__(
        self,
        left_padding: list[int] | mx.array,
        ratio: int = 4,
        tail_limit: int = _DEFAULT_TAIL_LIMIT,
        tail_slack: int = _TAIL_SLACK,
        group_step: int = _GROUP_STEP,
    ):
        self.ratio = int(ratio)
        self.tail_limit = _align_up(max(int(tail_limit), self.ratio), self.ratio)
        self.tail_slack = max(int(tail_slack), 0)
        self.group_step = max(int(group_step), 1)
        if isinstance(left_padding, mx.array):
            self._left_pad_py = [int(x) for x in left_padding.tolist()]
            self.left_padding = left_padding.astype(mx.int32)
        else:
            self._left_pad_py = [int(x) for x in left_padding]
            self.left_padding = mx.array(self._left_pad_py, dtype=mx.int32)
        self.offset = -self.left_padding
        self._groups: mx.array | None = None
        self._tail: mx.array | None = None
        self._idx = 0
        self.group_cap = 0
        self.tail_len = 0
        self._right_padding: mx.array | None = None
        self._right_pad_py: list[int] | None = None

    @property
    def batch_size(self) -> int:
        return int(self.left_padding.shape[0])

    @property
    def keys(self) -> mx.array | None:
        return None if self._tail is None else self._tail[..., : self.tail_len, :]

    @property
    def values(self) -> mx.array | None:
        return (
            None if self._groups is None else self._groups[..., : self.group_cap, :]
        )

    def row_groups(self, count: int) -> mx.array | None:
        if self._groups is None or count <= 0:
            return None
        return self._groups[:, 0, :count, :]

    def tail_keys(self, count: int) -> mx.array | None:
        if count <= 0 or self._tail is None:
            return None
        return self._tail[:, 0, self.tail_len - count : self.tail_len, :]

    def append(
        self,
        tokens: mx.array,
        closed_groups: mx.array | None,
        group_positions: mx.array | None,
    ) -> None:
        """Append ``tokens [B, L, D]`` and optional ``closed_groups [B, G, D]``
        written at per-row indices ``group_positions [B, G]`` (``-1`` skipped).
        """
        if tokens.ndim == 3:
            tokens = tokens[:, None]
        b, _, length, d = tokens.shape
        if closed_groups is not None and closed_groups.shape[1] > 0:
            if closed_groups.ndim == 3:
                closed_groups = closed_groups[:, None]
            min_left = min(self._left_pad_py) if self._left_pad_py else 0
            max_g = (self._idx + length - min_left) // self.ratio
            if max_g > 0:
                if self._groups is None or max_g + 1 > self._groups.shape[2]:
                    current_g = 0 if self._groups is None else int(self._groups.shape[2])
                    alloc = _grow_capacity(current_g, max_g + 1, self.group_step)
                    if self._groups is None:
                        self._groups = mx.zeros(
                            (b, 1, alloc, closed_groups.shape[-1]),
                            dtype=closed_groups.dtype,
                        )
                    else:
                        pad = mx.zeros(
                            (
                                b,
                                1,
                                alloc - self._groups.shape[2],
                                self._groups.shape[-1],
                            ),
                            dtype=self._groups.dtype,
                        )
                        self._groups = mx.concatenate([self._groups, pad], axis=2)
                # Route masked (-1) slots to the trailing scratch slot so they
                # never overwrite a valid group written earlier in the same call.
                scratch = self._groups.shape[2] - 1
                valid = group_positions >= 0
                safe = mx.where(valid, group_positions, scratch)
                batch_idx = mx.arange(b)[:, None]
                self._groups[batch_idx, 0, safe] = closed_groups[:, 0]
                self.group_cap = max(self.group_cap, max_g)

        if length > 0:
            if self._right_pad_py is not None:
                # Preserve full prefill tail until finalize() rolls right-padded rows.
                if self._tail is None:
                    self._tail = mx.contiguous(tokens)
                else:
                    self._tail = mx.concatenate(
                        [self._tail[:, :, : self.tail_len, :], tokens], axis=2
                    )
                self.tail_len = int(self._tail.shape[2])
            elif length >= self.tail_limit:
                self._tail = mx.contiguous(tokens[:, :, -self.tail_limit :, :])
                self.tail_len = self.tail_limit
            else:
                new_t = self.tail_len + length
                if new_t > self.tail_limit + self.tail_slack:
                    keep = max(0, self.tail_limit - length)
                    prefix = (
                        self._tail[:, :, self.tail_len - keep : self.tail_len, :]
                        if keep > 0 and self._tail is not None
                        else None
                    )
                    merged = (
                        tokens if prefix is None else mx.concatenate([prefix, tokens], axis=2)
                    )
                    cap = self.tail_limit + self.tail_slack
                    if merged.shape[2] < cap:
                        pad = mx.zeros(
                            (b, 1, cap - merged.shape[2], d), dtype=tokens.dtype
                        )
                        self._tail = mx.concatenate([merged, pad], axis=2)
                    else:
                        self._tail = mx.contiguous(merged)
                    self.tail_len = merged.shape[2]
                else:
                    if self._tail is None or new_t > self._tail.shape[2]:
                        cap = min(
                            self.tail_limit + self.tail_slack,
                            _align_up(new_t, 64),
                        )
                        if self._tail is None:
                            self._tail = mx.zeros((b, 1, cap, d), dtype=tokens.dtype)
                        else:
                            pad = mx.zeros(
                                (b, 1, cap - self._tail.shape[2], d),
                                dtype=self._tail.dtype,
                            )
                            self._tail = mx.concatenate([self._tail, pad], axis=2)
                    self._tail[:, :, self.tail_len : new_t, :] = tokens
                    self.tail_len = new_t
            self._idx += length
            self.offset = self.offset + length

    def is_trimmable(self) -> bool:
        return True

    def can_trim(self, n: int) -> bool:
        n = int(n)
        if n <= 0:
            return True
        if n > self._idx:
            return False
        return (self._idx - self.tail_len) <= 0 or n <= self.tail_len

    def trim(self, n: int) -> int:
        n = int(n)
        if n <= 0:
            return 0
        if n > self._idx:
            n = self._idx
        if self._idx - self.tail_len > 0 and n > self.tail_len:
            return 0
        self._idx -= n
        self.tail_len -= n
        self.offset = self.offset - n
        min_left = min(self._left_pad_py) if self._left_pad_py else 0
        max_valid = max(0, self._idx - min_left)
        self.group_cap = max_valid // self.ratio
        if self._idx == 0:
            self._groups = None
            self._tail = None
            self.group_cap = 0
            self.tail_len = 0
        return n

    def size(self) -> int:
        return self._idx

    def empty(self) -> bool:
        return self._idx == 0

    @property
    def nbytes(self) -> int:
        total = 0
        if self._groups is not None:
            total += int(self._groups.nbytes)
        if self._tail is not None:
            total += int(self._tail.nbytes)
        return total

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            if self._tail is not None or self._groups is not None:
                raise ValueError(
                    "Left padding can only be added to an empty BatchCompressedIndexCache"
                )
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
            padding = self._right_padding
            pad_py = self._right_pad_py or [int(x) for x in padding.tolist()]
            if self._tail is not None and self.tail_len > 0:
                rolled = dynamic_roll(
                    self._tail[:, :, : self.tail_len, :], padding[:, None], axis=2
                )
                if self.tail_len > self.tail_limit:
                    self._tail = mx.contiguous(
                        rolled[:, :, self.tail_len - self.tail_limit : self.tail_len, :]
                    )
                    self.tail_len = self.tail_limit
                elif self.tail_len < self._tail.shape[2]:
                    pad = mx.zeros(
                        (
                            self.batch_size,
                            1,
                            self._tail.shape[2] - self.tail_len,
                            self._tail.shape[3],
                        ),
                        dtype=rolled.dtype,
                    )
                    self._tail = mx.concatenate([rolled, pad], axis=2)
                else:
                    self._tail = rolled
            self.offset = self.offset - padding
            self._left_pad_py = [a + b for a, b in zip(self._left_pad_py, pad_py)]
            self.left_padding = self.left_padding + padding
            min_left = min(self._left_pad_py) if self._left_pad_py else 0
            max_valid = max(0, self._idx - min_left)
            self.group_cap = max_valid // self.ratio
            self._right_padding = None
            self._right_pad_py = None

    def extend(self, other: BatchCompressedIndexCache):
        if self._tail is None and other._tail is None and self._groups is None and other._groups is None:
            self._left_pad_py = self._left_pad_py + other._left_pad_py
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return
        max_idx = max(self._idx, other._idx)
        max_g = max(self.group_cap, other.group_cap)
        g_src = self._groups if self._groups is not None else other._groups
        if max_g > 0 and g_src is not None:
            g_alloc = _align_up(max_g + 1, self.group_step)
            g_parts = []
            for c in (self, other):
                if c._groups is None or c.group_cap == 0:
                    g_parts.append(
                        mx.zeros(
                            (c.batch_size, 1, g_alloc, g_src.shape[-1]),
                            dtype=g_src.dtype,
                        )
                    )
                else:
                    cur = c._groups[:, :, : c.group_cap, :]
                    if cur.shape[2] < g_alloc:
                        cur = mx.pad(
                            cur, [(0, 0), (0, 0), (0, g_alloc - cur.shape[2]), (0, 0)]
                        )
                    g_parts.append(cur)
            self._groups = mx.concatenate(g_parts, axis=0)
            self.group_cap = max_g
        else:
            self._groups = None
            self.group_cap = 0

        t_src = self._tail if self._tail is not None else other._tail
        max_t = min(max(self.tail_len, other.tail_len), self.tail_limit)
        if max_t > 0 and t_src is not None:
            t_parts = []
            new_lefts = []
            for c in (self, other):
                shift = max_idx - c._idx
                new_lefts.append(c.left_padding + shift)
                if c._tail is None or c.tail_len == 0:
                    t_parts.append(
                        mx.zeros((c.batch_size, 1, max_t, t_src.shape[-1]), dtype=t_src.dtype)
                    )
                else:
                    cur = c._tail[:, :, : c.tail_len, :]
                    if cur.shape[2] > max_t:
                        cur = cur[:, :, cur.shape[2] - max_t :, :]
                    pad_l = max_t - cur.shape[2]
                    if pad_l > 0:
                        cur = mx.pad(cur, [(0, 0), (0, 0), (pad_l, 0), (0, 0)])
                    t_parts.append(cur)
            self._tail = mx.concatenate(t_parts, axis=0)
            self.tail_len = max_t
            self._left_pad_py = [
                a + (max_idx - self._idx) for a in self._left_pad_py
            ] + [a + (max_idx - other._idx) for a in other._left_pad_py]
            self.left_padding = mx.concatenate(new_lefts, axis=0)
        else:
            self._left_pad_py = [
                a + (max_idx - self._idx) for a in self._left_pad_py
            ] + [a + (max_idx - other._idx) for a in other._left_pad_py]
            self.left_padding = mx.concatenate(
                [self.left_padding + (max_idx - self._idx), other.left_padding + (max_idx - other._idx)],
                axis=0,
            )
        self.offset = mx.concatenate([self.offset, other.offset], axis=0)
        self._idx = max_idx

    def filter(self, batch_indices):
        idx_list = (
            [int(i) for i in batch_indices.tolist()]
            if isinstance(batch_indices, mx.array)
            else [int(i) for i in batch_indices]
        )
        idx = mx.array(idx_list, dtype=mx.int32)
        if self._groups is not None:
            self._groups = self._groups[idx]
        if self._tail is not None:
            self._tail = self._tail[idx]
        self._left_pad_py = [self._left_pad_py[i] for i in idx_list]
        self.left_padding = self.left_padding[idx]
        self.offset = self.offset[idx]
        min_left = min(self._left_pad_py) if self._left_pad_py else 0
        if min_left > 0:
            self._left_pad_py = [a - min_left for a in self._left_pad_py]
            self.left_padding = self.left_padding - min_left
            self._idx -= min_left
            self.tail_len = min(self.tail_len, self._idx)
            min_left = 0
        max_valid = max(0, self._idx - min_left)
        self.group_cap = max_valid // self.ratio

    def extract(self, idx: int) -> CompressedIndexCache:
        row_offset = int(self.offset[idx].item())
        row_groups = max(0, row_offset // self.ratio)
        row_tail = min(self.tail_len, max(0, row_offset))
        out = CompressedIndexCache(
            ratio=self.ratio,
            tail_limit=self.tail_limit,
            tail_slack=self.tail_slack,
            group_step=self.group_step,
        )
        if self._groups is not None and row_groups > 0:
            out._groups = mx.contiguous(self._groups[idx : idx + 1, :, :row_groups, :])
        if self._tail is not None and row_tail > 0:
            out._tail = mx.contiguous(
                self._tail[idx : idx + 1, :, self.tail_len - row_tail : self.tail_len, :]
            )
        out.num_groups = row_groups
        out.tail_len = row_tail
        out.offset = max(0, row_offset)
        return out

    @classmethod
    def merge(cls, caches: list[CompressedIndexCache]) -> BatchCompressedIndexCache:
        ratio = caches[0].ratio
        tail_limit = max(c.tail_limit for c in caches)
        max_len = max(c.offset for c in caches)
        left = [max_len - c.offset for c in caches]
        batch = cls(left, ratio=ratio, tail_limit=tail_limit)
        batch._idx = max_len
        batch.offset = batch._idx - batch.left_padding
        b = len(caches)

        max_g = max(c.num_groups for c in caches)
        g_src = next((c._groups for c in caches if c._groups is not None), None)
        if max_g > 0 and g_src is not None:
            alloc = _align_up(max_g, batch.group_step)
            groups = mx.zeros((b, 1, alloc, g_src.shape[-1]), dtype=g_src.dtype)
            for i, c in enumerate(caches):
                if c._groups is not None and c.num_groups > 0:
                    groups[i : i + 1, :, : c.num_groups, :] = c._groups[
                        :, :, : c.num_groups, :
                    ]
            batch._groups = groups
            batch.group_cap = max_g

        max_t = max(c.tail_len for c in caches)
        t_src = next((c._tail for c in caches if c._tail is not None), None)
        if max_t > 0 and t_src is not None:
            tail = mx.zeros((b, 1, max_t, t_src.shape[-1]), dtype=t_src.dtype)
            for i, c in enumerate(caches):
                if c._tail is not None and c.tail_len > 0:
                    tail[i : i + 1, :, max_t - c.tail_len : max_t, :] = c._tail[
                        :, :, : c.tail_len, :
                    ]
            batch._tail = tail
            batch.tail_len = max_t

        return batch

    @property
    def state(self):
        groups = (
            self._groups[:, :, : self.group_cap, :]
            if self._groups is not None
            else mx.zeros((self.batch_size, 1, 0, 0), dtype=mx.bfloat16)
        )
        tail = (
            self._tail[:, :, : self.tail_len, :]
            if self._tail is not None
            else mx.zeros((self.batch_size, 1, 0, 0), dtype=mx.bfloat16)
        )
        return groups, tail

    @property
    def meta_state(self):
        return (
            self.left_padding.tolist(),
            self._idx,
            self.group_cap,
            self.tail_len,
            self.ratio,
            self.tail_limit,
        )
