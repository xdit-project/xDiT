"""Compact exact attention relations; never materialize a production score mask."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class AttentionPlan:
    """Immutable geometry with per-device tile metadata owned by the caller.

    The caller must rebuild the plan when sample boundaries or FULL relations change.
    No global request cache is used: equal token counts do not imply equal geometry.
    """

    query_length: int
    key_length: int
    query_ranges: tuple[tuple[int, int], ...]
    key_ranges: tuple[tuple[tuple[int, int], ...], ...]
    kind: str
    max_seqlen_q: int | None = None
    max_seqlen_k: int | None = None
    _tiles: dict[tuple[str, int], tuple[torch.Tensor, ...]] = field(
        default_factory=dict, repr=False, init=False, compare=False
    )

    def __post_init__(self) -> None:
        if (
            self.kind not in ("varlen", "full_union")
            or not 0 <= self.query_length <= 2**31 - 1
            or not 0 <= self.key_length <= 2**31 - 1
        ):
            raise ValueError("invalid attention plan kind or int32 token counts")
        if len(self.query_ranges) != len(self.key_ranges):
            raise ValueError("attention plan query/key segment counts differ")
        end = 0
        for (qa, qb), intervals in zip(self.query_ranges, self.key_ranges):
            if qa != end or qb <= qa or qb > self.query_length:
                raise ValueError("attention plan query ranges must partition all query rows")
            end = qb
            previous = 0
            for ka, kb in intervals:
                if ka < previous or ka >= kb or kb > self.key_length:
                    raise ValueError("attention plan key ranges must be bounded, sorted and disjoint")
                previous = kb
        if end != self.query_length:
            raise ValueError("attention plan must cover all query rows")
        for maximum, length, intervals in (
            (self.max_seqlen_q, self.query_length, self.query_ranges),
            (self.max_seqlen_k, self.key_length, tuple(interval for group in self.key_ranges for interval in group)),
        ):
            if maximum is not None and (maximum < max((b - a for a, b in intervals), default=0) or maximum > length):
                raise ValueError("attention plan maximum sequence length is inconsistent")

    def device_tiles(self, device: torch.device, block_m: int) -> tuple[torch.Tensor, ...]:
        import torch

        cache_key = (str(device), block_m)
        if cache_key not in self._tiles:
            starts, ends, ptr_start, ptr_end, kv_start, kv_end = [], [], [], [], [], []
            for (q_start, q_end), intervals in zip(self.query_ranges, self.key_ranges):
                before = len(kv_start)
                kv_start.extend(start for start, _ in intervals)
                kv_end.extend(end for _, end in intervals)
                after = len(kv_start)
                for tile in range(q_start, q_end, block_m):
                    starts.append(tile)
                    ends.append(q_end)
                    ptr_start.append(before)
                    ptr_end.append(after)
            self._tiles[cache_key] = tuple(
                torch.tensor(values, dtype=torch.int32, device=device)
                for values in (starts, ends, ptr_start, ptr_end, kv_start, kv_end)
            )
        return self._tiles[cache_key]


def _integers(values: torch.Tensor | list[int] | tuple[int, ...], name: str) -> list[int]:
    import torch

    if isinstance(values, torch.Tensor):
        if values.ndim != 1 or values.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be a one-dimensional int32/int64 tensor")
        result = values.detach().cpu().tolist()
    else:
        result = list(values)
    if any(not isinstance(value, int) or isinstance(value, bool) for value in result):
        raise ValueError(f"{name} must contain integers")
    return result


def varlen_plan(cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor) -> AttentionPlan:
    """Build independently isolated query/key sample intervals, including empty samples."""
    q = _integers(cu_seqlens_q, "cu_seqlens_q")
    k = _integers(cu_seqlens_k, "cu_seqlens_k")
    if len(q) != len(k) or len(q) < 2:
        raise ValueError("query/key cumulative lengths must describe the same nonempty batch")
    for values in (q, k):
        if values[0] != 0 or any(a > b for a, b in zip(values, values[1:])):
            raise ValueError("cumulative lengths must start at zero and be nondecreasing")
    queries, keys = [], []
    for qa, qb, ka, kb in zip(q, q[1:], k, k[1:]):
        if qa != qb:
            queries.append((qa, qb))
            keys.append(((ka, kb),) if ka != kb else ())
    return AttentionPlan(
        q[-1],
        k[-1],
        tuple(queries),
        tuple(keys),
        "varlen",
        max(b - a for a, b in zip(q, q[1:])),
        max(b - a for a, b in zip(k, k[1:])),
    )


def _ranges(values: torch.Tensor, name: str, limit: int) -> list[tuple[int, int]]:
    import torch

    if values.ndim != 2 or values.shape[1] != 2 or values.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must have integer shape [relations, 2]")
    result = [tuple(row) for row in values.detach().cpu().tolist()]
    if any(start < 0 or start > end or end > limit for start, end in result):
        raise ValueError(f"{name} contains a range outside [0, {limit}]")
    return result


def full_union_plan(
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    *,
    query_length: int,
    key_length: int,
    attn_type_map: torch.Tensor | None = None,
) -> AttentionPlan:
    """Split queries at relation boundaries and deduplicate the exact union of allowed KV.

    FULL relations use type zero in MAGI's FFAHandler. Other types are rejected rather
    than silently made FULL. A sweep retains counts so duplicate/overlapping relations
    do not accidentally remove another relation's keys when one query interval ends.
    """
    if query_length < 0 or key_length < 0:
        raise ValueError("token counts must be nonnegative")
    q = _ranges(q_ranges, "q_ranges", query_length)
    k = _ranges(k_ranges, "k_ranges", key_length)
    if len(q) != len(k):
        raise ValueError("query/key ranges must have the same relation count")
    if attn_type_map is not None:
        types = _integers(attn_type_map, "attn_type_map")
        if len(types) != len(q):
            raise ValueError("attn_type_map must have one entry per relation")
        if any(value != 0 for value in types):
            raise NotImplementedError("MAGI Refiner backend supports FULL relations (type zero) only")
    events: dict[int, list[tuple[int, tuple[int, int]]]] = defaultdict(list)
    events[0]
    events[query_length]
    for (qa, qb), interval in zip(q, k):
        if qa == qb or interval[0] == interval[1]:
            continue
        events[qa].append((1, interval))
        events[qb].append((-1, interval))
    active: Counter[tuple[int, int]] = Counter()
    boundaries = sorted(events)
    queries, keys = [], []
    for start, end in zip(boundaries, boundaries[1:]):
        for change, interval in events[start]:
            active[interval] += change
            if active[interval] == 0:
                del active[interval]
        merged: list[tuple[int, int]] = []
        for ka, kb in sorted(active):
            if merged and ka <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], kb))
            else:
                merged.append((ka, kb))
        union = tuple(merged)
        if queries and keys[-1] == union and queries[-1][1] == start:
            queries[-1] = (queries[-1][0], end)
        else:
            queries.append((start, end))
            keys.append(union)
    return AttentionPlan(query_length, key_length, tuple(queries), tuple(keys), "full_union")
