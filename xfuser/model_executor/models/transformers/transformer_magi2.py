"""Native MAGI-2 attention hooks using xDiT's exact Ulysses transport."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from xfuser.core.distributed import (
    get_ring_parallel_world_size,
    get_ulysses_parallel_rank,
    get_ulysses_parallel_world_size,
)
from xfuser.model_executor.layers.usp import _ft_c_input_all_to_all, _ft_c_output_all_to_all


def _metadata_key(tensor: torch.Tensor) -> tuple[int, Any]:
    # Inference tensors have no mutation counter; caching them by identity could reuse stale geometry.
    return id(tensor), object() if tensor.is_inference() else tensor._version


class Magi2UlyssesAttention:
    """Share geometry plans across native layers; never cache weights, sinks, or activations."""

    def __init__(self, kind: str):
        if kind not in ("preview", "refiner"):
            raise ValueError(f"Unknown MAGI-2 attention kind: {kind}")
        self.kind = kind
        self._split_cache: tuple[Any, Any, list[int]] | None = None
        self._plans: list[tuple[Any, tuple[torch.Tensor, ...], Any]] = []

    def _split_sizes(self, metadata: torch.Tensor | list[int]) -> list[int]:
        key = _metadata_key(metadata) if isinstance(metadata, torch.Tensor) else tuple(metadata)
        if self._split_cache is None or self._split_cache[0] != key:
            sizes = metadata.detach().cpu().tolist() if isinstance(metadata, torch.Tensor) else list(metadata)
            if any(isinstance(size, bool) or not isinstance(size, int) or size < 0 for size in sizes):
                raise ValueError("MAGI-2 cp_split_sizes must be nonnegative integer token counts.")
            self._split_cache = (key, metadata, sizes)
        return self._split_cache[2]

    def _plan(self, backend: Any, length: int, kwargs: dict[str, Any]) -> Any:
        if self.kind == "preview":
            metadata = (kwargs["cu_seqlens_q"], kwargs["cu_seqlens_k"])
        else:
            metadata = (kwargs["q_ranges"], kwargs["k_ranges"])
            if kwargs.get("attn_type_map") is not None:
                metadata += (kwargs["attn_type_map"],)
        if any(not isinstance(item, torch.Tensor) for item in metadata):
            raise ValueError("MAGI-2 attention requires explicit tensor geometry metadata.")
        key = (length, *(_metadata_key(item) for item in metadata))
        for cached_key, _, plan in self._plans:
            if cached_key == key:
                return plan
        if self.kind == "preview":
            plan = backend.varlen_plan(*metadata)
        else:
            plan = backend.full_union_plan(
                kwargs["q_ranges"],
                kwargs["k_ranges"],
                query_length=length,
                key_length=length,
                attn_type_map=kwargs.get("attn_type_map"),
            )
        self._plans = [*self._plans[-1:], (key, metadata, plan)]
        return plan

    @staticmethod
    def _gather(tensor: torch.Tensor, sizes: list[int], rank: int) -> torch.Tensor:
        width = max(sizes)
        # Transport padding sits between rank shards. It is distinct from native packed padding,
        # which must remain in the varlen metadata supplied by DataProxy.
        tensor = tensor.bfloat16().permute(0, 2, 1, 3).contiguous()
        tensor = F.pad(tensor, (0, 0, 0, width - sizes[rank]))
        exchanged = _ft_c_input_all_to_all(tensor)
        parts = [exchanged[:, :, index * width : index * width + size] for index, size in enumerate(sizes)]
        return torch.cat(parts, dim=2).squeeze(0).transpose(0, 1).contiguous()

    @staticmethod
    def _scatter(tensor: torch.Tensor, sizes: list[int], rank: int) -> torch.Tensor:
        width = max(sizes)
        parts = tensor.split(sizes, dim=0)
        padded = [F.pad(part, (0, 0, 0, 0, 0, width - size)) for part, size in zip(parts, sizes)]
        tensor = torch.cat(padded, dim=0).transpose(0, 1).unsqueeze(0).contiguous()
        local = _ft_c_output_all_to_all(tensor)
        return local.squeeze(0).transpose(0, 1)[: sizes[rank]].contiguous()

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cp_split_sizes: torch.Tensor | list[int],
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        attn_softcap: float = -1.0,
        attn_sinks: torch.Tensor | None = None,
        q_ranges: torch.Tensor | None = None,
        k_ranges: torch.Tensor | None = None,
        attn_type_map: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        auto_range_merge: bool = False,
        sparse_load: bool = False,
    ) -> torch.Tensor:
        del max_seqlen_q, auto_range_merge, sparse_load
        if get_ring_parallel_world_size() != 1:
            raise NotImplementedError("MAGI-2 attention supports Ulysses only (ring_degree=1).")
        if attn_softcap > 0:
            raise NotImplementedError("MAGI-2 positive attention softcap is not supported.")
        if self.kind == "refiner":
            if q_ranges is None or k_ranges is None:
                raise NotImplementedError(
                    "xDiT MAGI-2 Refiner supports local FULL-union attention only, not native dense."
                )
            if attn_type_map is not None and torch.any(attn_type_map != 0).item():
                raise NotImplementedError("xDiT MAGI-2 Refiner supports FULL attention ranges only.")
        world = get_ulysses_parallel_world_size()
        rank = get_ulysses_parallel_rank()
        sizes = self._split_sizes(cp_split_sizes)
        if len(sizes) != world or not sizes or max(sizes) == 0:
            raise ValueError("MAGI-2 cp_split_sizes must describe every Ulysses rank and contain real tokens.")
        for tensor in (q, k, v):
            if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[1] != sizes[rank]:
                raise ValueError("MAGI-2 Q/K/V must have shape [1, local_tokens, heads, head_dim].")
            if tensor.shape[2] % world:
                raise ValueError("MAGI-2 Q/K/V head counts must divide the Ulysses world size.")
        if k.shape != v.shape or q.shape[-1] != k.shape[-1] or q.shape[2] % k.shape[2]:
            raise ValueError("MAGI-2 requires matching K/V shapes and an integer Q-to-KV head ratio.")
        if self.kind == "preview" and q.shape != k.shape:
            raise ValueError("MAGI-2-Preview requires matching Q/K/V shapes.")
        sink = attn_sinks
        # Native custom-op boundaries encode an absent sink as an empty tensor, including a 1-D sentinel.
        if sink is not None and sink.numel() == 0:
            sink = None
        if self.kind == "preview" and sink is not None:
            heads = q.shape[2]
            if sink.ndim != 2 or sink.shape[1] != heads:
                raise ValueError("MAGI-2 sink must have the full [num_sinks, heads] shape.")
            local_heads = heads // world
            sink = sink[:, rank * local_heads : (rank + 1) * local_heads].contiguous()
        from xfuser.core.attention.backends import magi2 as backend

        global_q, global_k, global_v = (self._gather(tensor, sizes, rank) for tensor in (q, k, v))
        geometry = dict(
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            attn_type_map=attn_type_map,
        )
        plan = self._plan(backend, sum(sizes), geometry)
        if self.kind == "preview":
            out, _ = backend.preview_attention(
                global_q,
                global_k,
                global_v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                sink=sink,
                softcap=attn_softcap,
                plan=plan,
            )
        else:
            out, _ = backend.refiner_attention(
                global_q,
                global_k,
                global_v,
                q_ranges=q_ranges,
                k_ranges=k_ranges,
                attn_type_map=attn_type_map,
                plan=plan,
            )
        # Native code applies its sigmoid gate and output projection after this inverse exchange.
        return self._scatter(out, sizes, rank)


def magi2_attention_factories() -> tuple[Any, Any]:
    preview = Magi2UlyssesAttention("preview")
    refiner = Magi2UlyssesAttention("refiner")
    return lambda _config: preview, lambda _config: refiner
