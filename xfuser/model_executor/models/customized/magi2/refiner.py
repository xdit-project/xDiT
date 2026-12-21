"""Four-way (or another compatible Ulysses degree) windowed MAGI-2 Refiner attention."""

from typing import List

import torch
from inference.model import magi2_refiner
from magi_compiler import magi_register_custom_op

from xfuser.core.distributed import get_ring_parallel_world_size
from xfuser.model_executor.layers.magi2_refiner_attention import refiner_ulysses_attention


def _window_meta(q, *args, **kwargs):
    return torch.empty_like(q, dtype=torch.bfloat16).squeeze(0)


@magi_register_custom_op(
    "xfuser::magi2_refiner_window_attention", infer_output_meta_fn=_window_meta, is_subgraph_boundary=True
)
def _window_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    splits: List[int],
) -> torch.Tensor:
    return refiner_ulysses_attention(q, k, v, q_ranges, k_ranges, splits)


def _window_attention(
    q, k, v, q_ranges, k_ranges, attn_type_map, max_seqlen_q, auto_range_merge, sparse_load, cp_split_sizes
):
    # The runner loads weights before it creates xDiT's sequence-parallel group.
    if get_ring_parallel_world_size() != 1:
        raise ValueError("MAGI-2 Refiner supports Ulysses with --ring_degree 1")
    # The released data proxy supplies only type-zero, noncausal rectangles.
    return _window_op(q, k, v, q_ranges, k_ranges, cp_split_sizes)


def install_refiner_attention(model):
    if not hasattr(magi2_refiner.Attention, "window_attention_fn"):
        raise RuntimeError("The MAGI-2 Refiner checkout must provide Attention.window_attention_fn")
    # FA2 rotary calls wrap_triton, which the upstream full-graph compiler cannot
    # trace. Run the native Refiner orchestration eagerly on this instance;
    # window_attention still runs its compiled FlexAttention kernel.
    for component in (model, model.block):
        forward = type(component).forward
        component.forward = getattr(forward, "__wrapped__", forward).__get__(component)

    for module in model.modules():
        if isinstance(module, magi2_refiner.Attention):
            if not module.config.use_local_attn:
                raise ValueError("MAGI-2 Refiner requires the released all-window configuration")
            module.window_attention_fn = _window_attention
