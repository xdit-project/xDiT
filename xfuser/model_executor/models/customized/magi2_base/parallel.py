# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: runs on xDiT's Ulysses group; Q, K and V share one all-to-all.

"""Row and head exchanges of MAGI-2.

Every rank of the Ulysses group holds an even, contiguous share of the sequence rows, attends a share of the heads,
and holds the experts of a share of the MoE heads. Dense weights are replicated.
"""

import torch
import torch.distributed as dist

from xfuser.core.distributed.parallel_state import (
    get_ulysses_parallel_group,
    get_ulysses_parallel_rank,
    get_ulysses_parallel_world_size,
    model_parallel_is_initialized,
)


def world_size() -> int:
    return get_ulysses_parallel_world_size() if model_parallel_is_initialized() else 1


def rank() -> int:
    return get_ulysses_parallel_rank() if model_parallel_is_initialized() else 0


def is_main() -> bool:
    """Whether this rank holds the encoders and decoders: the last one, whose output and timing xDiT reports."""
    return rank() == world_size() - 1


def row_range(num_rows: int) -> tuple[int, int]:
    """[start, end) of this rank's share of ``num_rows`` rows, which must divide by the world size."""
    ws = world_size()
    if num_rows % ws:
        raise ValueError(f"{num_rows} rows do not split evenly over {ws} ranks")
    share = num_rows // ws
    return rank() * share, (rank() + 1) * share


def gather_rows(x: torch.Tensor) -> torch.Tensor:
    """Every rank's rows, in rank order."""
    ws = world_size()
    if ws == 1:
        return x
    out = x.new_empty(ws * x.shape[0], *x.shape[1:])
    dist.all_gather_into_tensor(out, x.contiguous(), group=get_ulysses_parallel_group())
    return out


def _all_to_all(send: torch.Tensor) -> torch.Tensor:
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=get_ulysses_parallel_group())
    return recv


def seq_to_head(*tensors: torch.Tensor) -> list[torch.Tensor]:
    """[s, H, d] each (this rank's rows, every head) -> [ws * s, H / ws, d] (every row, this rank's heads), in one
    exchange. The head counts may differ, the rows and d may not."""
    ws = world_size()
    if ws == 1:
        return list(tensors)
    s, d = tensors[0].shape[0], tensors[0].shape[-1]
    send = torch.cat([t.reshape(s, ws, -1, d) for t in tensors], dim=2).transpose(0, 1).contiguous()
    heads = [t.shape[1] // ws for t in tensors]
    return list(_all_to_all(send).reshape(ws * s, sum(heads), d).split(heads, dim=1))


def head_to_seq(x: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`seq_to_head` for one tensor: [ws * s, h, d] -> [s, ws * h, d]."""
    ws = world_size()
    if ws == 1:
        return x
    s = x.shape[0] // ws
    recv = _all_to_all(x.reshape(ws, s, *x.shape[1:]).contiguous())
    return recv.transpose(0, 1).reshape(s, ws * x.shape[1], *x.shape[2:])
