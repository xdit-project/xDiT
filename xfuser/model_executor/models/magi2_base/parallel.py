# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: runs on xDiT's Ulysses group, over the default all-to-all or the SDMA engines; Q, K and V share
# one exchange, and other work can run during it.

"""Row and head exchanges of MAGI-2.

Every rank of the Ulysses group holds an even, contiguous share of the sequence rows, attends a share of the heads,
and holds the experts of a share of the MoE heads. Dense weights are replicated.
"""

from typing import Callable, Optional

import torch
import torch.distributed as dist

from xfuser.core.distributed.parallel_state import (
    get_ulysses_parallel_group,
    get_ulysses_parallel_rank,
    get_ulysses_parallel_world_size,
    model_parallel_is_initialized,
)
from xfuser.core.distributed.sdma import ulysses
from xfuser.model_executor.layers import usp_sdma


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


def round_trip(
    tensors: list[torch.Tensor],
    compute: Callable[..., torch.Tensor],
    during_send: Optional[Callable[[], torch.Tensor]] = None,
    during_return: Optional[Callable[[], torch.Tensor]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """``compute`` on every row of this rank's heads: tensors [s, H, d] each -> [ws * s, H / ws, d] each -> compute
    -> [s, H, d], with the results of ``during_send`` and ``during_return``. With --ulysses_a2a sdma the copy engines
    move the data while these two run; otherwise they run after the exchange in their name."""

    def run(work):
        return None if work is None else work()

    if world_size() == 1 or not usp_sdma.uses_sdma():
        inputs = seq_to_head(*tensors)
        sent = run(during_send)
        out = head_to_seq(compute(*inputs))
        return out, sent, run(during_return)

    group, ws = get_ulysses_parallel_group(), world_size()
    heads = [t[None].transpose(1, 2) for t in tensors]  # [1, H, s, d]
    exchange = ulysses.Exchange.make(
        ws,
        1,
        tensors[0].shape[-1],
        tensors[0].dtype,
        [t.shape[0] for t in tensors],
        [t.shape[1] // ws for t in tensors],
        [(0, 0)] * len(tensors),
        1,  # a rank can hold a single key / value head, which head groups cannot split
    )
    ulysses.begin(group, exchange, kernel_issue=usp_sdma.kernel_issued())
    pieces = [ulysses.pieces_from_heads(h, ws, 0, h.shape[1] // ws) for h in heads]
    ulysses.send(group, 0, ulysses.pack_group(pieces))
    sent, returned = run(during_send), []

    def attend(*views):  # [1, h, rows, d] views of the receive buffers
        return compute(*(v.transpose(1, 2)[0] for v in views))[None].transpose(1, 2)

    out = ulysses.finish(group, attend, before_output_waits=lambda: returned.append(run(during_return)))
    return out[0], sent, returned[0]
