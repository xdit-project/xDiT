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
    """Whether this rank encodes the request and returns the clip: the last one, whose output and timing xDiT reports."""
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


def round_trip(
    heads: list[int],
    rows: int,
    width: int,
    fill: Callable[..., None],
    compute: Callable[..., torch.Tensor],
    device: torch.device,
    during_send: Optional[Callable[[], torch.Tensor]] = None,
    during_return: Optional[Callable[[], torch.Tensor]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Runs ``compute`` on every row of this rank's heads of bf16 tensors with ``heads`` heads each, of which this rank
    has ``rows`` rows of every head.

    ``fill`` writes them by rank into the send buffer: one view [ws, rows, heads / ws, width] per tensor. ``compute`` gets
    a view [ws * rows, heads / ws, width] per tensor and returns the first one's shape. Returns this rank's rows of that,
    [ws, rows, heads[0] / ws, width], and the results of ``during_send`` and ``during_return``. With --ulysses_a2a sdma
    the copy engines move the data while these two run; otherwise they run after the exchange in their name."""

    def run(work):
        return None if work is None else work()

    ws, group = world_size(), get_ulysses_parallel_group() if world_size() > 1 else None
    local = [h // ws for h in heads]
    if ws > 1 and usp_sdma.uses_sdma():
        exchange = ulysses.Exchange.make(
            ws,
            1,
            width,
            torch.bfloat16,
            [rows] * len(heads),
            local,
            [(0, 0)] * len(heads),
            1,  # a rank can hold a single key / value head, which head groups cannot split
        )
        # The layout of ulysses.pack_group: per rank, one tensor after another.
        packed = torch.empty(ws * rows * sum(local) * width, dtype=torch.bfloat16, device=device)
        parts = packed.view(ws, -1).split([rows * h * width for h in local], dim=1)
        fill(*(part.view(ws, rows, h, width) for part, h in zip(parts, local)))
        # Opened only now: an error before the first send would leave the call open for the next request.
        ulysses.begin(group, exchange, kernel_issue=usp_sdma.kernel_issued())
        ulysses.send(group, 0, packed)
        sent, returned = run(during_send), []

        def attend(*views):  # [1, h, rows, d] views of the receive buffers
            return compute(*(v.transpose(1, 2)[0] for v in views))[None].transpose(1, 2)

        out = ulysses.finish(group, attend, before_output_waits=lambda: returned.append(run(during_return)))
        return out.view(rows, ws, local[0], width).transpose(0, 1), sent, returned[0]

    send = torch.empty(ws, rows, sum(local), width, dtype=torch.bfloat16, device=device)
    fill(*send.split(local, dim=2))
    recv = send
    if ws > 1:
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=group)
    del send
    sent = run(during_send)
    out = compute(*recv.view(ws * rows, sum(local), width).split(local, dim=1)).contiguous()
    returned = out
    if ws > 1:
        returned = torch.empty_like(out)
        dist.all_to_all_single(returned, out, group=group)
    return returned.view(ws, rows, local[0], width), sent, run(during_return)
