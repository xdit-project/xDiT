"""Fused native-precision sink correction for an already-rounded attention output."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _correct(
    IN,
    LSE,
    SINK,
    OUT,
    TOTAL,
    is0: tl.constexpr,
    is1: tl.constexpr,
    is2: tl.constexpr,
    ls0: tl.constexpr,
    ls1: tl.constexpr,
    ss0: tl.constexpr,
    ss1: tl.constexpr,
    os0: tl.constexpr,
    os1: tl.constexpr,
    os2: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    NS: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    BS: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = tl.program_id(0) * BT + tl.arange(0, BT)
    dims = tl.arange(0, BD)
    real_lse = tl.load(LSE + head * ls0 + tokens * ls1, tokens < T, other=float("-inf"))
    offsets = tl.arange(0, BS)
    logits = tl.load(SINK + offsets * ss0 + head * ss1, offsets < NS, other=float("-inf")).to(tl.float32)
    maximum = tl.max(logits, 0)
    positive_inf = tl.sum((logits == float("inf")).to(tl.float32), 0)
    sink_sum = tl.sum(tl.where(logits == float("-inf"), 0.0, tl.exp2((logits - maximum) * 1.4426950408889634)), 0)
    sink_sum = tl.where(positive_inf > 0, positive_inf, sink_sum)
    sink_sum = tl.where(maximum == float("-inf"), 0.0, sink_sum)
    sink_lse = maximum + tl.log(tl.where(sink_sum > 0, sink_sum, 1.0))
    combined_max = tl.maximum(real_lse, sink_lse)
    total = combined_max + tl.log(tl.exp(real_lse - combined_max) + tl.exp(sink_lse - combined_max))
    total = tl.where(combined_max == float("-inf"), float("-inf"), total)
    total = tl.where(combined_max == float("inf"), float("inf"), total)
    factor = tl.exp(real_lse - total)
    factor = tl.where((real_lse == float("-inf")) | (total == float("inf")), 0.0, factor)
    values = tl.load(
        IN + tokens[:, None] * is0 + head * is1 + dims[None, :] * is2,
        (tokens[:, None] < T) & (dims[None, :] < D),
        other=0,
    ).to(tl.float32)
    tl.store(
        OUT + tokens[:, None] * os0 + head * os1 + dims[None, :] * os2,
        values * factor[:, None],
        (tokens[:, None] < T) & (dims[None, :] < D),
    )
    tl.store(TOTAL + head * T + tokens, total, tokens < T)


def correct_sink(output: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if output.device.type != "cuda":
        raise RuntimeError("fused sink correction requires CUDA")
    if output.ndim != 3 or lse.shape != (output.shape[1], output.shape[0]):
        raise ValueError("attention output must be [T,H,D] and LSE [H,T]")
    if sink.ndim != 2 or sink.shape[1] != output.shape[1]:
        raise ValueError("sink must have sh-layout [num_sinks,H]")
    if output.device != lse.device or output.device != sink.device or lse.dtype != torch.float32:
        raise ValueError("sink correction tensors must share a device and LSE must be FP32")
    if sink.numel() == 0 or output.shape[0] == 0:
        return output, lse
    result = torch.empty_like(output)
    total = torch.empty_like(lse, memory_format=torch.contiguous_format)
    _correct[(triton.cdiv(output.shape[0], 32), output.shape[1])](
        output,
        lse,
        sink,
        result,
        total,
        *output.stride(),
        *lse.stride(),
        *sink.stride(),
        *result.stride(),
        output.shape[0],
        output.shape[2],
        sink.shape[0],
        32,
        triton.next_power_of_2(output.shape[2]),
        triton.next_power_of_2(sink.shape[0]),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return result, total
