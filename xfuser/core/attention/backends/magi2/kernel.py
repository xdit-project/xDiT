"""Tiled online softmax over exact KV unions, with denominator-only MAGI sinks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from xfuser.core.attention.backends.magi2.plan import AttentionPlan


@triton.jit
def _attention(
    Q,
    K,
    V,
    SINK,
    OUT,
    LSE,
    QSTART,
    QEND,
    PTRSTART,
    PTREND,
    KSTART,
    KEND,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    qs2: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    ks2: tl.constexpr,
    vs0: tl.constexpr,
    vs1: tl.constexpr,
    vs2: tl.constexpr,
    os0: tl.constexpr,
    os1: tl.constexpr,
    os2: tl.constexpr,
    ss0: tl.constexpr,
    ss1: tl.constexpr,
    TQ: tl.constexpr,
    D: tl.constexpr,
    GROUP: tl.constexpr,
    SCALE: tl.constexpr,
    NSINK: tl.constexpr,
    BS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // GROUP
    begin = tl.load(QSTART + tile)
    end = tl.load(QEND + tile)
    rows = begin + tl.arange(0, BM)
    dims = tl.arange(0, BD)
    query = tl.load(
        Q + rows[:, None] * qs0 + head * qs1 + dims[None, :] * qs2,
        mask=(rows[:, None] < end) & (dims[None, :] < D),
        other=0,
    )
    m = tl.full((BM,), float("-inf"), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)
    first = tl.load(PTRSTART + tile)
    last = tl.load(PTREND + tile)
    for interval in range(first, last):
        ka = tl.load(KSTART + interval)
        kb = tl.load(KEND + interval)
        for start in range(ka, kb, BN):
            keys = start + tl.arange(0, BN)
            key = tl.load(
                K + keys[None, :] * ks0 + kv_head * ks1 + dims[:, None] * ks2,
                mask=(keys[None, :] < kb) & (dims[:, None] < D),
                other=0,
            )
            scores = tl.dot(query, key, input_precision="ieee") * (SCALE * 1.4426950408889634)
            valid = (rows[:, None] < end) & (keys[None, :] < kb)
            scores = tl.where(valid, scores, float("-inf"))
            new_m = tl.maximum(m, tl.max(scores, 1))
            alpha = tl.exp2(m - new_m)
            alpha = tl.where(new_m == float("-inf"), 0.0, alpha)
            alpha = tl.where((m == float("inf")) & (new_m == float("inf")), 1.0, alpha)
            probabilities = tl.exp2(scores - new_m[:, None])
            probabilities = tl.where(valid & (new_m[:, None] != float("-inf")), probabilities, 0.0)
            value = tl.load(
                V + keys[:, None] * vs0 + kv_head * vs1 + dims[None, :] * vs2,
                mask=(keys[:, None] < kb) & (dims[None, :] < D),
                other=0,
            )
            acc = acc * alpha[:, None] + tl.dot(probabilities.to(value.dtype), value, input_precision="ieee")
            denominator = denominator * alpha + tl.sum(probabilities, 1)
            m = new_m
    divisor = tl.where(denominator > 0, denominator, 1.0)
    result = acc / divisor[:, None]
    lse = (m + tl.log2(divisor)) * 0.6931471805599453
    lse = tl.where(denominator > 0, lse, float("-inf"))
    if NSINK > 0:
        # Native FA3 rounds real-key attention before its in-place sink correction.
        # The narrowing/widening cast is intentional, even inside one fused launch.
        result = result.to(OUT.dtype.element_ty).to(tl.float32)
        offsets = tl.arange(0, BS)
        logits = tl.load(SINK + offsets * ss0 + head * ss1, offsets < NSINK, other=float("-inf"))
        logits = logits.to(tl.float32) * 1.4426950408889634
        sink_max = tl.max(logits, 0)
        infinite = tl.sum((logits == float("inf")).to(tl.float32), 0)
        sink_sum = tl.sum(tl.where(logits == float("-inf"), 0.0, tl.exp2(logits - sink_max)), 0)
        sink_sum = tl.where(infinite > 0, infinite, sink_sum)
        sink_sum = tl.where(sink_max == float("-inf"), 0.0, sink_sum)
        sink_lse2 = sink_max + tl.log2(tl.where(sink_sum > 0, sink_sum, 1.0))
        real_lse2 = lse * 1.4426950408889634
        combined_max = tl.maximum(real_lse2, sink_lse2)
        real_mass = tl.exp2(real_lse2 - combined_max)
        sink_mass = tl.exp2(sink_lse2 - combined_max)
        mass = real_mass + sink_mass
        total_lse2 = combined_max + tl.log2(mass)
        total_lse2 = tl.where(combined_max == float("-inf"), float("-inf"), total_lse2)
        total_lse2 = tl.where(combined_max == float("inf"), float("inf"), total_lse2)
        correction = tl.exp2(real_lse2 - total_lse2)
        correction = tl.where((real_lse2 == float("-inf")) | (total_lse2 == float("inf")), 0.0, correction)
        result = result * correction[:, None]
        lse = total_lse2 * 0.6931471805599453
    tl.store(
        OUT + rows[:, None] * os0 + head * os1 + dims[None, :] * os2,
        result,
        mask=(rows[:, None] < end) & (dims[None, :] < D),
    )
    tl.store(LSE + head * TQ + rows, lse, mask=rows < end)


def launch_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: AttentionPlan,
    sink: torch.Tensor | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_m, block_n = 32, 64
    tiles = plan.device_tiles(q.device, block_m)
    out = torch.empty_like(q)
    lse = torch.empty((q.shape[1], q.shape[0]), device=q.device, dtype=torch.float32)
    if q.shape[0] == 0:
        return out, lse
    sinks = torch.empty((0, q.shape[1]), device=q.device, dtype=torch.float32) if sink is None else sink
    _attention[(tiles[0].numel(), q.shape[1])](
        q,
        k,
        v,
        sinks,
        out,
        lse,
        *tiles,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *out.stride(),
        *sinks.stride(),
        q.shape[0],
        q.shape[2],
        q.shape[1] // k.shape[1],
        scale,
        sinks.shape[0],
        triton.next_power_of_2(max(1, sinks.shape[0])),
        block_m,
        block_n,
        max(16, triton.next_power_of_2(q.shape[2])),
        num_warps=4 if q.shape[2] <= 128 else 8,
        num_stages=1 if q.dtype == torch.float32 or q.shape[2] > 128 else 3,
        enable_fp_fusion=False,
    )
    return out, lse
