# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: MAGI-2's pointwise chains and its router as Triton kernels.

"""The transformer's small operations as Triton kernels that do several steps in one pass over their input.

They accumulate in FP32 and round to BF16 where the PyTorch code they replace did. Where an FP32 weight meets a BF16
input, the weight is split into three BF16 terms (8 mantissa bits each, so FP32's 24) whose products the matrix cores
accumulate in FP32.

Arguments that follow the prompt or clip length are not specialized: Triton would compile a kernel again when one
becomes a multiple of 16.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

_MIX_ROWS, _MIX_STEP = 2, 512  # rows and channels of a tile


# ---------------------------------------------------------------------------
# Hyper-connections
# ---------------------------------------------------------------------------


@triton.jit
def _dot_fp32(x, w, acc):
    """acc + x @ w.T for a bf16 x and an fp32 w."""
    w0 = w.to(tl.bfloat16)
    rest = w - w0.to(tl.float32)
    w1 = rest.to(tl.bfloat16)
    w2 = (rest - w1.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(x, tl.trans(w0), acc=acc)
    acc = tl.dot(x, tl.trans(w1), acc=acc)
    return tl.dot(x, tl.trans(w2), acc=acc)


@triton.jit(do_not_specialize=["T"])
def _stream_logits(
    s_ptr, w_ptr, part_ptr, sq_ptr, T, K, PER: tl.constexpr, OUT: tl.constexpr, PARTS: tl.constexpr,
    ROWS: tl.constexpr, COLS: tl.constexpr, STEP: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    part, rows = pid % PARTS, pid // PARTS * ROWS + tl.arange(0, ROWS)
    n = tl.arange(0, COLS).to(tl.int64)
    acc = tl.zeros((ROWS, COLS), dtype=tl.float32)
    sq = tl.zeros((ROWS, STEP), dtype=tl.float32)
    for start in range(0, PER, STEP):
        k = part * PER + start + tl.arange(0, STEP)
        s = tl.load(s_ptr + rows[:, None] * K + k[None, :], mask=(rows[:, None] < T) & (k[None, :] < K), other=0.0)
        w = tl.load(w_ptr + n[:, None] * K + k[None, :], mask=(n[:, None] < OUT) & (k[None, :] < K), other=0.0)
        f = s.to(tl.float32)
        sq += f * f
        acc = _dot_fp32(s, w, acc)
    out = part_ptr + (rows[:, None] * PARTS + part) * OUT + n[None, :]
    tl.store(out, acc, mask=(rows[:, None] < T) & (n[None, :] < OUT))
    tl.store(sq_ptr + rows * PARTS + part, tl.sum(sq, axis=1), mask=rows < T)


def stream_logits(s: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm(s) @ weight.T: s [T, K] bf16, weight [n, K] fp32 -> [T, n] fp32."""
    (T, K), n, parts, rows, step = s.shape, weight.shape[0], 8, 128, 64
    partial = s.new_empty(T, parts, n, dtype=torch.float32)
    squares = s.new_empty(T, parts, dtype=torch.float32)
    per = triton.cdiv(triton.cdiv(K, parts), step) * step
    _stream_logits[(triton.cdiv(T, rows) * parts,)](
        s.contiguous(), weight.contiguous(), partial, squares, T, K,
        PER=per, OUT=n, PARTS=parts, ROWS=rows, COLS=triton.next_power_of_2(max(n, 16)), STEP=step,
    )  # fmt: skip
    return partial.sum(1) * torch.rsqrt(squares.sum(1, keepdim=True) / K + eps)


@triton.jit
def _mix_in(s_ptr, pre_ptr, w_ptr, x_ptr, eps, N: tl.constexpr, C: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, COLS)
    x = tl.zeros((COLS,), dtype=tl.float32)
    for j in tl.static_range(N):
        weight = tl.load(pre_ptr + row * N + j).to(tl.float32)
        x += weight * tl.load(s_ptr + (row * N + j) * C + cols, mask=cols < C, other=0.0).to(tl.float32)
    x = x.to(tl.bfloat16).to(tl.float32)
    x = x * tl.rsqrt(tl.sum(x * x, axis=0) / C + eps) * tl.load(w_ptr + cols, mask=cols < C, other=0.0)
    tl.store(x_ptr + row * C + cols, x.to(tl.bfloat16), mask=cols < C)


def mix_in(s: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm, scaled by ``weight`` [c] fp32, of bf16(sum_j pre[j] * s[j]): streams s [T, n, c], weights pre [T, n] ->
    [T, c], all bf16."""
    T, n, c = s.shape
    x = s.new_empty(T, c)
    if T:
        _mix_in[(T,)](
            s.contiguous(), pre.contiguous(), weight.contiguous(), x, eps,
            N=n, C=c, COLS=triton.next_power_of_2(c), num_warps=8 if c > 2048 else 4,
        )  # fmt: skip
    return x


@triton.jit(do_not_specialize=["T"])
def _mix_out(s_ptr, out_ptr, post_ptr, res_ptr, mixed_ptr, T, C, ROWS: tl.constexpr, STEP: tl.constexpr):
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)[:, None]
    for start in range(0, C, STEP):
        cols = (start + tl.arange(0, STEP))[None, :]
        mask = (rows < T) & (cols < C)
        stream = s_ptr + rows * 4 * C + cols
        s0 = tl.load(stream, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(stream + C, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(stream + 2 * C, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(stream + 3 * C, mask=mask, other=0.0).to(tl.float32)
        out = tl.load(out_ptr + rows * C + cols, mask=mask, other=0.0).to(tl.float32)
        for i in tl.static_range(4):
            res = res_ptr + rows * 16 + i * 4
            x = tl.load(res, mask=rows < T, other=0.0).to(tl.float32) * s0
            x += tl.load(res + 1, mask=rows < T, other=0.0).to(tl.float32) * s1
            x += tl.load(res + 2, mask=rows < T, other=0.0).to(tl.float32) * s2
            x += tl.load(res + 3, mask=rows < T, other=0.0).to(tl.float32) * s3
            x += tl.load(post_ptr + rows * 4 + i, mask=rows < T, other=0.0).to(tl.float32) * out
            tl.store(mixed_ptr + (rows * 4 + i) * C + cols, x.to(tl.bfloat16), mask=mask)


def mix_out(s: torch.Tensor, out: torch.Tensor, post: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    """sum_j res[i, j] * s[j] + post[i] * out for each of the 4 streams i: s [T, 4, c], out [T, c], post [T, 4] and res
    [T, 4, 4] -> [T, 4, c], all bf16."""
    T, n, c = s.shape
    if n != 4:
        raise NotImplementedError(f"the hyper-connection kernel mixes 4 streams, got {n}")
    mixed = torch.empty_like(s, memory_format=torch.contiguous_format)
    s, out, post, res = (t.contiguous() for t in (s, out, post, res))
    _mix_out[(triton.cdiv(T, _MIX_ROWS),)](s, out, post, res, mixed, T, c, ROWS=_MIX_ROWS, STEP=_MIX_STEP)
    return mixed


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["out_rank"])
def _place_heads(
    x_ptr, w_ptr, rope_ptr, out_ptr, x_row, out_row, out_rank, eps,
    P: tl.constexpr, H: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr,
    NORM: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    p, r = pid % P, pid // P
    h = tl.arange(0, HEADS)[:, None]
    own = h < H  # HEADS is H, rounded up to a power of two
    d = tl.arange(0, D)[None, :]
    src = x_ptr + r * x_row + (p * H + h) * D
    x = tl.load(src + d, mask=own, other=0.0)
    if NORM:
        first, second = d < HALF, (d >= HALF) & (d < 2 * HALF)
        partner = tl.where(first, d + HALF, tl.where(second, d - HALF, d))
        f = x.to(tl.float32)
        scale = tl.rsqrt(tl.sum(f * f, axis=1) / D + eps)[:, None]
        a = f * scale * tl.load(w_ptr + d)
        b = tl.load(src + partner, mask=own, other=0.0).to(tl.float32) * scale * tl.load(w_ptr + partner)
        angle = rope_ptr + r * 2 * HALF + tl.where(first, d, tl.where(second, d - HALF, 0))
        sin, cos = tl.load(angle), tl.load(angle + HALF)
        x = tl.where(first, a * cos - b * sin, tl.where(second, a * cos + b * sin, a)).to(x.dtype)
    tl.store(out_ptr + p * out_rank + r * out_row + h * D + d, x, mask=own)


def place_heads(
    x: torch.Tensor,
    out: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    rope: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> None:
    """The heads of x [s, P * h, d] by rank, into out [P, s, h, d] (a view whose last two dims are contiguous).

    With ``weight`` [d] and ``rope`` [s, 2 * half] (sin | cos), fp32, each head is RMS-normalized, scaled, and its first
    ``2 * half`` features rotated on the way."""
    P, s, h, d = out.shape
    if out.stride()[2:] != (d, 1) or x.stride()[1:] != (d, 1) or x.shape != (s, P * h, d):
        raise ValueError(f"heads of {tuple(x.shape)}, strides {x.stride()}, do not go to {tuple(out.shape)}")
    if s:
        norm = weight is not None
        _place_heads[(s * P,)](
            x, weight.contiguous() if norm else x, rope.contiguous() if norm else x, out, x.stride(0), out.stride(1), out.stride(0), eps,
            P=P, H=h, HEADS=triton.next_power_of_2(h), D=d, HALF=rope.shape[1] // 2 if norm else 0, NORM=norm,
        )  # fmt: skip


@triton.jit(do_not_specialize=["src_rank"])
def _merge_heads(
    src_ptr, g_ptr, out_ptr, src_rank, src_row, P: tl.constexpr, H: tl.constexpr, HEADS: tl.constexpr,
    D: tl.constexpr, GATE: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    p, r = pid % P, pid // P
    h = tl.arange(0, HEADS)[:, None]
    own = h < H
    d = tl.arange(0, D)[None, :]
    x = tl.load(src_ptr + p * src_rank + r * src_row + h * D + d, mask=own, other=0.0)
    if GATE:
        x = (x.to(tl.float32) * tl.sigmoid(tl.load(g_ptr + (r * P + p) * H + h, mask=own, other=0.0))).to(x.dtype)
    tl.store(out_ptr + ((r * P + p) * H + h) * D + d, x, mask=own)


def merge_heads(x: torch.Tensor, g: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The heads of x [P, s, h, d] by rank (last two dims contiguous) -> [s, P * h * d], with ``g`` [s, P * h] fp32 each
    scaled by the sigmoid of its logit."""
    P, s, h, d = x.shape
    if x.stride()[2:] != (d, 1):
        raise ValueError(f"the heads of {tuple(x.shape)} are not contiguous: strides {x.stride()}")
    out = x.new_empty(s, P * h * d)
    gate = g is not None
    _merge_heads[(s * P,)](
        x, g.contiguous() if gate else x, out, x.stride(0), x.stride(1),
        P=P, H=h, HEADS=triton.next_power_of_2(h), D=d, GATE=gate,
    )  # fmt: skip
    return out


@triton.jit(do_not_specialize=["valid", "S"])
def _scale_by_sinks(x_ptr, lse_ptr, sink_ptr, out_ptr, valid, S, H: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)[:, None]
    d = tl.arange(0, D)[None, :]
    for h in tl.static_range(H):
        weight = tl.sigmoid(tl.load(lse_ptr + h * valid + rows, mask=rows < valid, other=0.0) - tl.load(sink_ptr + h))
        at = (rows * H + h) * D + d
        x = tl.load(x_ptr + at, mask=rows < valid, other=0.0).to(tl.float32) * weight
        tl.store(out_ptr + at, x.to(tl.bfloat16), mask=rows < S)


def scale_by_sinks(x: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, rows: int) -> torch.Tensor:
    """x [valid, H, D] bf16 scaled by sigmoid(lse - sink), lse [H, valid] and sinks [H] fp32 -> [rows, H, D], zeros
    after the first ``valid`` rows."""
    valid, H, D = x.shape
    out, tile = x.new_empty(rows, H, D), 8
    x, lse, sinks = x.contiguous(), lse.float().contiguous(), sinks.float().contiguous()
    _scale_by_sinks[(triton.cdiv(rows, tile),)](x, lse, sinks, out, valid, rows, H=H, D=D, ROWS=tile)
    return out


# ---------------------------------------------------------------------------
# MoE router
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["S"])
def _route(
    x_ptr, w_ptr, bias_ptr, probs_ptr, ids_ptr, S, x_row, scale, H: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
    TOP_K: tl.constexpr, ROWS: tl.constexpr, EXPERTS: tl.constexpr, STEP: tl.constexpr, SLOTS: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    h, rows = pid % H, pid // H * ROWS + tl.arange(0, ROWS)
    e = tl.arange(0, EXPERTS)
    acc = tl.zeros((ROWS, EXPERTS), dtype=tl.float32)
    for start in range(0, D, STEP):
        k = start + tl.arange(0, STEP)
        x = tl.load(x_ptr + rows[:, None] * x_row + h * D + k[None, :], mask=rows[:, None] < S, other=0.0)
        w = tl.load(w_ptr + (h * E + e[:, None]) * D + k[None, :], mask=e[:, None] < E, other=0.0)
        acc = _dot_fp32(x, w, acc)
    scores = tl.sigmoid(acc)
    left = tl.where(e[None, :] < E, scores + tl.load(bias_ptr + h * E + e, mask=e < E, other=0.0)[None, :], -1e30)
    slot = tl.arange(0, SLOTS)
    probs = tl.zeros((ROWS, SLOTS), dtype=tl.float32)
    for i in tl.static_range(TOP_K):
        best = tl.argmax(left, axis=1)
        chosen = e[None, :] == best[:, None]
        value = tl.sum(tl.where(chosen, scores, 0.0), axis=1)
        probs = tl.where(slot[None, :] == i, value[:, None], probs)
        left = tl.where(chosen, -1e30, left)
        tl.store(ids_ptr + (h * S + rows) * TOP_K + i, best.to(tl.int64), mask=rows < S)
    probs = probs / tl.maximum(tl.sum(probs, axis=1), 1e-12)[:, None] * scale
    out = probs_ptr + (h * S + rows[:, None]) * TOP_K + slot[None, :]
    tl.store(out, probs, mask=(rows[:, None] < S) & (slot[None, :] < TOP_K))


def route(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """x [S, h, d] bf16 (heads contiguous), router weight [h * E, d] and bias [h * E] fp32 -> per head the ``top_k``
    experts of the largest sigmoid(logit) + bias: their sigmoids, normalized to sum to ``scale``, and ids, [h, S, top_k].
    """
    S, h, d = x.shape
    if x.stride()[1:] != (d, 1):
        raise ValueError(f"the heads of {tuple(x.shape)} are not contiguous: strides {x.stride()}")
    E = weight.shape[0] // h
    probs = x.new_empty(h, S, top_k, dtype=torch.float32)
    ids = x.new_empty(h, S, top_k, dtype=torch.int64)
    rows = 64
    _route[(triton.cdiv(S, rows) * h,)](
        x, weight.contiguous(), bias.contiguous(), probs, ids, S, x.stride(0), scale,
        H=h, D=d, E=E, TOP_K=top_k, ROWS=rows, EXPERTS=triton.next_power_of_2(max(E, 16)), STEP=64,
        SLOTS=triton.next_power_of_2(top_k),
    )  # fmt: skip
    return probs, ids
