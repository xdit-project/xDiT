# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: the stream mixing of MAGI-2's hyper-connections as Triton kernels.

"""The two passes of a hyper-connection over the residual streams, each one Triton kernel that reads every stream once.

They compute in FP32 and round once to BF16, as the PyTorch expressions in their docstrings do. torch.compile's kernels
for the same expressions read the streams once per output stream.
"""

import torch
import triton
import triton.language as tl

_ROWS, _STEP = 2, 512  # rows and channels of a program's tile


@triton.jit
def _mix_in(s_ptr, pre_ptr, x_ptr, T, C, N: tl.constexpr, ROWS: tl.constexpr, STEP: tl.constexpr):
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)[:, None]
    for start in range(0, C, STEP):
        cols = (start + tl.arange(0, STEP))[None, :]
        mask = (rows < T) & (cols < C)
        x = tl.zeros((ROWS, STEP), dtype=tl.float32)
        for j in tl.static_range(N):
            weight = tl.load(pre_ptr + rows * N + j, mask=rows < T, other=0.0).to(tl.float32)
            x += weight * tl.load(s_ptr + (rows * N + j) * C + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(x_ptr + rows * C + cols, x.to(tl.bfloat16), mask=mask)


@triton.jit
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


def mix_in(s: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """sum_j pre[j] * s[j]: streams s [T, n, c], weights pre [T, n] -> [T, c], all bf16."""
    T, n, c = s.shape
    x = s.new_empty(T, c)
    _mix_in[(triton.cdiv(T, _ROWS),)](s.contiguous(), pre.contiguous(), x, T, c, n, ROWS=_ROWS, STEP=_STEP)
    return x


def mix_out(s: torch.Tensor, out: torch.Tensor, post: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    """sum_j res[i, j] * s[j] + post[i] * out for each of the 4 streams i: s [T, 4, c], out [T, c], post [T, 4] and res
    [T, 4, 4] -> [T, 4, c], all bf16."""
    T, n, c = s.shape
    if n != 4:
        raise NotImplementedError(f"the hyper-connection kernel mixes 4 streams, got {n}")
    mixed = torch.empty_like(s, memory_format=torch.contiguous_format)
    s, out, post, res = (t.contiguous() for t in (s, out, post, res))
    _mix_out[(triton.cdiv(T, _ROWS),)](s, out, post, res, mixed, T, c, ROWS=_ROWS, STEP=_STEP)
    return mixed
