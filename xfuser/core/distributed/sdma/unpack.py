"""The output unpack of an SDMA Ulysses call as one Triton kernel: a head group's out inbox,
[P][b][s][h][d] (each peer's rows contiguous), into its heads of the [b][s][P][H][d] output.

torch's copy of the permuted view moves the same bytes at under half the speed: its rows are runs
of only h * d elements (2 * 3 heads of 128 = 768 bytes at Wan's shape).
"""

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _place_heads(
        src, dst, batch, rows, width, row_stride, rank_stride, col_off, ROWS: tl.constexpr, BLOCK: tl.constexpr
    ):
        # Program (row block, peer * batch + item, column block); offsets in int64 for large outputs.
        pb = tl.program_id(1).to(tl.int64)
        p, bi = pb // batch, pb % batch
        r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)[:, None]
        c = tl.program_id(2).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)[None, :]
        mask = (r < rows) & (c < width)
        x = tl.load(src + (pb * rows + r) * width + c, mask=mask)
        tl.store(dst + (bi * rows + r) * row_stride + p * rank_stride + col_off + c, x, mask=mask)

except ImportError:  # pragma: no cover - only where Triton is absent
    triton = None

_ROWS = 8


def place_heads(result: torch.Tensor, src: torch.Tensor, offset: int) -> None:
    """result[:, :, :, offset : offset + h] = src.permute(1, 2, 0, 3, 4), for a contiguous
    result [b, s, P, H, d] and src [P, b, s, h, d]."""
    P, b, s, h, d = src.shape
    if triton is None or not src.is_cuda or not (src.is_contiguous() and result.is_contiguous()):
        result[:, :, :, offset : offset + h].copy_(src.permute(1, 2, 0, 3, 4))
        return
    width, H = h * d, result.shape[3]
    block = min(1024, triton.next_power_of_2(width))
    grid = (triton.cdiv(s, _ROWS), P * b, triton.cdiv(width, block))
    _place_heads[grid](src, result, b, s, width, P * H * d, H * d, offset * d, ROWS=_ROWS, BLOCK=block)
