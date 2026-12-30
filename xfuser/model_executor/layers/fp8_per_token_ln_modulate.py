"""``(1 + scale) * LayerNorm(x) + shift`` and its per-token FP8 quantization in one Triton kernel.

What it replaces
----------------
A modulated transformer block hands ``(1 + scale) * LayerNorm(x) + shift`` to its Q, K, V and feed-forward
projections. On per-token FP8 linears (``fp8_per_token_linear``) one kernel writes that tensor in bf16, and then
each GEMM quantizes it again. This kernel writes only what the GEMMs read: the FP8 codes ``[rows, K]`` and one
fp32 scale per row, which every projection of the block takes.

Numerics
--------
fp32 throughout, with the one bf16 rounding of the compiled path it replaces: that of the modulated input, before
it is quantized. A row's scale is its maximum divided by the FP8 maximum, where AITER's quantizer multiplies by the
inverse: over half of the scales differ by that rounding, and about 0.1 % of the codes.
"""

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - only where Triton is absent
    triton = None

FP8_DTYPE = torch.float8_e4m3fn


def available() -> bool:
    return triton is not None


if triton is not None:

    @triton.jit
    def _kernel(
        x_ptr,
        shift_ptr,
        scale_ptr,
        text_ptr,
        text_shift_ptr,
        text_scale_ptr,
        codes_ptr,
        row_scales_ptr,
        TEXT_ROWS,
        K: tl.constexpr,
        EPS: tl.constexpr,
        FP8_MAX: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # One row per program: the text rows first, then the rows of x, each with its segment's modulation.
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < K
        if row < TEXT_ROWS:
            x = tl.load(text_ptr + row * K + cols, mask=mask, other=0.0).to(tl.float32)
            shift = tl.load(text_shift_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            scale = tl.load(text_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(x_ptr + (row - TEXT_ROWS) * K + cols, mask=mask, other=0.0).to(tl.float32)
            shift = tl.load(shift_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            scale = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        x = tl.where(mask, x - tl.sum(x, 0) / K, 0.0)
        x = x * tl.rsqrt(tl.sum(x * x, 0) / K + EPS)
        # Each GEMM would quantize the bf16 value.
        y = ((1.0 + scale) * x + shift).to(tl.bfloat16).to(tl.float32)

        # The floor keeps a row of zeros finite: its codes are 0.
        row_scale = tl.maximum(tl.max(tl.abs(y), 0) / FP8_MAX, 1e-30)
        tl.store(row_scales_ptr + row, row_scale)
        tl.store(codes_ptr + row * K + cols, (y * (1.0 / row_scale)).to(tl.float8e4nv), mask=mask)


@torch.library.custom_op("xfuser::fp8_per_token_ln_modulate", mutates_args=())
def _fp8_per_token_ln_modulate(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    text: Optional[torch.Tensor] = None,
    text_shift: Optional[torch.Tensor] = None,
    text_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    text_rows, k = 0 if text is None else text.shape[0], x.shape[1]
    rows = text_rows + x.shape[0]
    codes = torch.empty((rows, k), dtype=FP8_DTYPE, device=x.device)
    row_scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if text is None:
        text, text_shift, text_scale = x, shift, scale  # not read: there are no text rows
    if rows:
        _kernel[(rows,)](
            *(t.contiguous() for t in (x, shift, scale, text, text_shift, text_scale)),
            codes,
            row_scales,
            text_rows,
            K=k,
            EPS=eps,
            FP8_MAX=torch.finfo(FP8_DTYPE).max,
            BLOCK=triton.next_power_of_2(k),
            num_warps=1,
        )
    return codes, row_scales


@_fp8_per_token_ln_modulate.register_fake
def _(x, shift, scale, eps, text=None, text_shift=None, text_scale=None):
    rows = x.shape[0] + (0 if text is None else text.shape[0])
    return x.new_empty((rows, x.shape[1]), dtype=FP8_DTYPE), x.new_empty((rows, 1), dtype=torch.float32)


def ln_modulate_fp8(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    text: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 codes [rows, K] and fp32 scales [rows, 1] of ``(1 + scale) * LayerNorm(x) + shift``, a LayerNorm without
    affine over the rows of ``x`` [rows, K]; ``shift`` and ``scale`` are [K]. ``text``, a second (x, shift, scale),
    goes first, as in a joint block's [text, image] sequence."""
    return torch.ops.xfuser.fp8_per_token_ln_modulate(x, shift, scale, eps, *(text or ()))
