"""RMSNorm for the Optimist trunk.

The unfused epilogue was a bf16-to-fp32 copy, ``pow``, ``mean``, ``rsqrt``, and
the cast back. Statistics stay in fp32.

On ROCm, a plain norm (a weight, no AdaLN) goes through AITER's HIP
``rms_norm``. That is the Q and K norm. An AdaLN norm keeps scale and shift in
the Triton kernel, ``y * (1 + scale) + shift`` before the store. Splitting that
scale-shift back out is slower than the fused kernel. NVIDIA stays on Triton
for both.
"""

from __future__ import annotations

import torch

_TRITON = None
_AITER_FAILED = False


def _triton():
    global _TRITON
    if _TRITON is None:
        try:
            import triton
            import triton.language as tl
        except ImportError:
            _TRITON = False
        else:
            _TRITON = (triton, tl)
    return _TRITON


def rms_norm_eager(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
) -> torch.Tensor:
    """The reference formula. ``scale`` and ``shift`` broadcast over every axis but the last."""
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    y = y.to(dtype=x.dtype)
    if scale is None:
        return y
    if shift is None:
        raise ValueError("AdaLN shift is required when scale is set")
    return y * (1 + _as_token_broadcast(scale, y)) + _as_token_broadcast(shift, y)


def _as_token_broadcast(value: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Insert singleton token axes so ``[batch, channels]`` lines up with ``[batch, tokens, channels]``."""
    while value.ndim < like.ndim:
        value = value.unsqueeze(-2)
    return value


def _output_cast(tl, dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float16:
        return tl.float16
    if dtype == torch.float32:
        return tl.float32
    raise TypeError(f"RMSNorm fusion supports bf16, fp16, and fp32, got {dtype}")


def _aiter_plain(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor | None:
    """AITER HIP RMSNorm for a plain row. None when the fast kernel does not apply.

    The HIP kernel wants a 2-D bf16 or fp16 row of width at most 8192 and a
    multiple of 8, which is the Optimist trunk width. Wider or odd rows stay on
    Triton. A missing or failing AITER import falls back once.
    """
    global _AITER_FAILED
    if _AITER_FAILED or getattr(torch.version, "hip", None) is None or not x.is_cuda:
        return None
    cols = x.shape[-1]
    if x.dtype not in (torch.bfloat16, torch.float16) or cols == 0 or cols > 8192 or cols % 8 != 0:
        return None
    try:
        import aiter
    except ImportError:
        _AITER_FAILED = True
        return None
    flat = x.reshape(-1, cols)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    if weight is None:
        scale = torch.ones(cols, device=flat.device, dtype=flat.dtype)
    else:
        scale = weight.detach().reshape(cols)
        if scale.dtype != flat.dtype:
            scale = scale.to(dtype=flat.dtype)
        if not scale.is_contiguous():
            scale = scale.contiguous()
    try:
        out = aiter.rms_norm(flat, scale, float(eps))
    except Exception:
        _AITER_FAILED = True
        return None
    return out.view_as(x)


def optimist_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
) -> torch.Tensor:
    """Plain norms use AITER on ROCm. AdaLN norms stay on the fused Triton kernel."""
    if scale is None:
        plain = _aiter_plain(x, weight, eps)
        if plain is not None:
            return plain
    fused = fused_rms_norm(x, weight, eps, scale, shift)
    if fused is not None:
        return fused
    return rms_norm_eager(x, weight, eps, scale, shift)


def fused_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Return the fused result, or None when Triton is not available."""
    loaded = _triton()
    if loaded is False or not x.is_cuda:
        return None
    if x.numel() == 0 or x.shape[-1] == 0:
        return x.clone()
    triton, tl = loaded
    cols = x.shape[-1]
    rows = x.numel() // cols
    # A 3-D activation is [batch, tokens, channels]. A 2-D one has one token per row.
    tokens = x.shape[-2] if x.ndim >= 3 else 1
    flat = x.reshape(rows, cols)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    out = torch.empty_like(flat)
    has_weight = weight is not None
    if has_weight:
        weight = weight.reshape(cols).contiguous()
    has_affine = scale is not None
    if has_affine:
        if shift is None:
            raise ValueError("AdaLN shift is required when scale is set")
        scale, tokens = _affine_batch(scale, rows, tokens, cols)
        shift, shift_tokens = _affine_batch(shift, rows, tokens, cols)
        if shift_tokens != tokens:
            raise ValueError(f"AdaLN scale groups rows by {tokens}, shift by {shift_tokens}")
    else:
        scale = flat
        shift = flat
    block = 1024 if cols > 1024 else triton.next_power_of_2(cols)
    kernel = _kernel(triton, tl)
    kernel[(rows,)](
        flat,
        weight if has_weight else flat,
        scale,
        shift,
        out,
        cols,
        tokens,
        eps,
        HAS_WEIGHT=has_weight,
        HAS_AFFINE=has_affine,
        BLOCK=block,
        OUT_DTYPE=_output_cast(tl, x.dtype),
    )
    return out.view_as(x)


def _affine_batch(value: torch.Tensor, rows: int, tokens: int, cols: int) -> tuple[torch.Tensor, int]:
    """Return ``[groups, C]`` and the token count that maps a flat row onto a group.

    The kernel loads group ``row // tokens``. A vector ``[C]`` uses one group and
    ``tokens == rows``. ``[batch, C]`` uses the activation's token count.
    """
    tensor = value.reshape(-1, cols).contiguous()
    groups = tensor.shape[0]
    if groups == 1:
        return tensor, rows
    if groups * tokens == rows:
        return tensor, tokens
    if groups == rows:
        return tensor, 1
    raise ValueError(f"AdaLN row count {groups} does not broadcast over {rows} rows of width {cols}")


def _kernel(triton, tl):
    cached = getattr(_kernel, "_fn", None)
    if cached is not None:
        return cached

    @triton.jit
    def rms_norm_kernel(
        x_ptr,
        w_ptr,
        scale_ptr,
        shift_ptr,
        y_ptr,
        n_cols,
        n_tokens,
        eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_AFFINE: tl.constexpr,
        BLOCK: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
    ):
        row = tl.program_id(0)
        x_row = x_ptr + row * n_cols
        y_row = y_ptr + row * n_cols
        acc = tl.zeros((), dtype=tl.float32)
        for start in tl.range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < n_cols
            values = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(values * values, axis=0)
        inv = tl.rsqrt(acc / n_cols + eps)
        batch = row // n_tokens
        affine_row = scale_ptr + batch * n_cols
        shift_row = shift_ptr + batch * n_cols
        for start in tl.range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < n_cols
            values = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32) * inv
            if HAS_WEIGHT:
                values *= tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            # Match the eager path: round to the activation dtype, then upcast
            # for the AdaLN mul, which PyTorch computes with a float functor.
            rounded = values.to(OUT_DTYPE).to(tl.float32)
            if HAS_AFFINE:
                scale = tl.load(affine_row + cols, mask=mask, other=0.0).to(tl.float32)
                shift = tl.load(shift_row + cols, mask=mask, other=0.0).to(tl.float32)
                rounded = rounded * (1.0 + scale) + shift
            tl.store(y_row + cols, rounded.to(OUT_DTYPE), mask=mask)

    _kernel._fn = rms_norm_kernel
    return rms_norm_kernel
