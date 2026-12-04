"""MXFP6 (E2M3, E8M0 scale per 32 values) fake quantization, for quality experiments only.

Used by the tests and quality experiments (not on the model path): rounding a tensor through an MX
format reproduces what an MX GEMM computes with, without its kernel.
"""

import torch

E2M3_MAX = 7.5


def fake_mxfp6(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Round x (any shape, last dim a multiple of `block`) to MXFP6 E2M3 with a power-of-two scale per
    block of `block` values along the last dim, and back to x's dtype."""
    shape, dtype = x.shape, x.dtype
    v = x.float().reshape(-1, block)
    amax = v.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    # E8M0 scale: the power of two that brings the block maximum into E2M3's range.
    scale = torch.exp2(torch.ceil(torch.log2(amax / E2M3_MAX)))
    y = v / scale
    a = y.abs()
    # E2M3: subnormal step 1/8 below 1; above, 3 mantissa bits per binade (exponents 0..2).
    e = torch.floor(torch.log2(a.clamp_min(1.0))).clamp(0, 2)
    step = torch.exp2(e - 3)
    q = (torch.round(a / step) * step).clamp(max=E2M3_MAX)
    return (torch.sign(y) * q * scale).reshape(shape).to(dtype)


# MX element formats: (min exponent, max exponent, mantissa bits, max value)
MX_FORMATS = {"mxfp8": (-6, 8, 3, 448.0), "mxfp6": (0, 2, 3, 7.5), "mxfp4": (0, 2, 1, 6.0)}


def fake_mx(x: torch.Tensor, fmt: str, block: int = 32) -> torch.Tensor:
    """Round x through an MX format (E4M3 / E2M3 / E2M1 elements, E8M0 power-of-two scale per block of
    `block` values along the last dim) and back to x's dtype."""
    emin, emax, mbits, vmax = MX_FORMATS[fmt]
    shape, dtype = x.shape, x.dtype
    v = x.float().reshape(-1, block)
    amax = v.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    scale = torch.exp2(torch.ceil(torch.log2(amax / vmax)))
    y = v / scale
    a = y.abs()
    e = torch.floor(torch.log2(a.clamp_min(2.0**emin))).clamp(emin, emax)
    step = torch.exp2(e - mbits)
    q = (torch.round(a / step) * step).clamp(max=vmax)
    return (torch.sign(y) * q * scale).reshape(shape).to(dtype)
