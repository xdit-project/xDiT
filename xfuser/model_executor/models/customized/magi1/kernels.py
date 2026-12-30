"""PyTorch versions of the flash-attn and FlashInfer functions that MAGI-1 imports.

MAGI-1 imports these libraries at module load. Where they are not installed (for example
on ROCm), ``stand_in_modules`` supplies modules with these functions while the MAGI-1
modules import, and removes them afterwards. Shapes follow the flash-attn API:
``q, k, v`` are ``[batch, seqlen, heads, head_dim]``, or ``[total_tokens, heads,
head_dim]`` for the variable-length form; ``k`` and ``v`` may have fewer heads (GQA).
"""

import contextlib
import importlib.util
import sys
import types
from typing import Callable, Iterator, Optional

import torch
import torch.nn.functional as F


# Attention over [batch, heads, seqlen, head_dim] tensors with equal head counts, for
# example xDiT's attention backend. None uses PyTorch SDPA.
_dense_attention: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None
_BACKEND_DTYPES = (torch.bfloat16, torch.float16)


def set_dense_attention(function: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]]) -> None:
    """Send non-causal, default-scale attention in half precision to ``function``; None restores SDPA."""
    global _dense_attention
    _dense_attention = function


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    deterministic: bool = False,
    **_: object,
) -> torch.Tensor:
    """Attention over ``[batch, seqlen, heads, head_dim]`` tensors."""
    if dropout_p:
        raise ValueError("Attention dropout is not supported at inference")
    if (
        _dense_attention is not None
        and not causal
        and softmax_scale is None
        and q.dtype in _BACKEND_DTYPES
        and k.dtype == q.dtype
        and v.dtype == q.dtype
    ):
        query, key, value = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        groups = query.shape[1] // key.shape[1]
        if groups > 1:
            # Backends take equal head counts; each K/V head serves `groups` query heads.
            key = key.repeat_interleave(groups, dim=1)
            value = value.repeat_interleave(groups, dim=1)
        return _dense_attention(query, key, value).transpose(1, 2)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=causal,
        scale=softmax_scale,
        enable_gqa=q.shape[2] != k.shape[2],
    )
    return out.transpose(1, 2)


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    deterministic: bool = False,
    **_: object,
) -> torch.Tensor:
    """Attention over packed sequences: segment i is ``cu_seqlens[i]:cu_seqlens[i + 1]``."""
    starts_q = cu_seqlens_q.tolist()
    starts_k = cu_seqlens_k.tolist()
    out = torch.empty_like(q)
    for index in range(len(starts_q) - 1):
        q_slice = slice(starts_q[index], starts_q[index + 1])
        k_slice = slice(starts_k[index], starts_k[index + 1])
        if q_slice.start == q_slice.stop:
            continue
        out[q_slice] = flash_attn_func(
            q[q_slice].unsqueeze(0),
            k[k_slice].unsqueeze(0),
            v[k_slice].unsqueeze(0),
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
        ).squeeze(0)
    return out


def flash_attn_qkvpacked_func(qkv: torch.Tensor, dropout_p: float = 0.0, **kwargs: object) -> torch.Tensor:
    """Attention over a packed ``[batch, seqlen, 3, heads, head_dim]`` tensor."""
    q, k, v = qkv.unbind(dim=2)
    return flash_attn_func(q, k, v, dropout_p=dropout_p, **kwargs)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
    inplace: bool = False,
    **_: object,
) -> torch.Tensor:
    """Rotary embedding of ``x [batch, seqlen, heads, head_dim]`` with ``cos, sin [seqlen, rotary_dim / 2]``.

    The first ``rotary_dim`` channels rotate: as pairs (2i, 2i + 1) when ``interleaved``,
    else as the two halves of the rotary channels. The other channels pass through.
    """
    rotary_dim = cos.shape[-1] * 2
    seqlen = x.shape[1]
    cos = cos[:seqlen].to(torch.float32)[None, :, None, :]
    sin = sin[:seqlen].to(torch.float32)[None, :, None, :]
    rotary = x[..., :rotary_dim].to(torch.float32)
    if interleaved:
        first, second = rotary[..., 0::2], rotary[..., 1::2]
        rotated = torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2)
    else:
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
    out = torch.cat((rotated.to(x.dtype), x[..., rotary_dim:]), dim=-1)
    if inplace:
        x.copy_(out)
        return x
    return out


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """SiLU of the first half of the last dimension times the second half."""
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


def bmm_fp8(*args: object, **kwargs: object) -> torch.Tensor:
    raise NotImplementedError("MAGI-1 FP8 checkpoints need FlashInfer's bmm_fp8, which this environment lacks")


def _module(name: str, **attributes: object) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


def _stand_ins() -> dict:
    modules = {}
    if importlib.util.find_spec("flash_attn") is None:
        modules.update(
            {
                "flash_attn": _module(
                    "flash_attn",
                    flash_attn_func=flash_attn_func,
                    flash_attn_varlen_func=flash_attn_varlen_func,
                    flash_attn_qkvpacked_func=flash_attn_qkvpacked_func,
                ),
                "flash_attn.flash_attn_interface": _module(
                    "flash_attn.flash_attn_interface", flash_attn_func=flash_attn_func
                ),
                "flash_attn.layers": _module("flash_attn.layers"),
                "flash_attn.layers.rotary": _module("flash_attn.layers.rotary", apply_rotary_emb=apply_rotary_emb),
            }
        )
    if importlib.util.find_spec("flashinfer") is None:
        activation = _module("flashinfer.activation", silu_and_mul=silu_and_mul)
        gemm = _module("flashinfer.gemm", bmm_fp8=bmm_fp8)
        modules.update(
            {
                "flashinfer": _module("flashinfer", activation=activation, gemm=gemm),
                "flashinfer.activation": activation,
                "flashinfer.gemm": gemm,
            }
        )
    return modules


@contextlib.contextmanager
def stand_in_modules() -> Iterator[None]:
    """Provide the missing flash-attn and FlashInfer modules while the MAGI-1 modules import."""
    modules = _stand_ins()
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
