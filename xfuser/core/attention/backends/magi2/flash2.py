"""Explicit FlashAttention-2 varlen path with real LSE and no probability matrix."""

from __future__ import annotations

import torch

from xfuser.core.attention.backends.magi2.plan import AttentionPlan


def flash2_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    plan: AttentionPlan,
    sink: torch.Tensor | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.dtype not in (torch.float16, torch.bfloat16) or q.shape[-1] % 8:
        raise NotImplementedError("flash2 MAGI mode requires FP16/BF16 with head_dim divisible by eight")
    if any(not intervals for intervals in plan.key_ranges):
        raise NotImplementedError("flash2 MAGI mode does not support query samples with empty KV")
    if q.shape[0] == 0:
        return torch.empty_like(q), torch.empty((q.shape[1], 0), device=q.device, dtype=torch.float32)
    try:
        from flash_attn.flash_attn_interface import _wrapped_flash_attn_varlen_forward
    except ImportError as exc:
        raise RuntimeError("flash2 mode requires the FlashAttention-2 varlen forward interface") from exc
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    cq = cu_seqlens_q.to(device=q.device, dtype=torch.int32).contiguous()
    ck = cu_seqlens_k.to(device=q.device, dtype=torch.int32).contiguous()
    max_q = plan.max_seqlen_q if plan.max_seqlen_q is not None else q.shape[0]
    max_k = plan.max_seqlen_k if plan.max_seqlen_k is not None else k.shape[0]
    # Use the actual forward API explicitly disabling return_softmax. Asking a
    # high-level API for attention probabilities just to get LSE is unnecessary.
    result = _wrapped_flash_attn_varlen_forward(
        q,
        k,
        v,
        cq,
        ck,
        max_q,
        max_k,
        0.0,
        scale,
        causal=False,
        window_size_left=-1,
        window_size_right=-1,
        softcap=0.0,
        alibi_slopes=None,
        return_softmax=False,
        block_table=None,
    )
    out, lse = result[:2]
    if out.shape != q.shape or lse.shape != (q.shape[1], q.shape[0]) or lse.dtype != torch.float32:
        raise RuntimeError("unsupported FlashAttention-2 output/LSE ABI")
    if len(result) >= 3 and isinstance(result[2], torch.Tensor) and result[2].numel():
        raise RuntimeError("FlashAttention-2 unexpectedly returned a probability matrix")
    if sink is None or sink.numel() == 0:
        return out, lse
    from xfuser.core.attention.backends.magi2.sink import correct_sink

    return correct_sink(out, lse, sink)
