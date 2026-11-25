"""Attention with sink tokens on ROCm, standing in for FA3 and MagiAttention's FA3 sink interface.

AITER FMHA returns the output and its log-sum-exp; sink tokens are logits with no value, so the
sink is folded in afterwards, as MagiAttention's correct_attn_out_lse_with_sink does for layout "sh":
    lse_sink = logsumexp_s(sink[s, h])
    out <- out * sigmoid(lse - lse_sink),   lse <- logaddexp(lse, lse_sink)
Inference only: there is no backward.
"""
from typing import Optional

import torch


def _aiter():
    import aiter

    return aiter


def correct_out_lse_with_sink(out: torch.Tensor, lse: torch.Tensor, sink: Optional[torch.Tensor]):
    """out [T, H, D], lse [H, T] fp32, sink [S, H]."""
    if sink is None:
        return out, lse
    lse_sink = torch.logsumexp(sink.float(), dim=0)  # [H]
    w = torch.sigmoid(lse - lse_sink[:, None])  # [H, T]
    out = (out.float() * w.transpose(0, 1).unsqueeze(-1)).to(out.dtype)
    return out, torch.logaddexp(lse, lse_sink[:, None])


def _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal):
    return _aiter().flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q.int(),
        cu_seqlens_k.int(),
        int(max_seqlen_q),
        int(max_seqlen_k),
        softmax_scale=softmax_scale,
        causal=bool(causal),
        return_lse=True,
    )


class _FA3:
    """flash_attn_3_cuda.fwd for the varlen, non-causal, unwindowed calls MAGI-2 makes."""

    @staticmethod
    def fwd(q, k, v, k_new, v_new, qv, out, cu_seqlens_q, cu_seqlens_k, cu_seqlens_k_new, seqused_q,
            seqused_k, max_seqlen_q, max_seqlen_k, page_table, kv_batch_idx, leftpad_k, rotary_cos,
            rotary_sin, seqlens_rotary, q_descale, k_descale, v_descale, softmax_scale, causal,
            window_size_left, window_size_right, attention_chunk, softcap, *rest):
        assert softcap is None or softcap <= 0.0, "softcap is not supported on ROCm"
        assert window_size_left < 0 and window_size_right < 0, "windowed attention is not supported on ROCm"
        return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal)


flash_attn_3_cuda = _FA3()


class FA3VarlenFuncWithSink:
    @staticmethod
    def correct_out_lse_with_sink(out, lse, sink, sink_layout="sh"):
        if sink is None:
            return out, lse
        assert sink_layout == "sh", sink_layout
        return correct_out_lse_with_sink(out, lse, sink)


def fa3_varlen_func_with_sink(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softcap=0.0,
                              sink=None, sink_layout="sh", deterministic=False, softmax_scale=None,
                              causal=False, **_):
    assert softcap is None or softcap <= 0.0, "softcap is not supported on ROCm"
    assert sink is None or sink_layout == "sh", sink_layout
    o, lse = _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal)
    return correct_out_lse_with_sink(o, lse, sink)[0]


def fa3_func_with_sink(q, k, v, softcap=0.0, sink=None, sink_layout="sh", deterministic=False,
                       softmax_scale=None, causal=False, **_):
    """q/k/v [B, S, H, D]; sink [B, S_sink, H] (the caller adds a batch dim) or [S_sink, H]."""
    assert softcap is None or softcap <= 0.0, "softcap is not supported on ROCm"
    b, s = q.shape[:2]
    cu_q = torch.arange(0, (b + 1) * s, s, device=q.device, dtype=torch.int32)
    cu_k = torch.arange(0, (b + 1) * k.shape[1], k.shape[1], device=q.device, dtype=torch.int32)
    o, lse = _varlen(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), cu_q, cu_k, s, k.shape[1],
                     softmax_scale, causal)
    if sink is not None:
        assert sink_layout == "sh", sink_layout
        o, _ = correct_out_lse_with_sink(o, lse, sink[0] if sink.dim() == 3 else sink)
    return o.view(b, s, *o.shape[1:])
