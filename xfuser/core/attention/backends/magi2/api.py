"""Exact inference-only MAGI attention entrypoints and bounded mathematical oracles."""

from __future__ import annotations

import math

import torch

from xfuser.core.attention.backends.magi2.plan import AttentionPlan, full_union_plan, varlen_plan

_ORACLE_SCORE_LIMIT = 1_000_000


def _validate(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sink: torch.Tensor | None = None) -> None:
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("MAGI attention takes packed [tokens, heads, head_dim] tensors")
    if k.shape != v.shape or q.shape[-1] != k.shape[-1]:
        raise ValueError("Q/K/V must have equal head dimensions and K/V shapes")
    if q.shape[1] <= 0 or k.shape[1] <= 0 or q.shape[1] % k.shape[1]:
        raise ValueError("query heads must be a positive multiple of KV heads")
    if q.shape[-1] <= 0:
        raise ValueError("head dimension must be positive")
    if q.device != k.device or q.device != v.device or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Q/K/V must share device and floating dtype")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("Q/K/V must be floating tensors")
    if sink is not None:
        if sink.ndim != 2 or sink.shape[1] != q.shape[1] or sink.device != q.device or not sink.is_floating_point():
            raise ValueError("sink must have sh-layout [num_sinks, query_heads] on the Q device")


def _scale(q: torch.Tensor, softmax_scale: float | None) -> float:
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale):
        raise ValueError("softmax scale must be finite")
    return scale


def _check_plan(plan: AttentionPlan, q: torch.Tensor, k: torch.Tensor, kind: str) -> None:
    if plan.kind != kind or plan.query_length != q.shape[0] or plan.key_length != k.shape[0]:
        raise ValueError("attention plan does not match call kind or token counts")


def _check_cuda_inference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sink: torch.Tensor | None) -> None:
    if q.device.type != "cuda":
        raise RuntimeError(
            "production MAGI attention requires CUDA; use the explicit bounded reference oracle for tests"
        )
    if q.dtype == torch.float64 or q.shape[-1] > 256:
        raise NotImplementedError("MAGI inference supports FP16/BF16/FP32 and head_dim <= 256")
    if sink is not None and sink.dtype != torch.float32:
        raise ValueError("native MAGI sink logits must be FP32; do not silently cast learned parameters")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v) + (() if sink is None else (sink,))):
        raise NotImplementedError("MAGI Triton attention is inference-only")


def _launch(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plan: AttentionPlan, sink: torch.Tensor | None, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_cuda_inference(q, k, v, sink)
    from xfuser.core.attention.backends.magi2.kernel import launch_attention

    return launch_attention(q, k, v, plan, sink, scale)


def preview_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    sink: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    softcap: float = 0.0,
    plan: AttentionPlan | None = None,
    implementation: str = "triton",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bidirectional per-sample attention with denominator-only sh-layout sink logits.

    Output is packed [Tq,Hq,D]; LSE is natural-log [Hq,Tq], including the sinks.
    Supply a prebuilt plan to avoid copying static cumulative lengths to CPU each layer.
    """
    _validate(q, k, v, sink)
    if softcap > 0:
        raise NotImplementedError("positive attention softcap is not validated by the MAGI backend")
    plan = varlen_plan(cu_seqlens_q, cu_seqlens_k) if plan is None else plan
    _check_plan(plan, q, k, "varlen")
    scale = _scale(q, softmax_scale)
    if implementation == "triton":
        return _launch(q, k, v, plan, sink, scale)
    if implementation == "flash2":
        _check_cuda_inference(q, k, v, sink)
        from xfuser.core.attention.backends.magi2.flash2 import flash2_attention

        return flash2_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, plan, sink, scale)
    raise ValueError("MAGI implementation must be explicitly 'triton' or 'flash2'")


def refiner_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    attn_type_map: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    plan: AttentionPlan | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FULL-union attention; overlapping relations never duplicate a key.

    Uncovered queries have zero output and -inf LSE. Geometry is explicit: a
    dense or causal relation is never inferred from absent Refiner metadata.
    """
    _validate(q, k, v)
    if plan is None:
        plan = full_union_plan(
            q_ranges, k_ranges, query_length=q.shape[0], key_length=k.shape[0], attn_type_map=attn_type_map
        )
    _check_plan(plan, q, k, "full_union")
    return _launch(q, k, v, plan, None, _scale(q, softmax_scale))


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: AttentionPlan,
    sink: torch.Tensor | None,
    scale: float,
    native_sink_rounding: bool = True,
    lse_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.shape[0] * k.shape[0] * q.shape[1] > _ORACLE_SCORE_LIMIT or sum(t.numel() for t in (q, k, v)) > 4_000_000:
        raise ValueError(
            "reference oracle is restricted to small score matrices and activations, not a production fallback"
        )
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf = q.to(dtype).transpose(0, 1)
    kf = k.to(dtype).repeat_interleave(q.shape[1] // k.shape[1], dim=1).transpose(0, 1)
    vf = v.to(dtype).repeat_interleave(q.shape[1] // k.shape[1], dim=1).transpose(0, 1)
    out = torch.zeros_like(q)
    lse = torch.full((q.shape[1], q.shape[0]), -torch.inf, dtype=dtype, device=q.device)
    for (qa, qb), intervals in zip(plan.query_ranges, plan.key_ranges):
        indices = [index for start, end in intervals for index in range(start, end)]
        scores = torch.matmul(qf[:, qa:qb], kf[:, indices].transpose(-1, -2)) * scale
        if sink is not None and sink.shape[0]:
            sink_scores = sink.to(dtype).T[:, None, :].expand(-1, qb - qa, -1)
            denominator_scores = torch.cat([scores, sink_scores], dim=-1)
        else:
            denominator_scores = scores
        normalizer = torch.logsumexp(denominator_scores, dim=-1)
        real_normalizer = torch.logsumexp(scores, dim=-1) if native_sink_rounding else normalizer
        probabilities = torch.exp(scores - real_normalizer[..., None])
        probabilities = torch.where(torch.isneginf(real_normalizer[..., None]), 0.0, probabilities)
        result = torch.matmul(probabilities, vf[:, indices])
        if native_sink_rounding and sink is not None and sink.shape[0]:
            result = result.to(q.dtype).to(dtype)
            correction = torch.exp(real_normalizer - normalizer)
            correction = torch.where(torch.isneginf(real_normalizer), 0.0, correction)
            result = result * correction[..., None]
        out[qa:qb] = result.transpose(0, 1).to(q.dtype)
        lse[:, qa:qb] = normalizer
    return out, lse.to(lse_dtype)


def preview_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    sink: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    softcap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Native inference oracle, including real-key output rounding before sink correction.

    FP16/BF16 output is rounded twice when sinks are present, matching the pinned
    FA3-with-sink path. Use preview_math_reference for the distinct FP64 math oracle.
    """
    _validate(q, k, v, sink)
    if softcap > 0:
        raise NotImplementedError("positive softcap is not supported by this oracle")
    plan = varlen_plan(cu_seqlens_q, cu_seqlens_k)
    _check_plan(plan, q, k, "varlen")
    return _reference(q, k, v, plan, sink, _scale(q, softmax_scale))


def preview_math_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    sink: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Small CPU FP64 mathematical oracle, intentionally without native BF16 intermediate rounding."""
    _validate(q, k, v, sink)
    if q.shape[0] * k.shape[0] * q.shape[1] > _ORACLE_SCORE_LIMIT or sum(t.numel() for t in (q, k, v)) > 4_000_000:
        raise ValueError("reference oracle is restricted to small score matrices and activations")
    plan = varlen_plan(cu_seqlens_q, cu_seqlens_k)
    _check_plan(plan, q, k, "varlen")
    q64, k64, v64 = (t.detach().to(device="cpu", dtype=torch.float64) for t in (q, k, v))
    sink64 = None if sink is None else sink.detach().to(device="cpu", dtype=torch.float64)
    return _reference(
        q64, k64, v64, plan, sink64, _scale(q, softmax_scale), native_sink_rounding=False, lse_dtype=torch.float64
    )


def refiner_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    attn_type_map: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bounded mathematical oracle for exact union masks, never an automatic fallback."""
    _validate(q, k, v)
    plan = full_union_plan(
        q_ranges, k_ranges, query_length=q.shape[0], key_length=k.shape[0], attn_type_map=attn_type_map
    )
    return _reference(q, k, v, plan, None, _scale(q, softmax_scale))
