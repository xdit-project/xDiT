"""Blockwise attention for the Optimist joint trunk.

Translated from MaxDiffusion ``models/joint/attention.py`` (Apache-2.0, in the
Optimist repo). The backbone has already projected, normalized, and rotated
each stream. This module only routes them:

- observation queries attend to observation keys
- video queries attend to observation keys plus video keys, plus a residual
  video-to-action softmax when an eligibility mask is set
- each candidate action attends to the observation keys plus its own keys

History reuse across the four distilled steps is the caller passing the
observation keys and values captured on the first step back in, with
``query=None``. Action attention is dense: the key count is one candidate's
tokens, and the JAX path forces the dense kernel there.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AttentionKV:
    """Keys and values, each ``[batch, heads, tokens, head_dim]``."""

    key: torch.Tensor
    value: torch.Tensor


@dataclass
class StreamQKV:
    """One stream after rotary positions. ``query`` is None when the stream only supplies keys and values."""

    query: torch.Tensor | None
    key: torch.Tensor
    value: torch.Tensor


@dataclass
class MainBackboneKV:
    """K/V captured before the block's self-attention, for the action expert and later denoising steps."""

    k_obs: torch.Tensor
    v_obs: torch.Tensor
    k_video: torch.Tensor | None
    v_video: torch.Tensor | None
    k_action: torch.Tensor | None = None
    v_action: torch.Tensor | None = None


@dataclass
class StreamAttentionOutputs:
    """Per-stream attention, each ``[batch, tokens, heads * head_dim]``, before the output projection."""

    value: torch.Tensor | None
    obs: torch.Tensor | None
    video: torch.Tensor | None


def apply_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense attention. ``attention_mask`` is ``[batch, key_tokens]`` with True meaning keep.

    Returns ``[batch, query_tokens, heads * head_dim]``.
    """
    additive = None
    if attention_mask is not None:
        additive = torch.zeros(
            attention_mask.shape[0], 1, 1, attention_mask.shape[1], device=query.device, dtype=query.dtype
        )
        additive = additive.masked_fill(~attention_mask[:, None, None, :], float("-inf"))
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=additive)
    batch, heads, queries, dim = out.shape
    return out.transpose(1, 2).reshape(batch, queries, heads * dim)


def _fold_token_mask(mask: torch.Tensor, num_candidate_actions: int) -> torch.Tensor:
    """``[batch, candidates * tokens]`` to ``[batch * candidates, tokens]``."""
    batch, total = mask.shape
    tokens, remainder = divmod(total, num_candidate_actions)
    if remainder:
        raise ValueError(f"token count {total} must be divisible by {num_candidate_actions} candidate actions")
    return mask.reshape(batch, num_candidate_actions, tokens).reshape(batch * num_candidate_actions, tokens)


def _fold_candidates(tensor: torch.Tensor, num_candidate_actions: int) -> torch.Tensor:
    """``[batch, heads, candidates * tokens, dim]`` to ``[batch * candidates, heads, tokens, dim]``."""
    batch, heads, total, dim = tensor.shape
    tokens, remainder = divmod(total, num_candidate_actions)
    if remainder:
        raise ValueError(f"token count {total} must be divisible by {num_candidate_actions} candidate actions")
    return (
        tensor.reshape(batch, heads, num_candidate_actions, tokens, dim)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch * num_candidate_actions, heads, tokens, dim)
    )


def _broadcast_across_candidates(tensor: torch.Tensor, num_candidate_actions: int) -> torch.Tensor:
    """Repeat a shared source so every candidate sees the same keys and values."""
    batch, heads, tokens, dim = tensor.shape
    return (
        tensor[:, None]
        .expand(batch, num_candidate_actions, heads, tokens, dim)
        .reshape(batch * num_candidate_actions, heads, tokens, dim)
    )


def apply_candidate_action_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    num_candidate_actions: int,
    shared_source_kv: AttentionKV | None = None,
    shared_key_mask: torch.Tensor | None = None,
    own_key_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Each candidate attends to the shared source, then its own tokens. The softmax does not cross candidates."""
    if num_candidate_actions < 1:
        raise ValueError(f"num_candidate_actions must be positive, got {num_candidate_actions}")
    batch, heads, total, dim = query.shape
    query_by_candidate = _fold_candidates(query, num_candidate_actions)
    tokens = query_by_candidate.shape[2]
    key_parts = []
    value_parts = []
    mask_parts = []
    folded = batch * num_candidate_actions
    if shared_source_kv is not None:
        key_parts.append(_broadcast_across_candidates(shared_source_kv.key, num_candidate_actions))
        value_parts.append(_broadcast_across_candidates(shared_source_kv.value, num_candidate_actions))
        shared_keys = shared_source_kv.key.shape[2]
        if shared_key_mask is None:
            mask_parts.append(torch.ones(folded, shared_keys, dtype=torch.bool, device=query.device))
        else:
            mask_parts.append(
                shared_key_mask[:, None, :]
                .expand(batch, num_candidate_actions, shared_keys)
                .reshape(folded, shared_keys)
            )
    key_parts.append(_fold_candidates(key, num_candidate_actions))
    value_parts.append(_fold_candidates(value, num_candidate_actions))
    if own_key_mask is None:
        mask_parts.append(torch.ones(folded, tokens, dtype=torch.bool, device=query.device))
    else:
        mask_parts.append(_fold_token_mask(own_key_mask, num_candidate_actions))
    attention_mask = (
        torch.cat(mask_parts, dim=1) if shared_key_mask is not None or own_key_mask is not None else None
    )
    out = apply_attention(
        query_by_candidate, torch.cat(key_parts, dim=2), torch.cat(value_parts, dim=2), attention_mask
    )
    return out.reshape(batch, num_candidate_actions * tokens, heads * dim)


def obs_stream_from_cache(cached: MainBackboneKV) -> StreamQKV:
    """Observation keys from an earlier step. Later denoising steps do not recompute them."""
    return StreamQKV(query=None, key=cached.k_obs, value=cached.v_obs)


def route_blockwise_attention(
    value_stream: StreamQKV,
    obs_stream: StreamQKV,
    video_stream: StreamQKV | None,
    *,
    num_candidate_actions: int,
    tokens_per_candidate_action: int,
    action_horizon: int,
    expose_action_kv: bool = False,
    video_action_eligibility_mask: torch.Tensor | None = None,
    obs_key_keep: torch.Tensor | None = None,
) -> tuple[StreamAttentionOutputs, MainBackboneKV]:
    """Route one layer. See the module docstring for which stream sees which keys."""
    batch, heads, _num_obs, dim = obs_stream.key.shape
    out_obs = None
    if obs_stream.query is not None:
        out_obs = apply_attention(obs_stream.query, obs_stream.key, obs_stream.value, obs_key_keep)

    out_video = None
    if video_stream is not None:
        out_video = apply_attention(
            video_stream.query,
            torch.cat([obs_stream.key, video_stream.key], dim=2),
            torch.cat([obs_stream.value, video_stream.value], dim=2),
            None
            if obs_key_keep is None
            else torch.cat(
                [
                    obs_key_keep,
                    torch.ones(batch, video_stream.key.shape[2], dtype=torch.bool, device=obs_key_keep.device),
                ],
                dim=1,
            ),
        )
        if video_action_eligibility_mask is not None:
            if not tokens_per_candidate_action:
                raise ValueError("video_action_eligibility_mask requires action tokens")
            by_candidate = (batch, heads, num_candidate_actions, tokens_per_candidate_action, dim)
            flat = (batch, heads, num_candidate_actions * action_horizon, dim)
            key_action = value_stream.key.reshape(by_candidate)[:, :, :, :action_horizon, :].reshape(flat)
            value_action = value_stream.value.reshape(by_candidate)[:, :, :, :action_horizon, :].reshape(flat)
            out_video_action = apply_attention(video_stream.query, key_action, value_action)
            eligibility = video_action_eligibility_mask[..., None].to(out_video_action.dtype)
            out_video = out_video + out_video_action * eligibility

    out_value = None
    if tokens_per_candidate_action:
        out_value = apply_candidate_action_attention(
            value_stream.query,
            value_stream.key,
            value_stream.value,
            num_candidate_actions=num_candidate_actions,
            shared_source_kv=AttentionKV(obs_stream.key, obs_stream.value),
            shared_key_mask=obs_key_keep,
        )

    cached = MainBackboneKV(
        k_obs=obs_stream.key,
        v_obs=obs_stream.value,
        k_video=None if video_stream is None else video_stream.key,
        v_video=None if video_stream is None else video_stream.value,
        k_action=value_stream.key if expose_action_kv else None,
        v_action=value_stream.value if expose_action_kv else None,
    )
    return StreamAttentionOutputs(out_value, out_obs, out_video), cached
