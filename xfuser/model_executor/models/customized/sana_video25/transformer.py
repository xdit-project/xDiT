# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
#
# Modified for xDiT: the inference subset of NVlabs/Sana
# diffusion/model/nets/{sana_video25,sana_video2,sana_video2_blocks,sana_blocks}.py, with attention routed
# through xDiT and sequence parallelism over the video tokens.
"""SANA-Video 2.5: a 14B hybrid linear/softmax video tower and a 2.6B audio transformer, run layer by layer.

The module tree and parameter names match the released checkpoints, so ``load_state_dict(strict)`` applies.
The arithmetic follows upstream operation by operation (the pipeline runs it under bf16 autocast, as upstream
does); only the attention kernels are xDiT's.

Sequence parallelism shards the video tokens. Each rank pads the token sequence at its end to a multiple of the
degree and keeps one equal chunk:

* gated linear attention (30 of 40 layers) sums each rank's ``V (K * beta)^T`` state over the group in fp32,
  pad tokens excluded, and applies it to the local queries;
* softmax anchor attention (10 layers) runs Ulysses ``USP``, dropping the pad keys with ``valid_kv_len``. It is
  the only call on the main attention backend; every other call runs on the cross-attention backend;
* text cross-attention is local: the text is replicated;
* the audio stream (40 tokens per second) is replicated on every rank. AV cross-attention from video to audio is
  local; from audio to video, each rank gathers the video keys and values.
"""

import copy
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from xfuser.core.distributed import (
    get_runtime_state,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_sp_group,
)
from xfuser.model_executor.layers.usp import USP, attention

# ----------------------------------------------------------------------------- sequence parallelism


@dataclass(frozen=True)
class VideoShard:
    """The video token sequence of one forward call, as this rank holds it.

    ``length`` tokens are padded at the end by ``pad`` so every rank holds ``local`` tokens; the last
    ``local - valid_local`` of this rank's tokens are padding.
    """

    length: int
    pad: int
    world_size: int
    rank: int

    @classmethod
    def for_length(cls, length: int) -> "VideoShard":
        world_size = get_sequence_parallel_world_size()
        rank = get_sequence_parallel_rank() if world_size > 1 else 0
        return cls(length, (world_size - length % world_size) % world_size, world_size, rank)

    @property
    def local(self) -> int:
        return (self.length + self.pad) // self.world_size

    @property
    def valid_local(self) -> int:
        return max(0, min(self.local, self.length - self.rank * self.local))

    def split(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        if self.world_size == 1:
            return x
        if self.pad:
            shape = list(x.shape)
            shape[dim] = self.pad
            x = torch.cat([x, x.new_zeros(shape)], dim=dim)
        return x.narrow(dim, self.rank * self.local, self.local)

    def gather(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        if self.world_size == 1:
            return x
        return get_sp_group().all_gather(x.contiguous(), dim=dim).narrow(dim, 0, self.length)


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    """The dtype a matmul or SDPA of ``x`` runs in: the autocast dtype when autocast is on."""
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type)
    return x.dtype


def _attention_inputs(*tensors: torch.Tensor):
    """Cast q, k, v the way autocast casts SDPA inputs, so xDiT's kernels see the dtype upstream's SDPA saw."""
    dtype = _compute_dtype(tensors[0])
    return tuple(t.to(dtype) for t in tensors)


def _local_attention(q, k, v) -> torch.Tensor:
    """(B, H, S, D) attention on this rank, every key valid.

    Every call but the video tower's softmax anchors runs here, on the cross-attention backend (which defaults to
    the main one): text cross-attention, audio attention and both AV directions.
    """
    q, k, v = _attention_inputs(q, k, v)
    return attention(q, k, v, backend=get_runtime_state().get_cross_attention_backend())


@torch.compiler.disable
def trim_text(text: torch.Tensor, text_mask: torch.Tensor):
    """Drop the padded tail of the prompt features: text masks are prefix masks, and padded keys are never attended.

    Upstream masks them instead (an additive -1e4 or a boolean mask); the result is the same. Kept out of compiled
    graphs, so the prompt length reaches them as a tensor size rather than as a Python int they would guard on.
    """
    text_mask = text_mask.bool()
    length = int(text_mask.sum(dim=-1).max())
    text, text_mask = text[:, :length], text_mask[:, :length]
    if text.shape[0] > 1 and not bool(text_mask.all()):
        raise ValueError("Samples of one call must have the same prompt length; pass one prompt per call.")
    # Every prompt length runs one graph. Without the hint the first graph specializes on the first length it sees,
    # and under CFG parallel the unconditional rank group sees the prompt's length only at the first unguided step.
    torch._dynamo.maybe_mark_dynamic(text, 1)
    torch._dynamo.maybe_mark_dynamic(text_mask, 1)
    return text, text_mask


# ----------------------------------------------------------------------------- shared building blocks


class RMSNorm(nn.Module):
    """Sana's RMSNorm: computed in fp32 over ``norm_dim`` and cast back to the input dtype."""

    def __init__(self, dim: int, scale_factor: float = 1.0, eps: float = 1e-6, norm_dim: int = -1):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim) * scale_factor)
        self.norm_dim = norm_dim

    def forward(self, x):
        shape = [1] * x.dim()
        shape[self.norm_dim] = -1
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(self.norm_dim, keepdim=True) + self.eps)
        return (self.weight.view(*shape) * normed).type_as(x)


class Mlp(nn.Module):
    """timm's Mlp layout (fc1, act, fc2) without dropout."""

    def __init__(self, in_features, hidden_features, out_features=None, bias=True):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, out_features or in_features, bias=bias)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def t2i_modulate(x, shift, scale):
    return x * (1 + scale) + shift


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t):
        return self.mlp(timestep_embedding(t, self.frequency_embedding_size).to(self.mlp[0].weight.dtype))


def rotary_frequencies(dim: int, max_seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    """Complex128 RoPE frequencies (S, dim / 2), as upstream's get_1d_rotary_pos_embed(freqs_dtype=float64)."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64)[: dim // 2] / dim))
    freqs = torch.outer(torch.arange(max_seq_len), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


class WanRotaryPosEmbed(nn.Module):
    """3D RoPE over (frame, height, width); returns complex frequencies of shape (1, 1, F*H*W, head_dim / 2)."""

    def __init__(self, attention_head_dim: int, max_seq_len: int = 1024, theta: float = 10000.0):
        super().__init__()
        self.attention_head_dim = attention_head_dim
        h_dim = w_dim = 2 * (attention_head_dim // 6)
        t_dim = attention_head_dim - h_dim - w_dim
        self.split_sizes = [
            attention_head_dim // 2 - 2 * (attention_head_dim // 6),
            attention_head_dim // 6,
            attention_head_dim // 6,
        ]
        # A plain attribute, not a buffer: Module.to(dtype) would cast the complex table to a real dtype.
        self.freqs = torch.cat([rotary_frequencies(d, max_seq_len, theta) for d in (t_dim, h_dim, w_dim)], dim=1)

    def forward(self, fhw, device) -> torch.Tensor:
        ppf, pph, ppw = fhw
        freqs = self.freqs.to(device).split_with_sizes(self.split_sizes, dim=1)
        freqs_f = freqs[0][:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_h = freqs[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_w = freqs[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
        return torch.cat([freqs_f, freqs_h, freqs_w], dim=-1).reshape(1, 1, ppf * pph * ppw, -1)


def _apply_rope_channel_first(hidden_states: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Complex RoPE on a ``(B, heads, dim, tokens)`` tensor."""
    rotated = torch.view_as_complex(hidden_states.permute(0, 1, 3, 2).to(torch.float64).unflatten(3, (-1, 2)))
    return torch.view_as_real(rotated * freqs).flatten(3, 4).permute(0, 1, 3, 2).type_as(hidden_states)


def _apply_rope_token_first(hidden_states: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Complex RoPE on a ``(B, tokens, heads, dim)`` tensor."""
    rotated = torch.view_as_complex(hidden_states.transpose(1, 2).to(torch.float64).unflatten(3, (-1, 2)))
    return torch.view_as_real(rotated * freqs).flatten(3, 4).transpose(1, 2).type_as(hidden_states)


# ----------------------------------------------------------------------------- video tower


class SwiGLU(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.gate_proj = nn.Linear(in_features, hidden_features)
        self.up_proj = nn.Linear(in_features, hidden_features)
        self.down_proj = nn.Linear(hidden_features, in_features)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class GatedLinearAttention(nn.Module):
    """Bidirectional gated linear attention (upstream ``GatedLinearAttention``).

    Under sequence parallelism the ``(heads, head_dim, head_dim)`` state is a sum over tokens, so each rank sums
    its own tokens (pad tokens excluded) and the partial states are added over the group in fp32.
    """

    def __init__(self, dim: int, head_dim: int, norm_eps: float = 1e-5):
        super().__init__()
        self.heads, self.dim = dim // head_dim, head_dim
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(dim, eps=norm_eps)
        self.k_norm = RMSNorm(dim, eps=norm_eps)
        self.beta_proj = nn.Linear(dim, self.heads)
        self.output_gate = nn.Linear(dim, dim)
        self.o_norm = RMSNorm(head_dim, eps=norm_eps, norm_dim=-2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rotary_emb, shard: VideoShard):
        batch, tokens, channels = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, channels).unbind(2)
        output_dtype = q.dtype
        q = self.q_norm(q).transpose(-1, -2).reshape(batch, self.heads, self.dim, tokens)
        k = self.k_norm(k).transpose(-1, -2).reshape(batch, self.heads, self.dim, tokens)
        v = v.transpose(-1, -2).reshape(batch, self.heads, self.dim, tokens)
        q = _apply_rope_channel_first(q, rotary_emb)
        k = _apply_rope_channel_first(k, rotary_emb)
        beta = torch.sigmoid(self.beta_proj(x)).transpose(1, 2).unsqueeze(2)
        k = k * beta
        if shard.world_size == 1:
            key_value = torch.matmul(v, k.transpose(-1, -2))
        else:
            # Pad tokens stay out of the state. (Their RoPE rows are zero-padded, which also zeroes their keys; the
            # slice keeps them out regardless of that.)
            valid = shard.valid_local
            with torch.autocast(device_type=x.device.type, enabled=False):
                key_value = torch.matmul(v[..., :valid].float(), k[..., :valid].float().transpose(-1, -2))
            key_value = get_sp_group().all_reduce(key_value).to(_compute_dtype(v))
        out = torch.matmul(key_value, q).to(output_dtype)
        out = self.o_norm(out)
        out = out.reshape(batch, channels, tokens).permute(0, 2, 1)
        out = out * torch.sigmoid(self.output_gate(x))
        return self.proj(out)


class GatedSoftmaxAttention(nn.Module):
    """Dense anchor attention with RoPE and an output gate; Ulysses over the video tokens."""

    def __init__(self, dim: int, head_dim: int, norm_eps: float = 1e-5):
        super().__init__()
        self.heads, self.dim = dim // head_dim, head_dim
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(dim, eps=norm_eps)
        self.k_norm = RMSNorm(dim, eps=norm_eps)
        self.output_gate = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rotary_emb, shard: VideoShard):
        batch, tokens, channels = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, channels).unbind(2)
        output_dtype = q.dtype
        q = self.q_norm(q).reshape(batch, tokens, self.heads, self.dim)
        k = self.k_norm(k).reshape(batch, tokens, self.heads, self.dim)
        v = v.reshape(batch, tokens, self.heads, self.dim)
        q = _apply_rope_token_first(q, rotary_emb)
        k = _apply_rope_token_first(k, rotary_emb)
        q, k, v = _attention_inputs(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        if shard.world_size == 1:
            out = attention(q, k, v)
        else:
            kwargs = {"valid_kv_len": shard.length} if shard.pad else None
            out = USP(q, k, v, attention_kwargs=kwargs)
        out = out.transpose(1, 2).reshape(batch, tokens, channels).to(output_dtype)
        out = out * torch.sigmoid(self.output_gate(x))
        return self.proj(out)


class MultiHeadCrossAttention(nn.Module):
    """Video-to-text cross-attention. Upstream masks padded text keys with -1e4; here they are not attended."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, d_model // num_heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.kv_linear = nn.Linear(d_model, d_model * 2)
        self.proj = nn.Linear(d_model, d_model)
        self.q_norm = RMSNorm(d_model, eps=1e-6)
        self.k_norm = RMSNorm(d_model, eps=1e-6)

    def forward(self, x, cond):
        batch, _, channels = x.shape
        q = self.q_linear(x)
        k, v = self.kv_linear(cond).view(batch, -1, 2, channels).unbind(2)
        q = self.q_norm(q).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(k).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        out = _local_attention(q, k, v).transpose(1, 2)
        return self.proj(out.reshape(batch, -1, channels))


class SanaVideo2Block(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        attention_type: str,
        linear_head_dim: int,
        softmax_head_dim: int,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        if attention_type == "linear":
            self.attn = GatedLinearAttention(hidden_size, linear_head_dim)
        else:
            self.attn = GatedSoftmaxAttention(hidden_size, softmax_head_dim)
        self.cross_attn = MultiHeadCrossAttention(hidden_size, num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(hidden_size, int(hidden_size * mlp_ratio))
        self.scale_shift_table = nn.Parameter(torch.zeros(6, hidden_size))

    def _modulation(self, t, batch):
        return (self.scale_shift_table.unsqueeze(0) + t.reshape(batch, 6, -1)).chunk(6, dim=1)

    def forward_attn_sublayer(self, hidden, y, t, rotary_emb, shard):
        shift_msa, scale_msa, gate_msa, _, _, _ = self._modulation(t, hidden.shape[0])
        attn_input = t2i_modulate(self.norm1(hidden), shift_msa, scale_msa)
        attn_delta = gate_msa * self.attn(attn_input, rotary_emb, shard)
        return attn_delta + self.cross_attn(hidden + attn_delta, y)

    def forward_mlp_sublayer(self, hidden, t):
        _, _, _, shift_mlp, scale_mlp, gate_mlp = self._modulation(t, hidden.shape[0])
        return gate_mlp * self.mlp(t2i_modulate(self.norm2(hidden), shift_mlp, scale_mlp))


class DepthRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class BlockAttentionResidual(nn.Module):
    """Attention Residuals: each sublayer reads a learned softmax mixture of earlier block outputs, per token."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn_proj = nn.Linear(hidden_size, 1, bias=False)
        self.mlp_proj = nn.Linear(hidden_size, 1, bias=False)
        self.final_proj = nn.Linear(hidden_size, 1, bias=False)
        self.key_norm = DepthRMSNorm(eps=1e-6)

    def sources(self, first: torch.Tensor) -> "DepthSources":
        """The block outputs one forward mixes, starting with the embedded input."""
        return DepthSources(self, first)


class DepthSources:
    """The block outputs a forward has produced so far, with each one's normalized-key logits computed once.

    Upstream re-stacks and re-normalizes every source at every sublayer and mixes them with einsums that lower to a
    batched GEMM of (1 x n) @ (n x hidden) per token. Here a source's logit under each of the three projections is
    computed when the source is added, and the mixture is a weighted sum accumulated in fp32 and rounded once. The
    dtypes follow upstream's under autocast: logits in the compute dtype, softmax in fp32, weights and output in the
    compute dtype.
    """

    PROJECTIONS = ("attn_proj", "mlp_proj", "final_proj")

    def __init__(self, attn_res: BlockAttentionResidual, first: torch.Tensor):
        self.attn_res = attn_res
        self.values = []
        self.logits = {name: [] for name in self.PROJECTIONS}
        self.add(first)

    def _logit(self, name: str, key: torch.Tensor) -> torch.Tensor:
        return torch.einsum("d,btd->bt", getattr(self.attn_res, name).weight.squeeze(0), key)

    def add(self, value: torch.Tensor) -> None:
        key = self.attn_res.key_norm(value)
        self.values.append(value)
        for name in self.PROJECTIONS:
            self.logits[name].append(self._logit(name, key))

    def attend(self, name: str, partial_block: Optional[torch.Tensor] = None) -> torch.Tensor:
        values, logits = self.values, self.logits[name]
        if partial_block is not None:
            values = values + [partial_block]
            logits = logits + [self._logit(name, self.attn_res.key_norm(partial_block))]
        if len(values) == 1:
            return values[0]
        dtype = _compute_dtype(values[0])
        weights = F.softmax(torch.stack(logits, dim=0), dim=0).to(dtype)
        mixed = weights[0, ..., None].float() * values[0].float()
        for weight, value in zip(weights[1:], values[1:]):
            mixed = mixed + weight[..., None].float() * value.float()
        return mixed.to(dtype)


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.scale_shift_table = nn.Parameter(torch.zeros(2, hidden_size))

    def forward(self, x, t):
        shift, scale = (self.scale_shift_table[None] + t[:, None]).chunk(2, dim=1)
        return self.linear(t2i_modulate(self.norm_final(x), shift, scale))


class PatchEmbed(nn.Module):
    """1x1x1 patch embedding (a Conv3d, as in the checkpoint)."""

    def __init__(self, in_channels: int, hidden_size: int):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, hidden_size, kernel_size=1, stride=1)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class CaptionEmbedder(nn.Module):
    def __init__(self, in_channels: int, hidden_size: int):
        super().__init__()
        self.y_proj = Mlp(in_channels, hidden_size, hidden_size)


class TextProjection(nn.Module):
    """Per-layer RMS normalization of the multi-layer text features, then a linear projection."""

    def __init__(self, in_channels: int, out_channels: int, group_channels: int, eps: float = 1e-6):
        super().__init__()
        self.group_channels, self.eps = group_channels, eps
        self.scale = math.sqrt(out_channels / in_channels)
        self.projection = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x, mask):
        grouped = x.unflatten(-1, (-1, self.group_channels))
        grouped = grouped * torch.rsqrt(grouped.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        x = self.projection(grouped.flatten(-2) * self.scale)
        return x * mask[..., None].to(x.dtype)


def softmax_layer_indices(depth: int, softmax_ratio: float = 0.25) -> list:
    anchor_count = max(1, int(depth * softmax_ratio))
    step = depth / anchor_count
    return [int((index + 1) * step) - 1 for index in range(anchor_count)]


class SanaVideo25Vision(nn.Module):
    """SANA-Video 2.0 tower conditioned on multi-layer Qwen3-VL text features."""

    def __init__(
        self,
        depth=40,
        hidden_size=4096,
        num_heads=32,
        in_channels=128,
        linear_head_dim=128,
        softmax_head_dim=256,
        text_channels=15360,
        text_group_channels=2560,
        mlp_ratio=4.0,
        softmax_ratio=0.25,
        attn_res_block_size=8,
        max_rope_len=1024,
    ):
        super().__init__()
        self.depth, self.hidden_size, self.in_channels = depth, hidden_size, in_channels
        self.linear_head_dim, self.softmax_head_dim = linear_head_dim, softmax_head_dim
        self.attn_res_block_size = attn_res_block_size
        self.x_embedder = PatchEmbed(in_channels, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.t_block = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))
        self.y_embedder = CaptionEmbedder(hidden_size, hidden_size)
        self.attention_y_norm = RMSNorm(hidden_size, scale_factor=0.01, eps=1e-5)
        self.text_conditioning_projection = TextProjection(text_channels, hidden_size, text_group_channels)
        self.softmax_layer_indices = softmax_layer_indices(depth, softmax_ratio)
        self.block_attention_types = [
            "softmax" if index in set(self.softmax_layer_indices) else "linear" for index in range(depth)
        ]
        self.rope_linear = WanRotaryPosEmbed(linear_head_dim, max_rope_len)
        self.rope_softmax = WanRotaryPosEmbed(softmax_head_dim, max_rope_len)
        self.blocks = nn.ModuleList(
            [
                SanaVideo2Block(hidden_size, num_heads, kind, linear_head_dim, softmax_head_dim, mlp_ratio)
                for kind in self.block_attention_types
            ]
        )
        self.final_layer = FinalLayer(hidden_size, in_channels)
        self.attn_res = BlockAttentionResidual(hidden_size)
        self.delta_embedder = None  # the few-step model's time-gap embedding, see enable_fewstep

    @property
    def dtype(self):
        return self.x_embedder.proj.weight.dtype

    def prepare_condition(self, y, mask):
        y = self.text_conditioning_projection(y.to(self.dtype), mask)
        y = self.y_embedder.y_proj(y[:, None])
        return self.attention_y_norm(y)


# ----------------------------------------------------------------------------- audio tower


@dataclass
class AudioTransformerConfig:
    latent_channels: int = 64  # stereo: two 32-channel audio VAE latents per token
    hidden_size: int = 1408
    depth: int = 40
    num_heads: int = 22
    video_hidden_size: int = 4096
    text_channels: int = 15360
    mlp_ratio: float = 4.0
    rope_theta: float = 10000.0
    rope_time_scale: float = 40.0
    tokens_per_second: float = 40.0


def time_rope(x, seconds, theta: float, time_scale: float):
    """Rotate ``x`` of shape (B, heads, N, D) by timestamps ``seconds`` of shape (B, N)."""
    inv = theta ** (-torch.arange(0, x.shape[-1], 2, device=x.device, dtype=torch.float32) / x.shape[-1])
    phase = seconds.float()[:, None, :, None] * time_scale * inv
    cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def time_features(sigma):
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(64, device=sigma.device) / 64)
    angles = sigma.float()[:, None] * 1000.0 * frequencies[None]
    return torch.cat((angles.cos(), angles.sin()), -1)


def video_token_seconds(thw, fps, temporal_stride: int):
    """Centers of causal-VAE latent frames: frame zero, then ``stride * k - (stride - 1) / 2``."""
    frames = torch.arange(thw[0], device=fps.device, dtype=torch.float32)
    centers = torch.where(frames == 0, frames, frames * temporal_stride - (temporal_stride - 1) / 2)
    return (centers[None] / fps[:, None]).repeat_interleave(thw[1] * thw[2], dim=1)


class GatedAttention(nn.Module):
    """Attention with RMS-normalized heads, a per-head output gate and optional time RoPE."""

    def __init__(self, query_width, context_width, inner, heads, theta=10000.0, time_scale=40.0):
        super().__init__()
        self.heads, self.head_dim = heads, inner // heads
        self.theta, self.time_scale = theta, time_scale
        self.q = nn.Linear(query_width, inner, bias=False)
        self.k = nn.Linear(context_width, inner, bias=False)
        self.v = nn.Linear(context_width, inner, bias=False)
        self.out = nn.Linear(inner, query_width, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim), nn.RMSNorm(self.head_dim)
        self.head_gate = nn.Linear(query_width, heads)

    def _split(self, value):
        return value.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

    def query(self, x, seconds=None):
        q = self.q_norm(self._split(self.q(x)))
        return q if seconds is None else time_rope(q, seconds, self.theta, self.time_scale)

    def key_value(self, context, seconds=None):
        k = self.k_norm(self._split(self.k(context)))
        if seconds is not None:
            k = time_rope(k, seconds, self.theta, self.time_scale)
        return k, self._split(self.v(context))

    def output(self, x, z):
        gate = 2 * self.head_gate(x).sigmoid().transpose(1, 2)[..., None]
        return self.out((z * gate).transpose(1, 2).flatten(-2))

    def forward(self, x, context, query_seconds=None, key_seconds=None):
        q = self.query(x, query_seconds)
        k, v = self.key_value(context, key_seconds)
        return self.output(x, _local_attention(q, k, v))


class AVCrossAttention(nn.Module):
    """Bidirectional cross-attention between the audio and video streams, aligned by time in seconds."""

    def __init__(self, audio_width, video_width, heads, theta=10000.0, time_scale=40.0):
        super().__init__()
        self.audio_table = nn.Parameter(torch.zeros(5, audio_width))
        self.video_table = nn.Parameter(torch.zeros(5, video_width))
        self.audio_norm = nn.LayerNorm(audio_width, elementwise_affine=False)
        self.video_norm = nn.LayerNorm(video_width, elementwise_affine=False)
        self.to_audio = GatedAttention(audio_width, video_width, audio_width, heads, theta, time_scale)
        self.to_video = GatedAttention(video_width, audio_width, audio_width, heads, theta, time_scale)

    def forward(self, audio, video, audio_mod, video_mod, audio_seconds, video_seconds, shard: VideoShard):
        am, vm = audio_mod + self.audio_table[None], video_mod + self.video_table[None]
        an, vn = self.audio_norm(audio), self.video_norm(video)
        audio_query = an * (1 + am[:, 2, None]) + am[:, 3, None]
        video_key = vn * (1 + vm[:, 2, None]) + vm[:, 3, None]
        video_query = vn * (1 + vm[:, 0, None]) + vm[:, 1, None]
        audio_key = an * (1 + am[:, 0, None]) + am[:, 1, None]

        # Audio queries (replicated) over the video keys: gather this rank's keys and values from the group.
        q = self.to_audio.query(audio_query, audio_seconds)
        k, v = self.to_audio.key_value(video_key, video_seconds)
        # Cast before the gather, not after: the attention runs in the compute dtype either way, and the keys come out
        # of the fp32 RMS norm and time RoPE, so this halves what the group exchanges.
        k, v = _attention_inputs(k, v)
        k, v = shard.gather(k, dim=2), shard.gather(v, dim=2)
        audio_update = self.to_audio.output(audio_query, _local_attention(q, k, v))

        # Video queries (sharded) over the replicated audio keys.
        video_update = self.to_video(video_query, audio_key, video_seconds, audio_seconds)
        return am[:, 4, None] * audio_update, vm[:, 4, None] * video_update


class AudioBlock(nn.Module):
    """One audio layer. It runs together with the vision layer of the same depth."""

    def __init__(self, cfg: AudioTransformerConfig):
        super().__init__()
        d = cfg.hidden_size
        self.scale_shift_table = nn.Parameter(torch.zeros(9, d))
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = GatedAttention(d, d, d, cfg.num_heads, cfg.rope_theta, cfg.rope_time_scale)
        self.cross_attn = GatedAttention(d, d, d, cfg.num_heads)
        self.av_cross_attn = AVCrossAttention(
            d, cfg.video_hidden_size, cfg.num_heads, cfg.rope_theta, cfg.rope_time_scale
        )
        self.mlp = Mlp(d, int(d * cfg.mlp_ratio), bias=False)

    def forward(
        self,
        a,
        modulation,
        text,
        audio_seconds,
        video_seconds,
        video_block,
        h,
        y,
        t0,
        rope,
        shard,
    ):
        audio_mod, av_audio_mod, av_video_mod = modulation
        shift_scale_gate = (audio_mod + self.scale_shift_table[None]).unflatten(1, (3, 3))

        def modulate(norm, value, index):
            shift, scale, _ = shift_scale_gate[:, index].unbind(1)
            return norm(value) * (1 + scale[:, None]) + shift[:, None]

        def residual(value, delta, index):
            return value + shift_scale_gate[:, index, 2, None] * delta

        x = modulate(self.norm1, a, 0)
        a = residual(a, self.attn(x, x, audio_seconds, audio_seconds), 0)
        a = residual(a, self.cross_attn(modulate(self.norm2, a, 1), text), 1)

        delta = video_block.forward_attn_sublayer(h, y, t0, rope, shard)

        audio_update, video_update = self.av_cross_attn(
            a, h + delta, av_audio_mod, av_video_mod, audio_seconds, video_seconds, shard
        )
        delta = delta + video_update
        a = a + audio_update
        a = residual(a, self.mlp(modulate(self.norm3, a, 2)), 2)
        return delta, a


class AudioTransformer(nn.Module):
    def __init__(self, cfg: AudioTransformerConfig):
        super().__init__()
        self.config = cfg
        d, v = cfg.hidden_size, cfg.video_hidden_size
        self.x_embedder = nn.Linear(cfg.latent_channels, d)
        self.y_norm = nn.RMSNorm(cfg.text_channels)
        self.y_proj = nn.Linear(cfg.text_channels, d, bias=False)
        self.t_embedder = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.video_t_embedder = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.t_block = nn.Linear(d, 9 * d)
        self.av_audio_affine, self.av_video_affine = nn.Linear(d, 4 * d), nn.Linear(d, 4 * v)
        self.av_audio_gate, self.av_video_gate = nn.Linear(d, d), nn.Linear(d, v)
        self.blocks = nn.ModuleList([AudioBlock(cfg) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.proj_out = nn.Linear(d, cfg.latent_channels)
        self.t_delta_embedder = None
        self.video_t_delta_embedder = None

    def modulation(self, audio_sigma, video_sigma, dtype, audio_gap=None, video_gap=None):
        d, v = self.config.hidden_size, self.config.video_hidden_size
        ta = self.t_embedder(time_features(audio_sigma).to(dtype))
        tv = self.video_t_embedder(time_features(video_sigma).to(dtype))
        if self.t_delta_embedder is not None:
            ta = ta + self.t_delta_embedder(time_features(audio_gap).to(dtype))
            tv = tv + self.video_t_delta_embedder(time_features(video_gap).to(dtype))
        ta, tv = F.silu(ta), F.silu(tv)
        audio_mod = self.t_block(ta).unflatten(-1, (9, d))
        av_audio = torch.cat((self.av_audio_affine(ta).unflatten(-1, (4, d)), self.av_audio_gate(tv)[:, None]), 1)
        av_video = torch.cat((self.av_video_affine(tv).unflatten(-1, (4, v)), self.av_video_gate(ta)[:, None]), 1)
        return audio_mod, av_audio, av_video


# ----------------------------------------------------------------------------- joint model


class SanaVideo25Transformer(nn.Module):
    """Joint video-audio flow model. Both streams predict ``noise - clean``."""

    def __init__(
        self,
        video: Optional[SanaVideo25Vision] = None,
        audio_config: Optional[AudioTransformerConfig] = None,
        temporal_stride: int = 8,
    ):
        super().__init__()
        video = video if video is not None else SanaVideo25Vision()
        audio_config = audio_config if audio_config is not None else AudioTransformerConfig()
        if audio_config.depth != video.depth or audio_config.video_hidden_size != video.hidden_size:
            raise ValueError("Every audio layer pairs with one vision layer of the same width.")
        self.video = video
        self.audio = AudioTransformer(audio_config)
        self.temporal_stride = temporal_stride

    @property
    def is_fewstep(self) -> bool:
        return self.video.delta_embedder is not None

    def enable_fewstep(self) -> None:
        """Add the few-step model's time-gap embeddings (zero output layer until its weights are loaded)."""
        if self.is_fewstep:
            return
        pairs = (
            (self.video, "t_embedder", "delta_embedder"),
            (self.audio, "t_embedder", "t_delta_embedder"),
            (self.audio, "video_t_embedder", "video_t_delta_embedder"),
        )
        for owner, source, name in pairs:
            embedder = copy.deepcopy(getattr(owner, source))
            last = embedder.mlp[2] if hasattr(embedder, "mlp") else embedder[2]
            if not last.weight.is_meta:
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)
            setattr(owner, name, embedder)

    def audio_seconds(self, batch: int, tokens: int, device):
        rate = self.audio.config.tokens_per_second
        return ((torch.arange(tokens, device=device, dtype=torch.float32) + 0.5) / rate)[None].expand(batch, -1)

    def forward(
        self,
        video,
        audio,
        video_sigma,
        audio_sigma,
        text,
        text_mask,
        fps,
        target_video_sigma=None,
        target_audio_sigma=None,
    ):
        """
        video: (B, 128, T, H, W) latents; audio: (B, N, 64) latents; sigmas: (B,) in [0, 1];
        text: (B, L, 15360) Qwen3-VL features with prefix mask (B, L); fps: (B,) video frame rate.
        target_video_sigma / target_audio_sigma: (B,) few-step target noise levels (few-step model only).
        Returns fp32 velocities for both streams, full length on every rank.
        """
        if self.is_fewstep != (target_video_sigma is not None and target_audio_sigma is not None):
            raise ValueError("Target sigmas are required by the few-step model and only accepted by it.")
        v, s = self.video, self.audio
        batch = video.shape[0]
        # Padded text tokens are never attended, so they are dropped before any projection.
        text, text_mask = trim_text(text, text_mask)

        x = video.to(v.dtype)
        thw = tuple(x.shape[-3:])
        timestep = (video_sigma.float() * 1000).long().float()
        x = v.x_embedder(x)
        shard = VideoShard.for_length(x.shape[1])
        rope_linear = shard.split(v.rope_linear(thw, x.device), dim=2)
        rope_softmax = shard.split(v.rope_softmax(thw, x.device), dim=2)
        t = v.t_embedder(timestep)
        if self.is_fewstep:
            t = t + v.delta_embedder((video_sigma.float() - target_video_sigma.float()) * 1000).to(t.dtype)
        t0 = v.t_block(t)
        y = v.prepare_condition(text, text_mask)

        a = s.x_embedder(audio.to(s.x_embedder.weight.dtype))
        audio_text = s.y_proj(s.y_norm(text.masked_fill(~text_mask[..., None], 0).to(a.dtype)))
        gaps = (audio_sigma - target_audio_sigma, video_sigma - target_video_sigma) if self.is_fewstep else ()
        modulation = s.modulation(audio_sigma, video_sigma, a.dtype, *gaps)
        audio_seconds = self.audio_seconds(batch, audio.shape[1], audio.device)
        video_seconds = shard.split(video_token_seconds(thw, fps.float().to(x.device), self.temporal_stride), dim=1)

        x = shard.split(x, dim=1)
        sources, partial_sum = v.attn_res.sources(x), None
        for index, (block, audio_block) in enumerate(zip(v.blocks, s.blocks)):
            rope = rope_softmax if v.block_attention_types[index] == "softmax" else rope_linear
            h = sources.attend("attn_proj", partial_sum)
            delta, a = audio_block(
                a,
                modulation,
                audio_text,
                audio_seconds,
                video_seconds,
                block,
                h,
                y,
                t0,
                rope,
                shard,
            )
            h = sources.attend("mlp_proj", delta if partial_sum is None else partial_sum + delta)
            mlp = block.forward_mlp_sublayer(h, t0)
            partial_sum = delta + mlp if partial_sum is None else partial_sum + delta + mlp
            if (index + 1) % v.attn_res_block_size == 0 or index == len(v.blocks) - 1:
                sources.add(partial_sum)
                partial_sum = None

        x = sources.attend("final_proj")
        x = shard.gather(v.final_layer(x, t), dim=1)
        video_out = x.reshape(batch, *thw, v.in_channels).permute(0, 4, 1, 2, 3)
        audio_out = s.proj_out(s.norm_out(a))
        return video_out.float(), audio_out.float()


__all__ = [
    "AudioTransformerConfig",
    "SanaVideo25Transformer",
    "SanaVideo25Vision",
    "VideoShard",
]
