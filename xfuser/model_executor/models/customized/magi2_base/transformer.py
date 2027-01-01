# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: attention on xDiT's backends, the routed experts on a fused grouped-GEMM kernel with their weights
# in its layout, the exchanges on xDiT's Ulysses group, and the FP32 pointwise chains in fused kernels (kernels.py).

"""The MAGI-2 diffusion transformer.

One sequence of tokens (video, audio, text, references) runs through ``num_layers`` layers. Every layer keeps
``num_stream`` residual streams (manifold-constrained hyper-connections, mHC) and has

* attention: dense grouped-query attention over every valid token, with a sigmoid output gate and attention sinks;
* an MLP: a dense SwiGLU MLP in the first and last layers, a multi-head MoE in the others.

Layers listed in ``mm_layers`` keep one weight per modality (video, audio, text) for their norms and projections.

Parallelism (see :mod:`.parallel`): every rank holds an even share of the rows; attention gathers
every row of its share of the heads (Ulysses), the MoE gathers every row of its share of the MoE heads (expert
parallel). Parameter names follow the released checkpoints.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from xfuser.core.attention import registry
from xfuser.core.attention.spec import EXACT_KV_TOKENS_KEY, EXACT_Q_TOKENS_KEY
from xfuser.core.distributed.runtime_state import get_runtime_state, runtime_state_is_initialized
from xfuser.model_executor.layers.usp import _get_attention_function
from xfuser.model_executor.models.magi2.flash_mh_moe.route import flash_mh_moe_global_sort

from . import parallel
from .config import ModelConfig, MoEConfig

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


@dataclass
class ForwardContext:
    """What the denoising steps of a request share, for this rank's rows (see :meth:`Magi2Transformer.context`).

    The sequence is video, then audio, then text, so a per-modality weight applies to a contiguous slice of the rows;
    ``sizes`` are the slice lengths. The first ``valid`` rows of the whole sequence are tokens, the rest padding.
    ``text`` holds the features of the text rows, ``rope`` the RoPE features of every row.

    ``exact`` [L] marks the rows of the whole sequence that a sparse attention backend must not approximate: the audio and
    the text, a small part of the rows, whose blocks the video's would outvote. ``order`` [L], if given, is the order the
    layers run the whole sequence in; it only moves video rows."""

    sizes: list[int]
    valid: int
    text: torch.Tensor
    rope: torch.Tensor
    exact: torch.Tensor
    order: Optional[torch.Tensor] = None


_compile_pointwise = False


def compile_pointwise(enabled: bool) -> None:
    """Run the pointwise chains below as fused kernels (--use_torch_compile) or op by op."""
    global _compile_pointwise
    _compile_pointwise = enabled


def _pointwise(fn):
    """A chain of pointwise ops computed in FP32, which one compiled kernel can run. Row counts change with every
    prompt and size, so the shapes are dynamic."""
    compiled = torch.compile(fn, dynamic=True)

    @functools.wraps(fn)
    def call(*args):
        return (compiled if _compile_pointwise else fn)(*args)

    return call


class RMSNorm(nn.Module):
    """The scale of an RMSNorm over the last dim, one row per modality; the kernels that read its input apply it."""

    def __init__(self, dim: int, num_modality: int = 1, eps: float = 1e-6):
        super().__init__()
        self.num_modality, self.eps = num_modality, eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))


class GroupedLinear(nn.Module):
    """A bias-free linear with one weight per modality ([E * out, in]) over modality-sorted rows."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features, self.out_features, self.num_modality = in_features, out_features, num_modality
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty(x.shape[0], self.out_features)
        for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
            if rows.shape[0]:
                torch.mm(rows, weight[i].t(), out=out_rows)
        return out


@_pointwise
def swiglu7(x: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU of [gate | linear] features, in fp32, rounded to the dtype of ``x``."""
    gate, linear = x.chunk(2, dim=-1)
    gate, linear = gate.float().clamp(max=7.0), linear.float().clamp(-7.0, 7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (linear + 1)).to(x.dtype)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def attention_with_sinks(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int, exact: torch.Tensor
) -> torch.Tensor:
    """Softmax attention of every one of the first ``valid`` rows over the same rows; q [S, H, D], k / v [S, G, D]
    bf16 (G divides H: grouped-query attention), sinks [H] fp32 logits that join every row's softmax but carry no
    value. Padding rows output zeros. ``exact``: see :class:`ForwardContext`.

    A sink only rescales a row's output: by softmax mass ``exp(lse) / (exp(lse) + exp(sink))``, i.e.
    ``sigmoid(lse - sink)``, from the log-sum-exp the attention backend returns."""
    S = q.shape[0]
    attend = _get_attention_function(needs_lse=True)
    kwargs = {EXACT_KV_TOKENS_KEY: exact, EXACT_Q_TOKENS_KEY: exact}
    out, lse = attend(
        *(t[None, :valid].transpose(1, 2) for t in (q, k, v)), dropout_p=0.0, is_causal=False, attention_kwargs=kwargs
    )
    if lse is None:
        raise NotImplementedError("MAGI-2 needs an attention backend that returns the log-sum-exp of the logits")
    from .kernels import scale_by_sinks

    return scale_by_sinks(out[0].transpose(0, 1), lse[0], sinks, S)


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, num_modality: int) -> None:
        super().__init__()
        hidden, D = config.hidden_size, config.head_dim
        self.num_heads_q, self.num_heads_kv, self.head_dim = config.num_heads_q, config.num_heads_kv, D
        self.q_size, self.kv_size = self.num_heads_q * D, self.num_heads_kv * D
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality)
        self.sinks = nn.Parameter(torch.empty(self.num_heads_q, dtype=torch.float32))
        self.q_norm = RMSNorm(D, num_modality)
        self.k_norm = RMSNorm(D, num_modality)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        from .kernels import merge_heads, place_heads

        rows, D = x.shape[0], self.head_dim
        heads = [self.num_heads_q, self.num_heads_kv, self.num_heads_kv]
        qkv = self.linear_qkv(x, ctx.sizes).view(rows, sum(heads), D).split(heads, dim=1)

        def fill(q, k, v):
            for x, out, norm in ((qkv[0], q, self.q_norm), (qkv[1], k, self.k_norm)):
                sizes = ctx.sizes if norm.num_modality > 1 else [rows]
                parts = zip(x.split(sizes), out.split(sizes, dim=1), norm.weight.view(-1, D), rope.split(sizes))
                for x_part, out_part, weight, rope_part in parts:
                    place_heads(x_part, out_part, weight, rope_part, norm.eps)
            place_heads(qkv[2], v)

        sinks = self.sinks.chunk(parallel.world_size(), dim=-1)[parallel.rank()]
        out, _, g = parallel.round_trip(
            heads,
            rows,
            D,
            fill,
            lambda q, k, v: attention_with_sinks(q, k, v, sinks, ctx.valid, ctx.exact),
            x.device,
            during_return=lambda: self.linear_g(x.float(), ctx.sizes),
        )
        return self.linear_proj(merge_heads(out, g), ctx.sizes)


# ---------------------------------------------------------------------------
# MLPs
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.gate_up_proj = GroupedLinear(hidden, 2 * intermediate, num_modality)
        self.down_proj = GroupedLinear(intermediate, hidden, num_modality)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        return self.down_proj(swiglu7(self.gate_up_proj(x, ctx.sizes)), ctx.sizes)


class MultiHeadMoE(nn.Module):
    """Routed experts: the input [rows, hidden] is split into ``num_heads`` heads of ``d_head`` features; each head
    picks ``top_k`` of its own ``num_experts`` experts by a sigmoid router (an expert bias steers the choice, not the
    weights) and sums their SwiGLU outputs.

    Expert parallel: the heads, padded with zero heads to a multiple of the world size, are split over the ranks; the
    router holds every head, the expert weights only this rank's heads."""

    def __init__(self, hidden: int, config: MoEConfig) -> None:
        super().__init__()
        ws, r = parallel.world_size(), parallel.rank()
        if hidden % config.num_heads:
            raise ValueError(f"MoE hidden {hidden} does not split into {config.num_heads} heads")
        self.num_heads, self.num_experts, self.top_k = config.num_heads, config.num_experts, config.top_k
        self.route_scale = config.route_scale
        self.d_head, self.d_expert = hidden // config.num_heads, config.expert_intermediate_size
        self.padded_heads = math.ceil(self.num_heads / ws) * ws
        self.local_heads = self.padded_heads // ws
        self.head_start = r * self.local_heads

        E, lE, d, f = self.num_experts, self.local_heads * self.num_experts, self.d_head, self.d_expert
        self.router = nn.Module()
        self.router.weight = nn.Parameter(torch.empty(self.padded_heads * E, d, dtype=torch.float32))
        self.router.register_buffer("expert_bias", torch.zeros(self.padded_heads * E, dtype=torch.float32))
        # Per expert, gate and up rows interleaved: the MoE kernel's order. The checkpoint holds the gate rows first
        # (see loading.py).
        self.W_gate_up = nn.Parameter(torch.empty(lE, 2 * f, d, dtype=torch.bfloat16))
        self.W_down = nn.Parameter(torch.empty(lE, d, f, dtype=torch.bfloat16))

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [S, lH, d] -> per local head the top-k (probs, expert ids), each [lH, S, top_k]."""
        from .kernels import route

        rows = slice(self.head_start * self.num_experts, (self.head_start + self.local_heads) * self.num_experts)
        return route(x, self.router.weight[rows], self.router.expert_bias[rows], self.top_k, self.route_scale)

    def _experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Weighted sum of every token's routed experts, x [S, lH, d]."""
        from xfuser.model_executor.models.magi2.flash_mh_moe.triton import mh_moe_fwd_func, mh_moe_two_pass

        x = x.contiguous()
        if torch.version.hip is not None:
            return mh_moe_two_pass(x, ids, probs, self.W_gate_up, self.W_down)
        tokens, weights, offsets = flash_mh_moe_global_sort(probs, ids, self.num_experts)
        gate, up = (self.W_gate_up[:, i::2].transpose(1, 2) for i in range(2))
        return mh_moe_fwd_func(x, tokens, weights, offsets, gate, up, self.W_down.transpose(1, 2))

    def forward(self, x: torch.Tensor, during_send=None, during_return=None) -> tuple:
        """The routed experts' output, and the results of the two callables (see :func:`parallel.round_trip`)."""
        from .kernels import merge_heads, place_heads

        s = x.shape[0]
        heads = x.view(s, self.num_heads, self.d_head)
        if self.padded_heads > self.num_heads:
            heads = torch.cat([heads, heads.new_zeros(s, self.padded_heads - self.num_heads, self.d_head)], dim=1)
        out, sent, returned = parallel.round_trip(
            [self.padded_heads],
            s,
            self.d_head,
            lambda send: place_heads(heads, send),
            lambda h: self._experts(h, *self._route(h)),
            x.device,
            during_send,
            during_return,
        )
        return merge_heads(out)[:, : self.num_heads * self.d_head].contiguous(), sent, returned


class MoELayer(nn.Module):
    """Routed experts (between ``split_linear`` and ``merge_linear``) plus a shared expert and a per-modality shared
    expert."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden, moe = config.hidden_size, config.moe
        mid = moe.split_merge_intermediate_size
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, mid)
        self.merge_linear = GroupedLinear(mid, hidden)
        self.moe_mlp = MultiHeadMoE(mid, moe)
        shared, specific = moe.shared_expert_intermediate_size, moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(specific, hidden, NUM_MODALITY)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        routed, shared, specific = self.moe_mlp(
            self.split_linear(x),
            during_send=lambda: self.shared_down_proj(swiglu7(self.shared_gate_up_proj(x))),
            during_return=lambda: self.modality_down_proj(swiglu7(self.modality_gate_up_proj(x, ctx.sizes)), ctx.sizes),
        )
        return self.merge_linear(routed) + (shared + specific)


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------


_SINKHORN_ITERS = 20
_SINKHORN_EPS = 1e-12


@_pointwise
def _mhc_weights(h: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Logits h [T, 2n + n * n] -> bf16 (h_pre [T, n], h_post [T, n], h_res [T, n, n])."""
    T = h.shape[0]
    pre, post, res = h.split([n, n, n * n], dim=-1)
    m = torch.softmax(res.view(T, n, n), dim=-1) + _SINKHORN_EPS
    for _ in range(_SINKHORN_ITERS):
        m = m / (m.sum(dim=-2, keepdim=True) + _SINKHORN_EPS)
        m = m / (m.sum(dim=-1, keepdim=True) + _SINKHORN_EPS)
    return torch.sigmoid(pre).bfloat16(), (2 * torch.sigmoid(post)).bfloat16(), m.bfloat16()


class HyperConnection(nn.Module):
    """mHC around one branch: the ``n`` residual streams are mixed into the branch input (pre), and the branch output
    is spread back over them while the streams mix (post, res). One fp32 linear of the RMS-normalized streams gives
    the pre [n], post [n] and res [n * n] logits; res becomes a doubly stochastic mixing matrix by Sinkhorn."""

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.proj = GroupedLinear(n * c, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def pre(
        self, s: torch.Tensor, norm: RMSNorm, ctx: ForwardContext
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streams s [T, n, c] and the branch's input norm -> (h_post [T, n], h_res [T, n, n], normalized branch input
        [T, c]), all in s's dtype."""
        from .kernels import mix_in, stream_logits

        flat = s.flatten(1)
        sizes = ctx.sizes if self.proj.num_modality > 1 else [len(s)]
        weights = self.proj.weight.view(-1, self.proj.out_features, self.proj.in_features)
        logits = [stream_logits(rows, w, 1e-6) for rows, w in zip(flat.split(sizes), weights) if len(rows)]
        h_pre, h_post, h_res = _mhc_weights(torch.cat(logits) + self.bias, self.n)
        sizes = ctx.sizes if norm.num_modality > 1 else [len(s)]
        parts = zip(s.split(sizes), h_pre.split(sizes), norm.weight.view(-1, s.shape[-1]))
        inputs = [mix_in(rows, pre, w, norm.eps) for rows, pre, w in parts if len(rows)]
        return h_post, h_res, inputs[0] if len(inputs) == 1 else torch.cat(inputs)

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        from .kernels import mix_out

        return mix_out(s, out, h_post, h_res)


class TransformerLayer(nn.Module):
    """Attention and MLP, each wrapped by a :class:`HyperConnection`."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        n, c = config.num_stream, config.hidden_size
        self.n = n
        self.attention = Attention(config, num_modality)
        if layer_idx in config.moe.moe_layers:
            self.mlp = MoELayer(config)
        else:
            self.mlp = MLP(c, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(n, c, num_modality)
        self.mhc_mlp = HyperConnection(n, c, num_modality)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        s = x.view(x.shape[0], self.n, -1)
        h_post, h_res, inp = self.mhc_attn.pre(s, self.attention.pre_norm, ctx)
        s = HyperConnection.post(s, self.attention(inp, rope, ctx), h_post, h_res)
        h_post, h_res, inp = self.mhc_mlp.pre(s, self.mlp.pre_norm, ctx)
        s = HyperConnection.post(s, self.mlp(inp, ctx), h_post, h_res)
        return s.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int) -> torch.Tensor:
    exponent = torch.arange(0, num_bands, dtype=torch.int64).to(torch.float32) / num_bands
    return 1.0 / (10000.0**exponent)


class FourierRope(nn.Module):
    """[sin | cos] RoPE features of every row's coordinates [L, 10]: (text position, t, h, w, T, H, W, ref_T, ref_H,
    ref_W). h and w are centred on the grid and t, h, w are rescaled from the grid size to the reference size; the
    text position is used raw."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.register_buffer("bands", _freq_bands(dim // 8), persistent=False)

    def reset_buffers(self) -> None:
        self.bands = _freq_bands(self.dim // 8).to(self.bands.device)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        thw, sizes, refs = coords[:, 1:4], coords[:, 4:7], coords[:, 7:10]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        pos = torch.cat([coords[:, :1], (thw - centers) * scales], dim=-1)
        proj = pos.unsqueeze(-1) * self.bands
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class PreAdapter(nn.Module):
    """Embeds every row by its modality into the ``num_stream * hidden`` wide residual (fp32 projections)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.width = config.hidden_size * config.num_stream
        self.text_in_channels = config.text_in_channels
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        # RoPE covers hidden_size / num_heads_q features of a head, fewer than head_dim: the rest stay unrotated.
        self.rope = FourierRope(config.hidden_size // config.num_heads_q)

    def forward(self, x: torch.Tensor, text: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        """x [L, C] latent rows, ``sizes`` of them video, audio and text; text [n, text_in_channels] the features of the
        text rows."""
        out = torch.empty(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        video, audio, _ = x.split(sizes)
        inputs = (video[:, : self.video_embedder.in_features], audio[:, : self.audio_embedder.in_features], text)
        embedders = (self.video_embedder, self.audio_embedder, self.text_embedder)
        for rows, linear, embedded in zip(inputs, embedders, out.split(sizes)):
            embedded.copy_(linear(rows.float()))
        return out


class PostAdapter(nn.Module):
    """RMS-normalized video and audio rows through their final linears; other rows output zeros."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        from .kernels import stream_logits

        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        for rows, y, linear in zip(
            x.split(sizes), out.split(sizes), (self.final_linear_video, self.final_linear_audio)
        ):
            if len(rows):
                y[:, : linear.out_features] = stream_logits(rows, linear.weight.float(), 1e-6)
        return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class _Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(config, i) for i in range(config.num_layers)])


class Magi2Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.num_heads_kv % parallel.world_size():
            raise ValueError(
                f"attention splits its {config.num_heads_kv} key / value heads over the ranks: run on a number of "
                f"GPUs that divides {config.num_heads_kv}, not {parallel.world_size()}"
            )
        self.config = config
        self.pre_adapter = PreAdapter(config)
        self.post_adapter = PostAdapter(config)
        self.block = _Block(config)

    @torch.no_grad()
    def context(
        self,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        valid: int,
        order: Optional[torch.Tensor] = None,
    ) -> ForwardContext:
        """The part of a request that every denoising step shares, for this rank's rows of the whole sequence: text
        [n, text_in_channels] the features of the n TEXT rows in row order (zeros for padding), coords [L, 10], modality
        [L]; the first ``valid`` rows are tokens, the rest padding. ``order``: see :class:`ForwardContext`."""
        start, end = parallel.row_range(len(modality))
        first_text = len(modality) - len(text)
        return ForwardContext(
            sizes=torch.bincount(modality[start:end], minlength=NUM_MODALITY).tolist(),
            valid=valid,
            text=text[max(0, start - first_text) : max(0, end - first_text)],
            rope=self.pre_adapter.rope((coords if order is None else coords[order])[start:end]),
            exact=modality != VIDEO,
            order=order,
        )

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, time_features: torch.Tensor, context: Callable[[bool], ForwardContext]
    ) -> torch.Tensor:
        """One denoising forward on the whole sequence (the same on every rank): x [L, 64] fp32 video / audio latent
        rows (zeros elsewhere), time_features [L, time_channel_dim] written over the first channels of the embedding.
        Returns [L, 64] fp32 (video rows use the first ``video_in_channels``).

        ``context(local)`` gives the request's context, with ``local`` in an order that keeps neighbours together: for
        steps whose attention backend approximates blocks of rows. Input and output are in the sequence's own order."""
        local = False
        if runtime_state_is_initialized():
            state = get_runtime_state()
            state.increment_step_counter()  # selects the attention backend of a hybrid schedule
            spec = registry.find(state.attention_backend)
            local = spec is not None and spec.prefers_local_token_order
        ctx = context(local)
        if ctx.order is not None:
            x, time_features = x[ctx.order], time_features[ctx.order]
        start, end = parallel.row_range(x.shape[0])
        hidden = self.pre_adapter(x[start:end], ctx.text, ctx.sizes)
        hidden[:, : time_features.shape[-1]] = time_features[start:end].to(hidden.dtype)

        for layer in self.block.layers:
            hidden = layer(hidden, ctx.rope, ctx)
        out = parallel.gather_rows(self.post_adapter(hidden, ctx.sizes))
        return out if ctx.order is None else torch.empty_like(out).index_copy_(0, ctx.order, out)

    def reset_buffers(self) -> None:
        """Recompute the non-persistent buffers (after building on the meta device)."""
        self.pre_adapter.rope.reset_buffers()
