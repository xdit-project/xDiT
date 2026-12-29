# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: attention on xDiT's backends, the routed experts on a fused grouped-GEMM kernel with their weights
# in its layout, the exchanges on xDiT's Ulysses group, and the FP32 pointwise chains in functions that can be compiled.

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
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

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


class ForwardContext:
    """This rank's rows of one forward. Inside the layers the rows are sorted by modality (video, audio, text), so a
    per-modality weight applies to a contiguous slice; ``sizes`` are the slice lengths. The first ``valid`` rows of
    the whole sequence are tokens, the rest padding."""

    def __init__(self, modality: torch.Tensor, valid: int) -> None:
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = torch.bincount(modality, minlength=NUM_MODALITY).tolist()
        self.valid = valid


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


@_pointwise
def _rms_scale(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    return (t if weight is None else t * weight).to(out_dtype)


def _row_weight(weight: torch.Tensor, sizes: list[int], x: torch.Tensor) -> torch.Tensor:
    """A norm weight [E * dim] as fp32 that broadcasts over ``x`` [rows, ..., dim]: one row, or with several
    modalities each modality-sorted row's own."""
    w = weight.float().view(-1, x.shape[-1])
    if w.shape[0] > 1:
        w = w.repeat_interleave(torch.tensor(sizes, device=x.device), dim=0, output_size=x.shape[0])
    return w.view(w.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])


def rms_norm(
    x: torch.Tensor, weight: Optional[torch.Tensor], sizes: list[int], eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """RMSNorm over the last dim, unscaled if ``weight`` is None; a weight of several modalities [E * dim] applies to
    the modality-sorted rows of ``x`` by ``sizes``."""
    return _rms_scale(x, None if weight is None else _row_weight(weight, sizes, x), eps, out_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, num_modality: int = 1, out_dtype: Optional[torch.dtype] = None, eps: float = 1e-6):
        super().__init__()
        self.num_modality, self.out_dtype, self.eps = num_modality, out_dtype, eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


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


@_pointwise
def norm_rope(
    x: torch.Tensor, weight: torch.Tensor, eps: float, order: torch.Tensor, rope: torch.Tensor
) -> torch.Tensor:
    """RMSNorm of ``x`` [rows, heads, head_dim] with per-row weights, its rows in ``order``, and the first
    ``rope.shape[-1]`` features rotated by each row's [sin | cos]; fp32 throughout, rounded once to bf16."""
    x = x.float()
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight)[order]
    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


@_pointwise
def _scale_by_sinks(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """out [H, S, D] of the softmax without sinks, lse [H, S] -> [S, H, D] with them."""
    weight = torch.sigmoid(lse - sinks.float()[:, None])
    return (out.float() * weight[..., None]).to(out.dtype).transpose(0, 1).contiguous()


@_pointwise
def _gate(out: torch.Tensor, order: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """The attention output [rows, H, D] in ``order``, each head scaled by the sigmoid of its gate logit g [rows, H]."""
    return (out[order].float() * torch.sigmoid(g)[..., None]).flatten(1).bfloat16()


def attention_with_sinks(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int
) -> torch.Tensor:
    """Softmax attention of every one of the first ``valid`` rows over the same rows; q [S, H, D], k / v [S, G, D]
    bf16 (G divides H: grouped-query attention), sinks [H] fp32 logits that join every row's softmax but carry no
    value. Padding rows output zeros.

    A sink only rescales a row's output: by softmax mass ``exp(lse) / (exp(lse) + exp(sink))``, i.e.
    ``sigmoid(lse - sink)``, from the log-sum-exp the attention backend returns."""
    S, H, D = q.shape
    attend = _get_attention_function(needs_lse=True)
    out, lse = attend(
        *(t[None, :valid].transpose(1, 2) for t in (q, k, v)), dropout_p=0.0, is_causal=False, attention_kwargs={}
    )
    if lse is None:
        raise NotImplementedError("MAGI-2 needs an attention backend that returns the log-sum-exp of the logits")
    out = _scale_by_sinks(out[0], lse[0], sinks)
    if valid == S:
        return out
    return torch.cat([out, out.new_zeros(S - valid, H, D)])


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
        self.q_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        x = self.pre_norm(x, ctx.sizes)
        q, k, v = self.linear_qkv(x, ctx.sizes).split([self.q_size, self.kv_size, self.kv_size], dim=1)
        # Norms run in the modality order, RoPE and attention in the sequence order.
        q, k = q.reshape(rows, H, D), k.reshape(rows, G, D)
        q = norm_rope(q, _row_weight(self.q_norm.weight, ctx.sizes, q), self.q_norm.eps, ctx.inv_perm, rope)
        k = norm_rope(k, _row_weight(self.k_norm.weight, ctx.sizes, k), self.k_norm.eps, ctx.inv_perm, rope)
        v = v.reshape(rows, G, D)[ctx.inv_perm]

        sinks = self.sinks.chunk(parallel.world_size(), dim=-1)[parallel.rank()]
        out, _, g = parallel.round_trip(
            [q, k, v],
            lambda q, k, v: attention_with_sinks(q, k, v, sinks, ctx.valid),
            during_return=lambda: self.linear_g(x.float(), ctx.sizes),
        )
        return self.linear_proj(_gate(out, ctx.perm, g), ctx.sizes)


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
        x = self.pre_norm(x, ctx.sizes)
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
        lH, E = self.local_heads, self.num_experts
        rows = slice(self.head_start * E, (self.head_start + lH) * E)
        gate = self.router.weight[rows].view(lH, E, self.d_head).float()
        scores = torch.sigmoid(torch.einsum("shd,hed->hse", x.float(), gate))
        biased = scores + self.router.expert_bias[rows].view(lH, 1, E)
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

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
        s = x.shape[0]
        heads = x.view(s, self.num_heads, self.d_head)
        if self.padded_heads > self.num_heads:
            heads = torch.cat([heads, heads.new_zeros(s, self.padded_heads - self.num_heads, self.d_head)], dim=1)
        out, sent, returned = parallel.round_trip(
            [heads], lambda h: self._experts(h, *self._route(h)), during_send, during_return
        )
        return out[:, : self.num_heads].reshape(s, -1), sent, returned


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
        x = self.pre_norm(x, ctx.sizes)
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
def _mhc_mix_in(s: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Streams s [T, n, c] and logits h [T, 2n + n * n] -> (h_post [T, n], h_res [T, n, n], branch input [T, c])."""
    T, n = s.shape[0], s.shape[1]
    pre, post, res = h.split([n, n, n * n], dim=-1)
    m = torch.softmax(res.view(T, n, n), dim=-1) + _SINKHORN_EPS
    for _ in range(_SINKHORN_ITERS):
        m = m / (m.sum(dim=-2, keepdim=True) + _SINKHORN_EPS)
        m = m / (m.sum(dim=-1, keepdim=True) + _SINKHORN_EPS)
    mixed = (torch.sigmoid(pre).to(s.dtype).float()[..., None] * s.float()).sum(1)
    return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)


@_pointwise
def _mhc_mix_out(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
    """sum_j h_res[i, j] * s[j] + h_post[i] * out, [T, n, c]."""
    mixed = (h_res.float()[..., None] * s.float()[:, None]).sum(2)
    return (mixed + h_post.float()[..., None] * out.float()[:, None]).to(s.dtype)


class HyperConnection(nn.Module):
    """mHC around one branch: the ``n`` residual streams are mixed into the branch input (pre), and the branch output
    is spread back over them while the streams mix (post, res). One fp32 linear of the RMS-normalized streams gives
    the pre [n], post [n] and res [n * n] logits; res becomes a doubly stochastic mixing matrix by Sinkhorn."""

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.proj = GroupedLinear(n * c, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def pre(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streams s [T, n, c] -> (h_post [T, n], h_res [T, n, n], branch input [T, c]), all in s's dtype."""
        x = rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
        return _mhc_mix_in(s, self.proj(x, ctx.sizes) + self.bias)

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        return _mhc_mix_out(s, out, h_post, h_res)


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
        h_post, h_res, inp = self.mhc_attn.pre(s, ctx)
        s = HyperConnection.post(s, self.attention(inp, rope, ctx), h_post, h_res)
        h_post, h_res, inp = self.mhc_mlp.pre(s, ctx)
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

    def forward(self, x: torch.Tensor, text: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        """x [L, C] latent rows, text [n, text_in_channels] the features of the n TEXT rows in row order."""
        out = torch.zeros(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        out[modality == TEXT] = self.text_embedder(text.float()).to(out.dtype)
        for m, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            rows = (modality == m).nonzero().flatten()
            out[rows] = linear(x[rows, : linear.in_features].float()).to(out.dtype)
        return out


class PostAdapter(nn.Module):
    """RMS-normalized video and audio rows through their final linears; other rows output zeros."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        for m, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            rows = (modality == m).nonzero().flatten()
            # Not compiled: a rank can hold no row of a modality, and a compiled kernel would specialize on that.
            y = F.linear(_rms_scale.__wrapped__(x[rows], None, 1e-6, torch.float32), linear.weight.float())
            out[rows, : linear.out_features] = y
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
    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        """One denoising forward on the whole sequence (the same on every rank): x [L, 64] fp32 video / audio latent
        rows (zeros elsewhere), text [n, text_in_channels] the features of the n TEXT rows in row order (zeros for
        padding), coords [L, 10], modality [L], time_features [L, time_channel_dim] written over the first
        channels of the embedding; the first ``valid`` rows are tokens, the rest padding. Returns [L, 64] fp32 (video
        rows use the first ``video_in_channels``)."""
        if runtime_state_is_initialized():
            get_runtime_state().increment_step_counter()  # selects the attention backend of a hybrid schedule
        start, end = parallel.row_range(x.shape[0])
        is_text = modality == TEXT
        text = text[int(is_text[:start].sum()) : int(is_text[:end].sum())]
        x, coords, modality, time_features = (t[start:end] for t in (x, coords, modality, time_features))
        rope = self.pre_adapter.rope(coords)
        hidden = self.pre_adapter(x, text, modality)
        hidden[:, : time_features.shape[-1]] = time_features.to(hidden.dtype)

        ctx = ForwardContext(modality, valid)
        hidden = hidden[ctx.perm]
        for layer in self.block.layers:
            hidden = layer(hidden, rope, ctx)
        hidden = hidden[ctx.inv_perm]
        return parallel.gather_rows(self.post_adapter(hidden, modality))

    def reset_buffers(self) -> None:
        """Recompute the non-persistent buffers (after building on the meta device)."""
        self.pre_adapter.rope.reset_buffers()
