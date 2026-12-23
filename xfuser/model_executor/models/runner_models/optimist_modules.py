"""Torch modules for the Optimist joint trunk, matching the Orbax policy tree.

Parameter names are the Orbax path under ``critic/params/`` with ``/`` turned into
``.`` and these leaf renames:

- Flax ``Linear`` ``kernel`` ``[in, out]`` becomes ``weight`` ``[out, in]`` (transposed on load).
  ``bias`` stays ``bias``.
- ``RMSNorm`` / ``LayerNorm`` ``scale`` becomes ``weight``. Affine-free norms have no parameter,
  so they are absent from the checkpoint (block ``norm1`` / ``norm2`` / ``norm3``, expert
  ``norm1`` / ``norm3``, connector ``final_norm``).
- A raw ``nn.Parameter`` keeps its Orbax name: ``scale_shift_table``, ``prompt_scale_shift_table``,
  ``keyframes_abs_pos_embedding``, ``learnable_registers``, ``modulation_table``.
- ``pdd_heads/kernel`` is a 3-D parameter, not a linear. It stays ``kernel`` and is not transposed.
- Feed-forward linears are attributes ``net_0`` and ``net_2`` (the GELU between them has no weights).
  Trunk blocks have no FF bias. The text connector FF does.
- Expert ``norm2`` and proprio prefix norms are Flax ``layer_norm`` modules:
  ``norm2.layer_norm.weight`` / ``.bias``.
- AdaLN timestep MLPs are ``emb.timestep_embedder.linear_1`` and ``linear_2``.
  The expert conditioner is ``condition_embedder.time_embedder``, ``time_proj``, and ``text_embedder``.

Audio streams are not constructed (``video_only``). The connector's 1-D RoPE uses the same
split-RoPE frequencies as the video rope on fractional token positions; the copied sources do
not include ``Embeddings1DConnector._compute_1d_rope``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from xfuser.model_executor.models.runner_models.optimist_blockwise import (
    AttentionKV,
    apply_attention,
    apply_candidate_action_attention,
)


def _parameter(*shape: int, init: str = "zeros") -> nn.Parameter:
    tensor = torch.empty(*shape)
    if tensor.device.type != "meta":
        if init == "zeros":
            nn.init.zeros_(tensor)
        elif init == "uniform":
            nn.init.uniform_(tensor, -1.0, 1.0)
        elif init == "normal":
            nn.init.normal_(tensor, std=shape[-1] ** -0.5)
        else:
            raise ValueError(f"unknown parameter init {init!r}")
    return nn.Parameter(tensor)


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding with ``flip_sin_to_cos``, matching Flax ``NNXFlaxTimesteps``."""
    half = dim // 2
    exponent = -math.log(max_period) * torch.arange(half, device=timesteps.device, dtype=torch.float32)
    exponent = exponent / half
    args = timesteps.float()[:, None] * torch.exp(exponent)[None, :]
    emb = torch.cat((torch.cos(args), torch.sin(args)), dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class RMSNorm(nn.Module):
    """RMSNorm in float32. ``weight`` is the Orbax ``scale`` when ``elementwise_affine`` is set.

    On ROCm a plain norm uses AITER. AdaLN stays in the Triton kernel, which also
    covers CUDA. The eager formula remains the reference when neither is available.
    """

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from xfuser.model_executor.models.runner_models.optimist_rms_norm import optimist_rms_norm

        return optimist_rms_norm(x, getattr(self, "weight", None), self.eps)


class OrbaxLayerNorm(nn.Module):
    """Flax ``FP32LayerNorm`` stored as ``layer_norm/scale`` and ``layer_norm/bias``."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.layer_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match JAX: normalize in float32 even when the module weights are bf16.
        weight = self.layer_norm.weight.float() if self.layer_norm.weight is not None else None
        bias = self.layer_norm.bias.float() if self.layer_norm.bias is not None else None
        return F.layer_norm(x.float(), self.layer_norm.normalized_shape, weight, bias, self.layer_norm.eps).to(
            dtype=x.dtype
        )


class TimestepEmbedder(nn.Module):
    """``linear_1`` then SiLU then ``linear_2``. The input is the sinusoidal vector."""

    def __init__(self, freq_dim: int, dim: int):
        super().__init__()
        self.freq_dim = freq_dim
        self.linear_1 = nn.Linear(freq_dim, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        sample = sample.to(dtype=self.linear_1.weight.dtype)
        return self.linear_2(F.silu(self.linear_1(sample)))


class CombinedTimestepEmbedding(nn.Module):
    """PixArt combined embedding with only the timestep branch (no resolution tokens)."""

    def __init__(self, freq_dim: int, dim: int):
        super().__init__()
        self.timestep_embedder = TimestepEmbedder(freq_dim, dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.timestep_embedder(timestep_embedding(timesteps, self.timestep_embedder.freq_dim))


class AdaLNSingle(nn.Module):
    """``LTX2AdaLayerNormSingle``: sinusoidal time embedding, SiLU, then one linear to the modulation rows.

    ``time_embed`` uses 9 rows (``9 * inner_dim``). ``prompt_adaln`` uses 2.
    """

    def __init__(self, embedding_dim: int, num_mod_params: int, freq_dim: int = 256):
        super().__init__()
        self.num_mod_params = num_mod_params
        self.emb = CombinedTimestepEmbedding(freq_dim, embedding_dim)
        self.linear = nn.Linear(embedding_dim, num_mod_params * embedding_dim)

    def forward(self, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.emb(timesteps)
        return self.linear(F.silu(embedded)), embedded


class PixArtTextProjection(nn.Module):
    """``linear_1``, tanh-GELU, ``linear_2``."""

    def __init__(self, in_features: int, hidden_size: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_features, hidden_size)
        self.linear_2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.gelu(self.linear_1(x), approximate="tanh"))


class GatedAttention(nn.Module):
    """LTX-2 attention with RMSNorm on Q and K and a per-head gate ``2 * sigmoid(to_gate_logits)``.

    Self-attention leaves ``context_dim`` unset. Cross-attention sets it to the text width.
    """

    def __init__(self, query_dim: int, heads: int, head_dim: int, context_dim: int | None = None, eps: float = 1e-6):
        super().__init__()
        inner = heads * head_dim
        kv_dim = query_dim if context_dim is None else context_dim
        self.heads = heads
        self.head_dim = head_dim
        self.to_q = nn.Linear(query_dim, inner, bias=True)
        self.to_k = nn.Linear(kv_dim, inner, bias=True)
        self.to_v = nn.Linear(kv_dim, inner, bias=True)
        self.norm_q = RMSNorm(inner, eps=eps, elementwise_affine=True)
        self.norm_k = RMSNorm(inner, eps=eps, elementwise_affine=True)
        self.to_out = nn.Linear(inner, query_dim, bias=True)
        self.to_gate_logits = nn.Linear(query_dim, heads, bias=True)

    def project_q(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.norm_q(self.to_q(hidden))

    def project_kv(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.norm_k(self.to_k(hidden)), self.to_v(hidden)

    def gated_out(self, attn_output: torch.Tensor, gate_input: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = attn_output.shape
        gates = 2.0 * torch.sigmoid(self.to_gate_logits(gate_input))
        gated = attn_output.view(batch, tokens, self.heads, self.head_dim) * gates.unsqueeze(-1)
        return self.to_out(gated.reshape(batch, tokens, self.heads * self.head_dim))


class FeedForward(nn.Module):
    """``net_0``, GELU, ``net_2``. Trunk blocks pass ``bias=False``; the text connector passes ``True``."""

    def __init__(self, dim: int, inner_dim: int, bias: bool = False):
        super().__init__()
        self.net_0 = nn.Linear(dim, inner_dim, bias=bias)
        self.net_2 = nn.Linear(inner_dim, dim, bias=bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net_2(F.gelu(self.net_0(hidden)))


class LTX2VideoTransformerBlock(nn.Module):
    """One video-only LTX-2.5 block: gated self-attn, gated text cross-attn, FF, 9-row and 2-row AdaLN tables.

    Block RMSNorms are affine-free. The learned tables are added to the timestep projection by the caller.
    """

    def __init__(self, dim: int, heads: int, head_dim: int, eps: float = 1e-6, ff_bias: bool = False):
        super().__init__()
        self.video_only = True
        self.norm1 = RMSNorm(dim, eps=eps, elementwise_affine=False)
        self.attn1 = GatedAttention(dim, heads, head_dim, eps=eps)
        self.norm2 = RMSNorm(dim, eps=eps, elementwise_affine=False)
        self.attn2 = GatedAttention(dim, heads, head_dim, eps=eps)
        self.norm3 = RMSNorm(dim, eps=eps, elementwise_affine=False)
        self.ff = FeedForward(dim, dim * 4, bias=ff_bias)
        self.scale_shift_table = _parameter(9, dim, init="normal")
        self.prompt_scale_shift_table = _parameter(2, dim, init="normal")


class BasicTransformerBlock1D(nn.Module):
    """One text-connector block: gated self-attention and a biased feed-forward. No AdaLN table."""

    def __init__(self, dim: int, heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm1 = RMSNorm(dim, eps=eps, elementwise_affine=False)
        self.attn1 = GatedAttention(dim, heads, head_dim, eps=eps)
        self.norm2 = RMSNorm(dim, eps=eps, elementwise_affine=False)
        self.ff = FeedForward(dim, dim * 4, bias=True)

    def forward(self, hidden: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        normed = self.norm1(hidden)
        query = split_heads(self.attn1.project_q(normed), self.attn1.heads)
        key, value = self.attn1.project_kv(normed)
        key = split_heads(key, self.attn1.heads)
        value = split_heads(value, self.attn1.heads)
        query = apply_split_rotary_emb(query, rope)
        key = apply_split_rotary_emb(key, rope)
        attn = apply_attention(query, key, value, None)
        hidden = hidden + self.attn1.gated_out(attn, normed)
        hidden = hidden + self.ff(self.norm2(hidden))
        return hidden


class TextConnector(nn.Module):
    """Eight (by default) 1-D blocks plus ``learnable_registers`` ``[registers, dim]``.

    Valid tokens are packed to the front. Padded positions then take the register at that
    absolute index, tiled to the sequence length. The blocks see a fully valid sequence.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        head_dim: int,
        layers: int,
        num_registers: int,
        theta: float = 10000.0,
        base_seq_len: int = 4096,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.theta = theta
        self.base_seq_len = base_seq_len
        self.blocks = nn.ModuleList(BasicTransformerBlock1D(dim, heads, head_dim, eps=eps) for _ in range(layers))
        self.learnable_registers = _parameter(num_registers, dim, init="uniform")
        self.final_norm = RMSNorm(dim, eps=eps, elementwise_affine=False)

    def _replace_padded(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pack valid tokens to the front and fill the tail with registers at that absolute index.

        Matches ``Embeddings1DConnector._replace_padded_with_learnable_registers``: the sequence
        length is a multiple of the register count, valid tokens move left, and a padded slot at
        index ``i`` reads ``registers[i]`` (tiled when the sequence is longer than the table).
        """
        batch, tokens, _ = hidden.shape
        nreg = self.learnable_registers.shape[0]
        if tokens % nreg != 0:
            raise ValueError(f"text connector length {tokens} must be divisible by {nreg} learnable registers")
        mask = attention_mask.reshape(batch, tokens)
        valid = mask > 0.5
        valid_i = valid.to(dtype=torch.long)
        num_valid = valid_i.sum(dim=1, keepdim=True)
        valid_pos = valid_i.cumsum(dim=1) - 1
        invalid_pos = (1 - valid_i).cumsum(dim=1) - 1 + num_valid
        target = torch.where(valid, valid_pos, invalid_pos)
        batch_index = torch.arange(batch, device=hidden.device)[:, None].expand(batch, tokens)
        shifted = hidden.new_zeros(hidden.shape)
        shifted_valid = torch.zeros(batch, tokens, dtype=torch.bool, device=hidden.device)
        shifted = shifted.index_put((batch_index, target), hidden)
        shifted_valid = shifted_valid.index_put((batch_index, target), valid)
        tiled = self.learnable_registers.repeat(tokens // nreg, 1).to(dtype=hidden.dtype)
        return torch.where(shifted_valid.unsqueeze(-1), shifted, tiled)

    def _rope(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``Embeddings1DConnector._compute_1d_rope``: position ``i / base_seq_len``, split RoPE."""
        batch, tokens, _ = hidden.shape
        position = torch.arange(tokens, device=hidden.device, dtype=torch.float32) / self.base_seq_len
        grid = position.view(1, tokens, 1).expand(batch, -1, -1)
        return split_rope_from_grid(grid, self.dim, self.heads, self.theta)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if attention_mask is not None:
            hidden = self._replace_padded(hidden, attention_mask)
        rope = self._rope(hidden)
        for block in self.blocks:
            hidden = block(hidden, rope)
        return self.final_norm(hidden)


class ActionTokenMlp(nn.Module):
    """``fc1`` (action → 4 × expert hidden), tanh-GELU, ``fc2`` (→ expert hidden)."""

    def __init__(self, action_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(actions), approximate="tanh"))


class ProprioMlpEncoder(nn.Module):
    """``fc1``, ``norm.layer_norm``, tanh-GELU, ``fc2``. One token per proprio vector."""

    def __init__(self, in_features: int, hidden_dim: int, out_features: int, eps: float = 1e-6):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.norm = OrbaxLayerNorm(hidden_dim, eps=eps)
        self.fc2 = nn.Linear(hidden_dim, out_features)

    def forward(self, proprio: torch.Tensor) -> torch.Tensor:
        proprio = proprio.to(dtype=self.fc1.weight.dtype)
        hidden = self.norm(self.fc1(proprio))
        return self.fc2(F.gelu(hidden, approximate="tanh"))


class FlowConditioning(nn.Module):
    """Expert timestep AdaLN (6 rows) and a private text projection at the expert width."""

    def __init__(self, dim: int, freq_dim: int, text_dim: int):
        super().__init__()
        self.freq_dim = freq_dim
        self.time_embedder = TimestepEmbedder(freq_dim, dim)
        self.time_proj = nn.Linear(dim, 6 * dim)
        self.text_embedder = PixArtTextProjection(text_dim, dim)

    def project_timestep(self, timestep: torch.Tensor) -> torch.Tensor:
        embedded = self.time_embedder(timestep_embedding(timestep, self.freq_dim))
        return self.time_proj(F.silu(embedded)).reshape(timestep.shape[0], 6, -1)

    def forward(self, timestep: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.project_timestep(timestep), self.text_embedder(context)


class _GeluProjection(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(hidden))


class ExpertFeedForward(nn.Module):
    """``ffn.act_fn.proj`` then GELU then ``ffn.proj_out``. Both linears have bias."""

    def __init__(self, dim: int, inner_dim: int):
        super().__init__()
        self.act_fn = _GeluProjection(dim, inner_dim)
        self.proj_out = nn.Linear(inner_dim, dim)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.act_fn(hidden))


class ExpertAttention(nn.Module):
    """Expert QKV into the backbone head space. ``query/kernel`` is ``[hidden, heads * head_dim]``."""

    def __init__(self, query_dim: int, context_dim: int, heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.query = nn.Linear(query_dim, inner)
        self.key = nn.Linear(context_dim, inner)
        self.value = nn.Linear(context_dim, inner)
        self.proj_attn = nn.Linear(inner, query_dim)
        self.norm_q = RMSNorm(inner, eps=eps, elementwise_affine=True)
        self.norm_k = RMSNorm(inner, eps=eps, elementwise_affine=True)

    def project(self, tokens: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.norm_q(self.query(tokens)), self.norm_k(self.key(context)), self.value(context)


def _per_token_row(
    modulation: torch.Tensor,
    clean: torch.Tensor | None,
    mask: torch.Tensor | None,
    row: int,
    num_tokens: int,
) -> torch.Tensor:
    """``[batch, dim]`` or ``[batch, tokens, dim]`` for one AdaLN row."""
    noised = modulation[:, row, :]
    if clean is None or mask is None:
        return noised
    clean_row = clean[:, row, :]
    if clean_row.shape[0] == 1 and noised.shape[0] != 1:
        clean_row = clean_row.expand(noised.shape[0], -1)
    if mask.shape[0] != num_tokens:
        if num_tokens % mask.shape[0]:
            raise ValueError(f"clean mask length {mask.shape[0]} does not divide {num_tokens} tokens")
        mask = mask.repeat(num_tokens // mask.shape[0])
    mixed = noised[:, None, :].expand(-1, num_tokens, -1).clone()
    mixed[:, mask] = clean_row.unsqueeze(1).to(dtype=mixed.dtype)
    return mixed


def _adaln(tokens: torch.Tensor, norm: nn.Module, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if scale.ndim == 2:
        scale = scale[:, None, :]
        shift = shift[:, None, :]
    return (norm(tokens.float()) * (1.0 + scale) + shift).to(dtype=tokens.dtype)


def _gated(tokens: torch.Tensor, delta: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor:
    if gate is None:
        return (tokens.float() + delta.float()).to(dtype=tokens.dtype)
    if gate.ndim == 2:
        gate = gate[:, None, :]
    return (tokens.float() + delta.float() * gate).to(dtype=tokens.dtype)


class MoTExpertLayer(nn.Module):
    """One expert block: AdaLN self-attention over backbone K/V, ungated text cross-attention, AdaLN FF.

    ``norm1`` and ``norm3`` are affine-free. ``norm2.layer_norm`` has scale and bias.
    """

    def __init__(self, hidden_dim: int, ffn_dim: int, heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.self_attn = ExpertAttention(hidden_dim, hidden_dim, heads, head_dim, eps=eps)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.cross_attn = ExpertAttention(hidden_dim, hidden_dim, heads, head_dim, eps=eps)
        self.norm2 = OrbaxLayerNorm(hidden_dim, eps=eps)
        self.norm3 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.ffn = ExpertFeedForward(hidden_dim, ffn_dim)
        self.heads = heads

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        shared_kv: AttentionKV,
        rope: tuple[torch.Tensor, torch.Tensor],
        modulation: torch.Tensor,
        clean_modulation: torch.Tensor | None = None,
        clean_token_mask: torch.Tensor | None = None,
        num_candidate_actions: int = 1,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        own_key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = tokens.shape[1]
        shift = _per_token_row(modulation, clean_modulation, clean_token_mask, 0, num_tokens)
        scale = _per_token_row(modulation, clean_modulation, clean_token_mask, 1, num_tokens)
        gate = _per_token_row(modulation, clean_modulation, clean_token_mask, 2, num_tokens)
        pre = _adaln(tokens, self.norm1, shift, scale)
        query, key, value = self.self_attn.project(pre, pre)
        query = apply_split_rotary_emb(split_heads(query, self.heads), rope)
        key = apply_split_rotary_emb(split_heads(key, self.heads), rope)
        value = split_heads(value, self.heads)
        attn = apply_candidate_action_attention(
            query,
            key,
            value,
            num_candidate_actions=num_candidate_actions,
            shared_source_kv=shared_kv,
            own_key_mask=own_key_mask,
        )
        tokens = _gated(tokens, self.self_attn.proj_attn(attn), gate)
        if context is not None:
            pre_cross = self.norm2(tokens.float()).to(dtype=tokens.dtype)
            query, key, value = self.cross_attn.project(pre_cross, context)
            cross = apply_attention(
                split_heads(query, self.heads),
                split_heads(key, self.heads),
                split_heads(value, self.heads),
                context_mask,
            )
            tokens = _gated(tokens, self.cross_attn.proj_attn(cross), None)
        shift = _per_token_row(modulation, clean_modulation, clean_token_mask, 3, num_tokens)
        scale = _per_token_row(modulation, clean_modulation, clean_token_mask, 4, num_tokens)
        gate = _per_token_row(modulation, clean_modulation, clean_token_mask, 5, num_tokens)
        pre_mlp = _adaln(tokens, self.norm3, shift, scale)
        return _gated(tokens, self.ffn(pre_mlp), gate)


class MoTFlowExpert(nn.Module):
    """The YAM flow expert: noised actions, a chronological proprio prefix, and one velocity head.

    Prefix order is oldest lag first, then the current proprioception, then the action chunk.
    Lag times are ``0.1, 0.2, ...`` seconds. Leading prefix tokens use the clean timestep.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        ffn_dim: int,
        heads: int,
        head_dim: int,
        num_layers: int,
        action_dim: int,
        action_horizon: int,
        text_dim: int,
        freq_dim: int,
        proprio_dim: int,
        num_lags: int,
        encoder_hidden: int,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.num_lags = num_lags
        self.num_proprio = num_lags + 1
        self.tokens_per_candidate = self.num_proprio + action_horizon
        self.lag_seconds = tuple(lag / 10.0 for lag in range(1, num_lags + 1))
        self.action_token_embed = ActionTokenMlp(action_dim, hidden_dim * 4, hidden_dim)
        self.condition_embedder = FlowConditioning(hidden_dim, freq_dim, text_dim)
        self.layers = nn.ModuleList(
            MoTExpertLayer(hidden_dim, ffn_dim, heads, head_dim, eps=eps) for _ in range(num_layers)
        )
        self.modulation_table = _parameter(num_layers, 1, 6, hidden_dim, init="normal")
        self.proprio_prefix_current_embed = ProprioMlpEncoder(proprio_dim, encoder_hidden, hidden_dim, eps=eps)
        self.proprio_prefix_lag_embed = ProprioMlpEncoder(proprio_dim, encoder_hidden, hidden_dim, eps=eps)
        self.velocity_heads = nn.ModuleList([nn.Linear(hidden_dim, action_dim)])

    def clean_token_mask(self, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(self.tokens_per_candidate, dtype=torch.bool, device=device)
        mask[: self.num_proprio] = True
        return mask

    def build_tokens(
        self,
        actions: torch.Tensor,
        proprio_current: torch.Tensor,
        proprio_lags: torch.Tensor,
        lags_is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``actions`` is ``[batch, candidates, horizon, dim]``. Returns ``[batch, candidates * tokens, hidden]``."""
        batch, candidates, horizon, _ = actions.shape
        if horizon != self.action_horizon:
            raise ValueError(f"expected action horizon {self.action_horizon}, got {horizon}")
        if proprio_lags.shape[1] != self.num_lags:
            raise ValueError(f"expected {self.num_lags} proprio lags, got {proprio_lags.shape[1]}")
        lags = proprio_lags
        if lags_is_pad is not None:
            lags = torch.where(lags_is_pad.unsqueeze(-1), torch.zeros_like(lags), lags)
        flat_lags = lags.reshape(batch * self.num_lags, -1)
        lag_tokens = self.proprio_prefix_lag_embed(flat_lags).reshape(batch, self.num_lags, self.hidden_dim)
        current = self.proprio_prefix_current_embed(proprio_current).unsqueeze(1)
        prefix = torch.cat((lag_tokens, current), dim=1).to(dtype=actions.dtype)
        action_tokens = self.action_token_embed(actions)
        prefix = prefix[:, None].expand(batch, candidates, self.num_proprio, self.hidden_dim)
        packed = torch.cat((prefix, action_tokens), dim=2)
        return packed.reshape(batch, candidates * self.tokens_per_candidate, self.hidden_dim)

    def layer_modulation(self, layer_idx: int, timestep_projection: torch.Tensor) -> torch.Tensor:
        table = self.modulation_table[layer_idx]
        return table + timestep_projection.to(dtype=table.dtype)

    def clean_modulation(self, layer_idx: int) -> torch.Tensor:
        table = self.modulation_table[layer_idx]
        clean = self.condition_embedder.project_timestep(
            torch.zeros(1, device=table.device, dtype=torch.float32)
        )
        return table + clean.to(dtype=table.dtype)

    def extract_velocity(self, tokens: torch.Tensor, num_candidate_actions: int) -> torch.Tensor:
        batch = tokens.shape[0]
        packed = tokens.reshape(batch, num_candidate_actions, self.tokens_per_candidate, self.hidden_dim)
        noised = packed[:, :, self.num_proprio :, :]
        return self.velocity_heads[0](noised)


class PddHeads(nn.Module):
    """One output projection per grid interval.

    ``kernel`` is ``[intervals, inner, channels]`` and ``bias`` is ``[intervals, channels]``.
    These are not linear weights: load them without a transpose.
    """

    def __init__(self, num_intervals: int, inner_dim: int, out_channels: int):
        super().__init__()
        self.kernel = _parameter(num_intervals, inner_dim, out_channels, init="zeros")
        self.bias = _parameter(num_intervals, out_channels, init="zeros")

    def weighted(self, hidden: torch.Tensor, interval_weights: torch.Tensor) -> torch.Tensor:
        """``sum_j weights[:, j] * (hidden @ kernel[j] + bias[j])``."""
        weights = interval_weights.float()
        kernel = torch.einsum("bn,nic->bic", weights, self.kernel.float())
        bias = torch.einsum("bn,nc->bc", weights, self.bias.float())
        projected = torch.einsum("bti,bic->btc", hidden.float(), kernel)
        return projected + bias[:, None, :]


def split_heads(hidden: torch.Tensor, heads: int) -> torch.Tensor:
    """``[batch, tokens, heads * dim]`` to ``[batch, heads, tokens, dim]``."""
    batch, tokens, inner = hidden.shape
    dim = inner // heads
    return hidden.view(batch, tokens, heads, dim).permute(0, 2, 1, 3)


def apply_split_rotary_emb(hidden: torch.Tensor, freqs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """LTX split RoPE. ``hidden`` is ``[batch, heads, tokens, head_dim]``; freqs are ``[..., head_dim // 2]``."""
    cos, sin = freqs
    dtype = hidden.dtype
    half = hidden.shape[-1] // 2
    paired = hidden.float().reshape(*hidden.shape[:-1], 2, half)
    first, second = paired[..., 0, :], paired[..., 1, :]
    out = torch.stack((first * cos - second * sin, second * cos + first * sin), dim=-2)
    return out.reshape(*hidden.shape).to(dtype=dtype)


def split_rope_from_grid(grid: torch.Tensor, dim: int, heads: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Split-RoPE tables for a ``[batch, tokens, pos_dims]`` grid already scaled into ``[0, 1]``.

    Padding of the frequency axis is prepended (ones for cos, zeros for sin), matching
    ``LTX2RotaryPosEmbed``.
    """
    num_pos = grid.shape[-1]
    rope_elems = num_pos * 2
    steps = dim // rope_elems
    positions = torch.linspace(0.0, 1.0, steps, device=grid.device, dtype=torch.float64)
    base = (theta**positions) * (math.pi / 2.0)
    scaled = grid.to(dtype=torch.float64) * 2.0 - 1.0
    freqs = scaled.unsqueeze(-1) * base
    freqs = freqs.transpose(-1, -2).reshape(*freqs.shape[:2], -1)
    cos = torch.cos(freqs).float()
    sin = torch.sin(freqs).float()
    pad = dim // 2 - cos.shape[-1]
    if pad > 0:
        ones = torch.ones(*cos.shape[:-1], pad, device=cos.device, dtype=cos.dtype)
        zeros = torch.zeros(*sin.shape[:-1], pad, device=sin.device, dtype=sin.dtype)
        cos = torch.cat((ones, cos), dim=-1)
        sin = torch.cat((zeros, sin), dim=-1)
    batch, tokens, _ = cos.shape
    cos = cos.view(batch, tokens, heads, -1).permute(0, 2, 1, 3)
    sin = sin.view(batch, tokens, heads, -1).permute(0, 2, 1, 3)
    return cos, sin


class LTX2RotaryPosEmbed(nn.Module):
    """Video split RoPE. No parameters; the checkpoint does not store frequencies."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        patch_size: int = 1,
        patch_size_t: int = 1,
        base_num_frames: int = 20,
        base_height: int = 2048,
        base_width: int = 2048,
        scale_factors: tuple[int, int, int] = (8, 32, 32),
        theta: float = 10000.0,
        causal_offset: int = 1,
    ):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.base_num_frames = base_num_frames
        self.base_height = base_height
        self.base_width = base_width
        self.scale_factors = scale_factors
        self.theta = theta
        self.causal_offset = causal_offset

    def prepare_video_coords(
        self,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
        fps: float,
        device: torch.device,
    ) -> torch.Tensor:
        """``[batch, 3, tokens, 2]`` start/end coordinates in ``(seconds, pixels, pixels)``."""
        dtype = torch.float32
        grid_f = torch.arange(0, num_frames, self.patch_size_t, device=device, dtype=dtype)
        grid_h = torch.arange(0, height, self.patch_size, device=device, dtype=dtype)
        grid_w = torch.arange(0, width, self.patch_size, device=device, dtype=dtype)
        frames, rows, cols = torch.meshgrid(grid_f, grid_h, grid_w, indexing="ij")
        grid = torch.stack((frames, rows, cols), dim=0)
        patch = torch.tensor(
            (self.patch_size_t, self.patch_size, self.patch_size), device=device, dtype=dtype
        ).view(3, 1, 1, 1)
        latent = torch.stack((grid, grid + patch), dim=-1).reshape(3, -1, 2)
        latent = latent.unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
        scale = torch.tensor(self.scale_factors, device=device, dtype=dtype).view(1, 3, 1, 1)
        pixel = latent * scale
        frame = (pixel[:, 0] + self.causal_offset - self.scale_factors[0]).clamp(min=0)
        pixel[:, 0] = frame / fps
        return pixel

    def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if coords.ndim == 4:
            num_pos = coords.shape[1]
            grid = ((coords[..., 0] + coords[..., 1]) * 0.5).transpose(1, 2)
        elif coords.ndim == 3:
            num_pos = coords.shape[-1]
            grid = coords
        else:
            raise ValueError(f"coords must be 3D or 4D, got {coords.ndim}D")
        if num_pos == 3:
            maximum = grid.new_tensor((float(self.base_num_frames), float(self.base_height), float(self.base_width)))
        else:
            maximum = grid.new_tensor((float(self.base_num_frames),))
        grid = grid / maximum[:num_pos].view(1, 1, num_pos)
        return split_rope_from_grid(grid, self.dim, self.num_attention_heads, self.theta)

    def __call__(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(coords)
