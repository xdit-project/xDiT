"""JointLtxDiT: the Optimist video trunk plus one MoT flow expert.

State-dict names continue the convention in ``optimist_modules`` under the ``backbone.``
prefix (``blocks.{i}.attn1.to_q.weight``, ``mot_experts.0.layers.{i}...``, ``text_connector...``).
``PddHeads`` sits beside the trunk on ``OptimistPolicy``, not inside ``backbone``.

``joint_block`` routes self-attention through ``route_blockwise_attention``. Observation
queries attend only to observation keys. On denoising steps after the first, the caller
passes the step-0 ``MainBackboneKV`` and the observation query is omitted
(``obs_stream_from_cache``). Video is re-embedded every step. ``predict_actions`` follows
the YAM serve path: four unguided PDD video passes, then one L1 action readout. The flow
expert attends to the observation cache extended with the denoised future at timestep 0.
There is no classifier-free guidance.

VAE encoding and Gemma text features stay outside this module. A batch of one returns
``[1, horizon, action_dim]``, the batched form of the JAX probe's ``(90, 20)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from xfuser.model_executor.models.runner_models.optimist_blockwise import (
    AttentionKV,
    MainBackboneKV,
    StreamQKV,
    apply_attention,
    obs_stream_from_cache,
    route_blockwise_attention,
)
from xfuser.model_executor.models.runner_models.optimist_modules import (
    AdaLNSingle,
    LTX2RotaryPosEmbed,
    LTX2VideoTransformerBlock,
    MoTFlowExpert,
    PddHeads,
    TextConnector,
    apply_split_rotary_emb,
    split_heads,
)

SHIFT_ATTN, SCALE_ATTN, GATE_ATTN, SHIFT_MLP, SCALE_MLP, GATE_MLP, SHIFT_Q, SCALE_Q, GATE_Q = range(9)
SHIFT_PROMPT, SCALE_PROMPT = 0, 1


@dataclass(frozen=True)
class OptimistArch:
    """YAM serve widths. Override fields to build a tiny CPU module in tests."""

    num_layers: int = 48
    num_attention_heads: int = 32
    attention_head_dim: int = 128
    in_channels: int = 128
    out_channels: int = 128
    text_dim: int = 4096
    # YAM serve pads every prompt to the connector's 128 positions (``text_seq_len`` /
    # ``text_context_length`` on ``LtxBackboneSpec``). The connector's 128 registers are a
    # different count: they fill padded positions, they are not the sequence length.
    text_context_length: int = 128
    connector_layers: int = 8
    connector_registers: int = 128
    connector_base_seq_len: int = 4096
    action_dim: int = 20
    action_horizon: int = 90
    action_steps_per_second: float = 30.0
    # Pixel grid of the YAM layout (frame k at k * 3/32 s). Action tokens use action_steps_per_second.
    frame_rate: float = 32.0 / 3.0
    expert_hidden: int = 1024
    expert_ffn: int = 4096
    expert_proprio_dim: int = 20
    expert_lags: int = 15
    expert_encoder_hidden: int = 1024
    proprio_dim: int = 2
    pdd_intervals: int = 256
    pdd_steps: int = 4
    freq_dim: int = 256
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    base_num_frames: int = 20
    base_height: int = 2048
    base_width: int = 2048
    vae_scale: tuple[int, int, int] = (8, 32, 32)
    causal_offset: int = 1
    flow_shift: float = 5.0
    num_train_timesteps: int = 1000

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim


def ltx_resolution_shift(num_video_tokens: int) -> float:
    """``exp(mu)`` from LTX-2's resolution shift at ``num_video_tokens`` latent tokens."""
    base_tokens, max_tokens = 1024, 4096
    base, maximum = 0.95, 2.05
    slope = (maximum - base) / (max_tokens - base_tokens)
    mu = base + slope * (num_video_tokens - base_tokens)
    return math.exp(mu)


def sigma_grid(num_intervals: int, shift: float, device: torch.device) -> torch.Tensor:
    """Descending PDD sigmas from 1 to 0, last entry exactly 0."""
    uniform = torch.linspace(1.0, 0.0, num_intervals + 1, device=device, dtype=torch.float64)
    sigmas = shift * uniform / (1.0 + (shift - 1.0) * uniform)
    sigmas[0] = 1.0
    sigmas[-1] = 0.0
    return sigmas


def shifted_sigmas(num_steps: int, shift: float, device: torch.device) -> torch.Tensor:
    """Flow-Euler nodes, length ``num_steps + 1``, from 1 down to 0."""
    return sigma_grid(num_steps, shift, device)


def block_weights(interval_step: torch.Tensor, start: int, end: int) -> torch.Tensor:
    index = torch.arange(interval_step.shape[0], device=interval_step.device)
    inside = (index >= start) & (index < end)
    return torch.where(inside, interval_step, torch.zeros_like(interval_step))


def latents_to_tokens(latents: torch.Tensor) -> torch.Tensor:
    """``[batch, channels, frames, height, width]`` to frame-major ``[batch, tokens, channels]``."""
    batch, channels, frames, height, width = latents.shape
    return latents.permute(0, 2, 3, 4, 1).reshape(batch, frames * height * width, channels)


def tokens_to_latents(tokens: torch.Tensor, latent_shape: tuple[int, int, int, int, int]) -> torch.Tensor:
    batch, channels, frames, height, width = latent_shape
    if tokens.shape != (batch, frames * height * width, channels):
        raise ValueError(f"tokens {tuple(tokens.shape)} do not unpatchify into {latent_shape}")
    return tokens.view(batch, frames, height, width, channels).permute(0, 4, 1, 2, 3).contiguous()


def _slice_rope(
    rope: tuple[torch.Tensor, torch.Tensor], start: int, stop: int
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = rope
    return cos[:, :, start:stop], sin[:, :, start:stop]


def _add_table(table: torch.Tensor, modulation: torch.Tensor) -> torch.Tensor:
    return table.unsqueeze(0) + modulation.to(dtype=table.dtype)


def _modulate(normed: torch.Tensor, ada: torch.Tensor, shift_row: int, scale_row: int) -> torch.Tensor:
    scale = ada[:, scale_row, :].unsqueeze(1)
    shift = ada[:, shift_row, :].unsqueeze(1)
    return normed * (1 + scale) + shift


def _rms_modulate(norm: nn.Module, hidden: torch.Tensor, ada: torch.Tensor, shift_row: int, scale_row: int) -> torch.Tensor:
    """RMSNorm and the AdaLN scale-shift. One Triton kernel, including on ROCm."""
    from xfuser.model_executor.models.runner_models.optimist_rms_norm import optimist_rms_norm

    return optimist_rms_norm(
        hidden,
        getattr(norm, "weight", None),
        norm.eps,
        ada[:, scale_row, :],
        ada[:, shift_row, :],
    )


def _residual(hidden: torch.Tensor, delta: torch.Tensor, ada: torch.Tensor, gate_row: int) -> torch.Tensor:
    gate = ada[:, gate_row, :].unsqueeze(1)
    return hidden + delta * gate


def _prompt_context(context: torch.Tensor, table: torch.Tensor, prompt_mod: torch.Tensor) -> torch.Tensor:
    ada = _add_table(table, prompt_mod)
    scale = ada[:, SCALE_PROMPT, :].unsqueeze(1)
    shift = ada[:, SHIFT_PROMPT, :].unsqueeze(1)
    return context * (1 + scale) + shift


class JointLtxDiT(nn.Module):
    """LTX-2.5 video trunk with gripper cross-attention and one ``MoTFlowExpert``."""

    def __init__(self, arch: OptimistArch | None = None):
        super().__init__()
        arch = arch or OptimistArch()
        if arch.text_dim != arch.inner_dim:
            raise ValueError(f"text_dim ({arch.text_dim}) must equal inner_dim ({arch.inner_dim})")
        if arch.pdd_intervals % arch.pdd_steps:
            raise ValueError(f"pdd_intervals {arch.pdd_intervals} must divide into {arch.pdd_steps} steps")
        self.arch = arch
        inner = arch.inner_dim
        self.proj_in = nn.Linear(arch.in_channels, inner)
        self.keyframes_abs_pos_embedding = _zeros(1, inner)
        self.prompt_adaln = AdaLNSingle(inner, 2, freq_dim=arch.freq_dim)
        self.time_embed = AdaLNSingle(inner, 9, freq_dim=arch.freq_dim)
        self.rope = LTX2RotaryPosEmbed(
            dim=inner,
            num_attention_heads=arch.num_attention_heads,
            base_num_frames=arch.base_num_frames,
            base_height=arch.base_height,
            base_width=arch.base_width,
            scale_factors=arch.vae_scale,
            theta=arch.rope_theta,
            causal_offset=arch.causal_offset,
        )
        self.blocks = nn.ModuleList(
            LTX2VideoTransformerBlock(
                inner, arch.num_attention_heads, arch.attention_head_dim, eps=arch.norm_eps, ff_bias=False
            )
            for _ in range(arch.num_layers)
        )
        self.text_connector = TextConnector(
            dim=arch.text_dim,
            heads=arch.num_attention_heads,
            head_dim=arch.attention_head_dim,
            layers=arch.connector_layers,
            num_registers=arch.connector_registers,
            theta=arch.rope_theta,
            base_seq_len=arch.connector_base_seq_len,
            eps=arch.norm_eps,
        )
        self.proprio_encoder = nn.Linear(arch.proprio_dim, inner)
        self.mot_experts = nn.ModuleList(
            [
                MoTFlowExpert(
                    hidden_dim=arch.expert_hidden,
                    ffn_dim=arch.expert_ffn,
                    heads=arch.num_attention_heads,
                    head_dim=arch.attention_head_dim,
                    num_layers=arch.num_layers,
                    action_dim=arch.action_dim,
                    action_horizon=arch.action_horizon,
                    text_dim=arch.text_dim,
                    freq_dim=arch.freq_dim,
                    proprio_dim=arch.expert_proprio_dim,
                    num_lags=arch.expert_lags,
                    encoder_hidden=arch.expert_encoder_hidden,
                    eps=arch.norm_eps,
                )
            ]
        )
        self.scale_shift_table = _normal(2, inner)
        self.norm_out = nn.LayerNorm(inner, eps=arch.norm_eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner, arch.out_channels)

    def joint_block(
        self,
        block: LTX2VideoTransformerBlock,
        x_obs: torch.Tensor | None,
        x_video: torch.Tensor,
        *,
        obs_rope: tuple[torch.Tensor, torch.Tensor] | None,
        video_rope: tuple[torch.Tensor, torch.Tensor],
        obs_block_mod: torch.Tensor | None,
        video_block_mod: torch.Tensor,
        obs_prompt_mod: torch.Tensor | None,
        video_prompt_mod: torch.Tensor,
        text_context: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        cached_obs: MainBackboneKV | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, MainBackboneKV]:
        """One trunk block. ``cached_obs`` reuses step-0 observation keys and skips the observation query."""
        if cached_obs is None and x_obs is None:
            raise ValueError("joint_block needs observation tokens or cached observation keys")
        if cached_obs is None and (obs_block_mod is None or obs_prompt_mod is None or obs_rope is None):
            raise ValueError("a fresh observation stream needs its rope and AdaLN modulation")
        video_ada = _add_table(block.scale_shift_table, video_block_mod)
        obs_ada = None if cached_obs is not None else _add_table(block.scale_shift_table, obs_block_mod)
        dtype = block.attn1.to_q.weight.dtype
        x_video = x_video.to(dtype=dtype)
        text_context = text_context.to(dtype=dtype)

        normed_video = _rms_modulate(block.norm1, x_video, video_ada, SHIFT_ATTN, SCALE_ATTN)
        if cached_obs is None:
            x_obs = x_obs.to(dtype=dtype)
            normed_obs = _rms_modulate(block.norm1, x_obs, obs_ada, SHIFT_ATTN, SCALE_ATTN)
            combined = torch.cat((normed_obs, normed_video), dim=1)
            key, value = block.attn1.project_kv(combined)
            query = block.attn1.project_q(combined)
            q_obs, q_video = query.split((normed_obs.shape[1], normed_video.shape[1]), dim=1)
            k_obs, k_video = key.split((normed_obs.shape[1], normed_video.shape[1]), dim=1)
            v_obs, v_video = value.split((normed_obs.shape[1], normed_video.shape[1]), dim=1)
            q_obs, k_obs = _rotate(q_obs, k_obs, obs_rope, block.attn1.heads)
            q_video, k_video = _rotate(q_video, k_video, video_rope, block.attn1.heads)
            obs_stream = StreamQKV(q_obs, k_obs, split_heads(v_obs, block.attn1.heads))
            gate_input = combined
        else:
            obs_stream = obs_stream_from_cache(cached_obs)
            query = block.attn1.project_q(normed_video)
            key, value = block.attn1.project_kv(normed_video)
            q_video, k_video = _rotate(query, key, video_rope, block.attn1.heads)
            v_video = value
            gate_input = normed_video
        video_stream = StreamQKV(q_video, k_video, split_heads(v_video, block.attn1.heads))
        empty = video_stream.key[:, :, :0, :]
        outputs, cached = route_blockwise_attention(
            StreamQKV(empty, empty, empty),
            obs_stream,
            video_stream,
            num_candidate_actions=1,
            tokens_per_candidate_action=0,
            action_horizon=self.arch.action_horizon,
        )
        if cached_obs is None:
            self_out = block.attn1.gated_out(torch.cat((outputs.obs, outputs.video), dim=1), gate_input)
            self_obs, self_video = self_out.split((x_obs.shape[1], x_video.shape[1]), dim=1)
            x_obs = _residual(x_obs, self_obs, obs_ada, GATE_ATTN)
        else:
            self_video = block.attn1.gated_out(outputs.video, gate_input)
            x_obs = None
        x_video = _residual(x_video, self_video, video_ada, GATE_ATTN)

        if cached_obs is None:
            cross_obs = _cross(block, x_obs, obs_ada, text_context, obs_prompt_mod, text_mask)
            x_obs = _residual(x_obs, cross_obs, obs_ada, GATE_Q)
        cross_video = _cross(block, x_video, video_ada, text_context, video_prompt_mod, text_mask)
        x_video = _residual(x_video, cross_video, video_ada, GATE_Q)

        if cached_obs is None:
            mlp_obs = block.ff(_rms_modulate(block.norm3, x_obs, obs_ada, SHIFT_MLP, SCALE_MLP))
            x_obs = _residual(x_obs, mlp_obs, obs_ada, GATE_MLP)
        mlp_video = block.ff(_rms_modulate(block.norm3, x_video, video_ada, SHIFT_MLP, SCALE_MLP))
        x_video = _residual(x_video, mlp_video, video_ada, GATE_MLP)
        return x_obs, x_video, cached

    def video_hidden(self, x_video: torch.Tensor, embedded_timestep: torch.Tensor) -> torch.Tensor:
        values = self.scale_shift_table.unsqueeze(0) + embedded_timestep.to(dtype=self.scale_shift_table.dtype)[:, None, :]
        shift, scale = values[:, 0], values[:, 1]
        normed = self.norm_out(x_video.float()).to(dtype=x_video.dtype)
        return normed * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def connect_text(self, text_features: torch.Tensor, text_mask: torch.Tensor | None) -> torch.Tensor:
        """Frozen connector context. Registers replace pads, so the result needs no mask.

        Experts read this tensor (JAX ``raw_text_context`` after ``_connect_text``). The gripper
        token is appended only for the trunk cross-attention.
        """
        batch, length, _ = text_features.shape
        limit = self.arch.text_context_length
        if length > limit:
            raise ValueError(f"{length} text tokens exceed text_context_length={limit}")
        if length < limit:
            pad = limit - length
            text_features = F.pad(text_features, (0, 0, 0, pad))
            if text_mask is None:
                text_mask = torch.ones(batch, length, dtype=torch.bool, device=text_features.device)
            text_mask = F.pad(text_mask, (0, pad), value=False)
        return self.text_connector(text_features, text_mask).detach()

    def append_proprio(self, context: torch.Tensor, proprio: torch.Tensor | None) -> torch.Tensor:
        """Gripper token from ``proprio_encoder``, appended as the last cross-attention row."""
        if proprio is None:
            return context
        token = self.proprio_encoder(proprio.to(dtype=context.dtype)).unsqueeze(1)
        return torch.cat((context, token), dim=1)

    def stream_modulation(self, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        block, embedded = self.time_embed(timesteps)
        prompt, _ = self.prompt_adaln(timesteps)
        batch = timesteps.shape[0]
        return (
            block.reshape(batch, 9, self.arch.inner_dim),
            prompt.reshape(batch, 2, self.arch.inner_dim),
            embedded,
        )

    def latent_rope(
        self, batch: int, frames: int, height: int, width: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coords = self.rope.prepare_video_coords(batch, frames, height, width, self.arch.frame_rate, device)
        return self.rope(coords)

    def _current_time_seconds(self, num_observation_latents: int) -> float:
        """Start of the last pixel frame of the observation latents, in causal coordinates."""
        temporal = self.arch.vae_scale[0]
        frames = temporal * (num_observation_latents - 1) + self.arch.causal_offset - 1
        return max(frames, 0) / self.arch.frame_rate

    def expert_rope(
        self,
        num_candidates: int,
        num_observation_latents: int,
        latent_height: int,
        latent_width: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chronological proprio prefix, then the chunk, offset from the current observation frame."""
        expert = self.mot_experts[0]
        current = self._current_time_seconds(num_observation_latents)
        before = tuple(reversed(expert.lag_seconds)) + (0.0,)
        proprio_seconds = [current - second for second in before]
        action_seconds = [
            current + (step + 1) / self.arch.action_steps_per_second for step in range(self.arch.action_horizon)
        ]
        seconds = (proprio_seconds + action_seconds) * num_candidates
        return self._positions_outside(seconds, latent_height, latent_width, device)

    def _positions_outside(
        self, seconds: list[float], latent_height: int, latent_width: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        count = len(seconds)
        start = torch.tensor(seconds, device=device, dtype=torch.float32)
        duration = 1.0 / self.arch.frame_rate
        time = torch.stack((start, start + duration), dim=-1)
        _, height_scale, width_scale = self.arch.vae_scale
        row = torch.tensor(
            [latent_height * height_scale, (latent_height + 1) * height_scale], device=device, dtype=torch.float32
        )
        col = torch.tensor(
            [latent_width * width_scale, (latent_width + 1) * width_scale], device=device, dtype=torch.float32
        )
        coords = torch.stack((time, row.expand(count, 2), col.expand(count, 2)), dim=0).unsqueeze(0)
        return self.rope(coords)

    def forward_video_from_cache(
        self,
        pdd_heads: PddHeads,
        video_latents: torch.Tensor,
        *,
        obs_tokens: torch.Tensor,
        obs_rope: tuple[torch.Tensor, torch.Tensor],
        video_rope: tuple[torch.Tensor, torch.Tensor],
        text_context: torch.Tensor,
        obs_block_mod: torch.Tensor,
        obs_prompt_mod: torch.Tensor,
        video_sigma: float,
        interval_weights: torch.Tensor | None,
        cache: list[MainBackboneKV] | None,
    ) -> tuple[torch.Tensor, list[MainBackboneKV]]:
        """Video tokens against the observation cache.

        Step 0 (``cache is None``) builds observation keys at timestep 0. Later calls reuse those
        keys. ``interval_weights`` applies the PDD head sum and advances the latents; ``None`` only
        refreshes video keys, which is how the action expert reads the finished future at sigma 0.
        """
        device = video_latents.device
        batch = video_latents.shape[0]
        dtype = self.proj_in.weight.dtype
        x_video = self.proj_in(latents_to_tokens(video_latents).to(dtype=dtype))
        x_obs = None if cache is not None else obs_tokens
        video_block, video_prompt, embedded = self.stream_modulation(
            torch.full((batch,), video_sigma * self.arch.num_train_timesteps, device=device, dtype=torch.float32)
        )
        new_cache: list[MainBackboneKV] = []
        for index, block in enumerate(self.blocks):
            x_obs, x_video, kv = self.joint_block(
                block,
                x_obs,
                x_video,
                obs_rope=None if cache is not None else obs_rope,
                video_rope=video_rope,
                obs_block_mod=None if cache is not None else obs_block_mod,
                video_block_mod=video_block,
                obs_prompt_mod=None if cache is not None else obs_prompt_mod,
                video_prompt_mod=video_prompt,
                text_context=text_context,
                cached_obs=None if cache is None else cache[index],
            )
            new_cache.append(kv)
        if interval_weights is None:
            return video_latents, new_cache
        hidden = self.video_hidden(x_video, embedded)
        weights = interval_weights.to(device=device, dtype=torch.float32).view(1, -1).expand(batch, -1)
        delta = pdd_heads.weighted(hidden, weights).to(dtype=video_latents.dtype)
        video_latents = video_latents + tokens_to_latents(delta, tuple(video_latents.shape))
        return video_latents, new_cache

    def forward_expert_velocity(
        self,
        cache: list[MainBackboneKV],
        action: torch.Tensor,
        *,
        expert_text: torch.Tensor,
        expert_text_mask: torch.Tensor | None,
        action_timestep: torch.Tensor,
        proprio_current: torch.Tensor,
        proprio_lags: torch.Tensor,
        lags_is_pad: torch.Tensor | None,
        expert_rope: tuple[torch.Tensor, torch.Tensor],
        num_candidate_actions: int = 1,
    ) -> torch.Tensor:
        """Flow-expert velocity from cached observation and video keys. ``action`` is ``[batch, horizon, dim]``."""
        if len(cache) != len(self.blocks):
            raise ValueError(f"expert cache has {len(cache)} layers, backbone has {len(self.blocks)}")
        batch = action.shape[0]
        device = action.device
        expert = self.mot_experts[0]
        tokens = expert.build_tokens(action[:, None], proprio_current, proprio_lags, lags_is_pad)
        timestep_projection, expert_context = expert.condition_embedder(action_timestep, expert_text)
        if expert_text_mask is not None and expert_text.shape[1] != expert_text_mask.shape[1]:
            raise ValueError("expert text and its mask disagree on length")
        clean_mask = expert.clean_token_mask(device)
        own_mask = None
        if lags_is_pad is not None and bool(lags_is_pad.any()):
            visible = torch.ones(batch, expert.tokens_per_candidate, dtype=torch.bool, device=device)
            visible[:, : expert.num_lags] = ~lags_is_pad
            own_mask = visible.repeat(1, num_candidate_actions)
        for index, _block in enumerate(self.blocks):
            kv = cache[index]
            if kv.k_video is None or kv.v_video is None:
                raise ValueError("the action expert reads video keys; the cache has none")
            shared_key = torch.cat((kv.k_obs, kv.k_video), dim=2).detach()
            shared_value = torch.cat((kv.v_obs, kv.v_video), dim=2).detach()
            tokens = expert.layers[index](
                tokens,
                shared_kv=AttentionKV(shared_key, shared_value),
                rope=expert_rope,
                modulation=expert.layer_modulation(index, timestep_projection),
                clean_modulation=expert.clean_modulation(index),
                clean_token_mask=clean_mask,
                num_candidate_actions=num_candidate_actions,
                context=expert_context,
                context_mask=expert_text_mask,
                own_key_mask=own_mask,
            )
        return expert.extract_velocity(tokens, num_candidate_actions)[:, 0]

    def predict_actions(
        self,
        pdd_heads: PddHeads,
        observation_latents: torch.Tensor,
        text_features: torch.Tensor,
        proprio_prefix_current: torch.Tensor,
        proprio_prefix_lags: torch.Tensor,
        *,
        video_latents: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        proprio: torch.Tensor | None = None,
        proprio_prefix_lags_is_pad: torch.Tensor | None = None,
        action_noise: torch.Tensor | None = None,
        num_video_frames: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """PDD video, then one L1 action readout. Returns ``[batch, horizon, action_dim]``.

        MotPolicy generates the future with ``validation_solver='pdd'`` (four unguided passes on
        the observation cache) and samples actions separately. The own-motion expert is
        ``action_objective='l1_regression'``: one forward of the all-zero chunk at timestep 1000,
        conditioned on the denoised future at video timestep 0, and the chunk is ``-velocity``.
        ``action_noise`` is the flow sampler's draw; this objective does not use it.
        """
        del action_noise
        if observation_latents.ndim != 5:
            raise ValueError(f"observation_latents must be [batch, channels, frames, height, width], got {tuple(observation_latents.shape)}")
        batch, channels, obs_frames, height, width = observation_latents.shape
        device = observation_latents.device
        if video_latents is None:
            # YAM serve is 3 observation latents plus 4 prediction latents (7 × 144 = 1008 tokens).
            frames = 4 if num_video_frames is None else num_video_frames
            video_latents = torch.randn(
                batch, channels, frames, height, width, device=device, dtype=observation_latents.dtype, generator=generator
            )
        video_frames = video_latents.shape[2]
        dtype = self.proj_in.weight.dtype
        obs_tokens = self.proj_in(latents_to_tokens(observation_latents).to(dtype=dtype))
        obs_tokens = obs_tokens + self.keyframes_abs_pos_embedding.to(dtype=dtype)
        expert_text = self.connect_text(text_features.to(dtype=dtype), text_mask)
        text_context = self.append_proprio(expert_text, None if proprio is None else proprio.to(dtype=dtype))
        rope = self.latent_rope(batch, obs_frames + video_frames, height, width, device)
        obs_count = obs_frames * height * width
        video_count = video_frames * height * width
        obs_rope = _slice_rope(rope, 0, obs_count)
        video_rope = _slice_rope(rope, obs_count, obs_count + video_count)
        obs_block, obs_prompt, _ = self.stream_modulation(torch.zeros(batch, device=device, dtype=torch.float32))
        expert_rope = self.expert_rope(1, obs_frames, height, width, device)
        shift = ltx_resolution_shift(obs_count + video_count)
        grid = sigma_grid(self.arch.pdd_intervals, shift, device)
        interval = (grid[1:] - grid[:-1]).float()
        block = self.arch.pdd_intervals // self.arch.pdd_steps
        video_kwargs = dict(
            obs_tokens=obs_tokens,
            obs_rope=obs_rope,
            video_rope=video_rope,
            text_context=text_context,
            obs_block_mod=obs_block,
            obs_prompt_mod=obs_prompt,
        )
        cache = None
        for step in range(self.arch.pdd_steps):
            start = step * block
            weights = block_weights(interval, start, start + block)
            video_latents, cache = self.forward_video_from_cache(
                pdd_heads,
                video_latents,
                video_sigma=float(grid[start]),
                interval_weights=weights,
                cache=cache,
                **video_kwargs,
            )
        _, cache = self.forward_video_from_cache(
            pdd_heads,
            video_latents,
            video_sigma=0.0,
            interval_weights=None,
            cache=cache,
            **video_kwargs,
        )
        zeros = torch.zeros(
            batch,
            self.arch.action_horizon,
            self.arch.action_dim,
            device=device,
            dtype=observation_latents.dtype,
        )
        timestep = torch.full((batch,), float(self.arch.num_train_timesteps), device=device, dtype=torch.float32)
        velocity = self.forward_expert_velocity(
            cache,
            zeros,
            expert_text=expert_text,
            expert_text_mask=None,
            action_timestep=timestep,
            proprio_current=proprio_prefix_current,
            proprio_lags=proprio_prefix_lags,
            lags_is_pad=proprio_prefix_lags_is_pad,
            expert_rope=expert_rope,
        )
        return (-velocity).to(dtype=observation_latents.dtype)


class OptimistPolicy(nn.Module):
    """Trunk plus PDD heads. ``predict`` and ``__call__`` return the action chunk."""

    def __init__(self, backbone: JointLtxDiT, pdd_heads: PddHeads):
        super().__init__()
        self.backbone = backbone
        self.pdd_heads = pdd_heads

    def predict(self, *args, **kwargs) -> torch.Tensor:
        return self.backbone.predict_actions(self.pdd_heads, *args, **kwargs)

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        return self.predict(*args, **kwargs)


def build_optimist_policy(arch: OptimistArch | None = None) -> OptimistPolicy:
    arch = arch or OptimistArch()
    backbone = JointLtxDiT(arch)
    heads = PddHeads(arch.pdd_intervals, arch.inner_dim, arch.out_channels)
    return OptimistPolicy(backbone, heads)


def _zeros(*shape: int) -> nn.Parameter:
    tensor = torch.empty(*shape)
    if tensor.device.type != "meta":
        nn.init.zeros_(tensor)
    return nn.Parameter(tensor)


def _normal(*shape: int) -> nn.Parameter:
    tensor = torch.empty(*shape)
    if tensor.device.type != "meta":
        nn.init.normal_(tensor, std=shape[-1] ** -0.5)
    return nn.Parameter(tensor)


def _rotate(
    query: torch.Tensor, key: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    query = apply_split_rotary_emb(split_heads(query, heads), rope)
    key = apply_split_rotary_emb(split_heads(key, heads), rope)
    return query, key


def _cross(
    block: LTX2VideoTransformerBlock,
    hidden: torch.Tensor,
    ada: torch.Tensor,
    text_context: torch.Tensor,
    prompt_mod: torch.Tensor,
    text_mask: torch.Tensor | None,
) -> torch.Tensor:
    normed = _rms_modulate(block.norm2, hidden, ada, SHIFT_Q, SCALE_Q)
    context = _prompt_context(text_context, block.prompt_scale_shift_table, prompt_mod)
    query = split_heads(block.attn2.project_q(normed), block.attn2.heads)
    key, value = block.attn2.project_kv(context)
    attn = apply_attention(query, split_heads(key, block.attn2.heads), split_heads(value, block.attn2.heads), text_mask)
    return block.attn2.gated_out(attn, normed)
