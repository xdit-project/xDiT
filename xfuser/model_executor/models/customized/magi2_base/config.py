# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: plain dataclasses instead of pydantic models; only what inference in xDiT reads.

"""MAGI-2 architecture and sampling constants (configs/magi2.json of the release)."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class MoEConfig:
    """Multi-head MoE: the hidden splits into ``num_heads`` heads, each routed to ``top_k`` of its ``num_experts``."""

    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    num_heads: int = 16
    moe_layers: Tuple[int, ...] = tuple(range(2, 38))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    # Width the hidden is projected to before the routed experts.
    split_merge_intermediate_size: int = 8192


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    # Width of the dense SwiGLU MLPs (the layers not in moe.moe_layers).
    intermediate_size: int = 16384
    # Layers whose norms and projections have one weight per modality (video, audio, text).
    mm_layers: Tuple[int, ...] = (0, 1, 38, 39)
    # Residual streams of the manifold-constrained hyper-connections.
    num_stream: int = 4
    moe: MoEConfig = MoEConfig()

    def __post_init__(self):
        if self.num_heads_q % self.num_heads_kv:
            raise ValueError(
                f"num_heads_q ({self.num_heads_q}) must be a multiple of num_heads_kv ({self.num_heads_kv})"
            )


# Sampling: Euler on a shifted schedule per stream, without classifier-free guidance.
VIDEO_SHIFT = 7.0
AUDIO_SHIFT = 3.0

# Latents: the Wan2.2 VAE's (time, height, width) strides and channels, the audio VAE's channels and rate.
VAE_STRIDE = (4, 16, 16)
VIDEO_CHANNELS = 48
AUDIO_CHANNELS = 64
SAMPLE_RATE = 44100
AUDIO_STRIDE = 1024
AUDIO_LATENT_FPS = 43.066

# Width of the sinusoidal diffusion-time features written into the first channels of every token.
TIME_CHANNELS = 64
# RoPE time units per second of the time axis video and audio share.
TIME_POS_FPS = 5.0
