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
# Modified for xDiT: the inference flow of NVlabs/Sana inference_video_scripts/inference_sana_video25.py and the
# stereo packing of diffusion/model/audio_vae/__init__.py, as an xDiT pipeline (components, device placement,
# CFG parallel). The denoising arithmetic is unchanged.
"""Text to video with synchronized stereo audio for SANA-Video 2.5."""

from typing import Optional

import torch

from xfuser.core.utils.runner_utils import log

from .sampler import AVSamplerConfig, FewStepSamplerConfig, initial_noise, sample_av, sample_av_fewstep
from .text_encoder import format_av_prompt

AUDIO_SAMPLE_RATE = 32000
AUDIO_TOKENS_PER_SECOND = 40


def decode_stereo_audio(audio_vae, latents: torch.Tensor, num_samples: Optional[int] = None) -> torch.Tensor:
    """Latents (B, T, 64) -> stereo waveform (B, 2, T * hop) with the mono H3 audio VAE.

    Each token packs the left and right channels' 32-channel latents, normalized by the VAE's statistics.
    """
    b, t, _ = latents.shape
    mean = torch.tensor(audio_vae.config.latents_mean, dtype=torch.float32, device=latents.device)[None, :, None]
    std = torch.tensor(audio_vae.config.latents_std, dtype=torch.float32, device=latents.device)[None, :, None]
    z = latents.float().reshape(b, t, 2, 32).permute(0, 2, 3, 1).reshape(b * 2, 32, t)
    with torch.autocast(device_type=latents.device.type, enabled=False):
        waveform = audio_vae.decode(z * std + mean).sample.reshape(b, 2, -1)
    return waveform[..., :num_samples].float()


def decode_video(vae, latents: torch.Tensor) -> torch.Tensor:
    """Latents (B, 128, T, H, W) -> uint8 frames (B, 8 * (T - 1), H * 32, W * 32, 3).

    The VAE returns ``8 (T - 1) + 1`` frames; as upstream, the last one (which closes the interval) is dropped.
    """
    latents = latents.to(vae.dtype)
    mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
    std = vae.latents_std.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
    latents = (latents * std / vae.config.scaling_factor + mean).to(vae.dtype)
    frames = vae.decode(latents, temb=None, return_dict=False)[0]
    return frames[:, :, :-1].float().add(1).div(2).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 4, 1)


class SanaVideo25Pipeline:
    _component_names = ("transformer", "vae", "audio_vae", "text_encoder")

    def __init__(self, transformer, vae, audio_vae, text_encoder, fps: int = 24):
        self.transformer = transformer
        self.vae = vae
        self.audio_vae = audio_vae
        self.text_encoder = text_encoder  # Qwen3VLTextEncoder; its language model is the nn.Module
        self.fps = fps
        self.vae_scale_factor_spatial = 32
        self.vae_scale_factor_temporal = 8

    @property
    def components(self):
        return {
            "transformer": self.transformer,
            "vae": self.vae,
            "audio_vae": self.audio_vae,
            "text_encoder": self.text_encoder.model,
        }

    @property
    def _execution_device(self):
        return next(self.transformer.parameters()).device

    @property
    def audio_sample_rate(self) -> int:
        return AUDIO_SAMPLE_RATE

    def to(self, device):
        for component in self.components.values():
            if isinstance(component, torch.nn.Module):
                component.to(device)
        return self

    def encode_prompt(self, prompt: str, negative_prompt: Optional[str] = ""):
        """Features of the prompt and, unless ``negative_prompt`` is None, of the negative prompt.

        The prompt is put into the three-section format; the negative prompt is encoded as written, as upstream
        encodes its empty one.
        """
        prompt = format_av_prompt(prompt)
        if self.text_encoder.num_tokens(prompt) > self.text_encoder.max_length:
            log(f"The prompt is truncated to {self.text_encoder.max_length} tokens: {prompt[:80]}...")
        text, text_mask = self.text_encoder(prompt)
        if negative_prompt is None:
            return text, text_mask, None, None
        null_text, null_mask = self.text_encoder(negative_prompt)
        return text, text_mask, null_text, null_mask

    @staticmethod
    def latent_shapes(height: int, width: int, duration: int, fps: int):
        video = (1, 128, duration * fps // 8 + 1, height // 32, width // 32)
        audio = (1, duration * AUDIO_TOKENS_PER_SECOND, 64)
        return video, audio

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        negative_prompt: str = "",
        height: int = 768,
        width: int = 1344,
        duration: int = 5,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        flow_shift: Optional[float] = None,
        seed: int = 42,
        cfg_split=None,
        output_type: str = "decoded",
    ):
        """Returns ``(frames, waveform)``: uint8 frames (T, H, W, 3) and a float stereo waveform (2, S); or the
        latents ``(video, audio)`` with ``output_type="latent"``."""
        device = self._execution_device
        # The few-step model samples without guidance, so it has no use for the negative prompt.
        fewstep = self.transformer.is_fewstep
        text, text_mask, null_text, null_mask = self.encode_prompt(prompt, None if fewstep else negative_prompt)
        video_shape, audio_shape = self.latent_shapes(height, width, duration, self.fps)
        video, audio = initial_noise(video_shape, audio_shape, seed, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            if fewstep:
                cfg = FewStepSamplerConfig(steps=num_inference_steps or FewStepSamplerConfig.steps)
                video, audio = sample_av_fewstep(self.transformer, video, audio, text, text_mask, self.fps, cfg, seed)
            else:
                cfg = AVSamplerConfig(steps=num_inference_steps or AVSamplerConfig.steps)
                if guidance_scale is not None:
                    cfg.video_cfg = guidance_scale
                if flow_shift is not None:
                    cfg.video_shift = flow_shift
                video, audio = sample_av(
                    self.transformer,
                    video,
                    audio,
                    text,
                    text_mask,
                    null_text,
                    null_mask,
                    self.fps,
                    cfg,
                    seed,
                    cfg_split=cfg_split,
                )
        if output_type == "latent":
            return video, audio
        waveform = decode_stereo_audio(self.audio_vae, audio, duration * AUDIO_SAMPLE_RATE)[0]
        frames = decode_video(self.vae, video)[0]
        return frames, waveform


def cfg_parallel_split(model, cond_args, uncond_args):
    """Evaluate the conditional branch on CFG rank 0 and the unconditional one on rank 1, then exchange."""
    from xfuser.core.distributed import get_cfg_group, get_classifier_free_guidance_rank

    args = cond_args if get_classifier_free_guidance_rank() == 0 else uncond_args
    video, audio = model(*args)
    batch = video.shape[0]
    video = get_cfg_group().all_gather(video.contiguous(), dim=0)
    audio = get_cfg_group().all_gather(audio.contiguous(), dim=0)
    return (video[:batch], audio[:batch]), (video[batch:], audio[batch:])
