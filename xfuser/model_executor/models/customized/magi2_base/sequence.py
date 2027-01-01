# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: text-to-video and image-to-video sequences only (no reference media); padding follows xDiT's
# Ulysses degree.

"""The token sequence of one denoising forward: rows, RoPE coordinates and modalities.

Rows:   [video] [audio] [text] [pad]

Every latent has patch size 1: a [C, T, H, W] latent becomes T * H * W rows of C channels in (t, h, w) order.
"""

import functools
import math
from typing import Optional

import torch

from . import config as C
from . import parallel
from .transformer import AUDIO, TEXT, VIDEO, ForwardContext, Magi2Transformer


def tokens(latent: torch.Tensor) -> torch.Tensor:
    """[C, T, H, W] -> [T * H * W, C]."""
    return latent.flatten(1).transpose(0, 1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    position = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=position.device) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def get_coords(shape, ref_shape, time_positions: Optional[torch.Tensor] = None, device=None) -> torch.Tensor:
    """[T * H * W, 9] coords (t, h, w, T, H, W, ref_T, ref_H, ref_W) of a (T, H, W) grid; ``time_positions`` [T]
    replace arange(T) on the time axis."""
    T, H, W = shape
    t = torch.arange(T, device=device, dtype=torch.float32) if time_positions is None else time_positions.float()
    grid = torch.meshgrid(
        t,
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    flat = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([T, H, W, *ref_shape], device=device, dtype=torch.float32)
    return torch.cat([flat, meta.expand(flat.shape[0], -1)], dim=-1)


def to_4axis(coords: torch.Tensor, text_pos: torch.Tensor, zero_thw: bool = False) -> torch.Tensor:
    """Prepend the text-order axis to 9-dim coords; text rows sit on that axis alone (``zero_thw``)."""
    thw = torch.zeros_like(coords[:, :3]) if zero_thw else coords[:, :3]
    return torch.cat([text_pos[:, None].float(), thw, coords[:, 3:]], dim=-1)


def _video_positions(latent_t: int, fps: float, seconds: float, device) -> torch.Tensor:
    """The first latent is the first frame alone, at 0; the others at the centres of equal shares of the rest."""
    zero = torch.zeros(1, device=device)
    if latent_t == 1:
        return zero
    chunk = (seconds - 1.0 / fps) / (latent_t - 1)
    idx = torch.arange(latent_t - 1, device=device, dtype=torch.float32)
    return torch.cat([zero, 1.0 / fps + chunk * (idx + 0.5)]) * C.TIME_POS_FPS


def _audio_positions(n: int, seconds: float, device) -> torch.Tensor:
    idx = torch.arange(n, device=device, dtype=torch.float32)
    return 0.0 + (idx + 0.5) * (seconds / n) * C.TIME_POS_FPS


def _coords(grid, fps: float, audio_len: int, text_len: int, device) -> list[torch.Tensor]:
    """The video and the audio are one position each on the text axis, the text one per token after them; on the
    time axis the video (at ``fps``) and the audio cover the same clip."""
    T, H, W = grid
    seconds = max((1.0 + (T - 1) * C.VAE_STRIDE[0]) / fps, audio_len / C.AUDIO_LATENT_FPS)
    video = get_coords((T, H, W), (T, H, W), _video_positions(T, fps, seconds, device), device)
    audio = get_coords((audio_len, 1, 1), (audio_len, 1, 1), _audio_positions(audio_len, seconds, device), device)
    text = get_coords((text_len, 1, 1), (1, 1, 1), device=device)
    return [
        to_4axis(video, torch.full((video.shape[0],), 0, device=device)),
        to_4axis(audio, torch.full((audio_len,), 1, device=device)),
        to_4axis(text, torch.arange(2, 2 + text_len, device=device), zero_thw=True),
    ]


class Sequence:
    """The rows of one request, the same at every denoising step but for the noisy video and audio and their times:
    the video at ``fps`` on a ``grid`` latent grid, ``audio_len`` audio rows, and text [L, 5120]."""

    def __init__(self, *, grid: tuple[int, int, int], fps: float, audio_len: int, text: torch.Tensor, device) -> None:
        if audio_len < 1 or text.shape[0] < 1:
            raise ValueError(f"MAGI-2 needs audio and text rows, got {audio_len} and {text.shape[0]}")
        self.grid, self.device = grid, device
        self.V, self.A, L = math.prod(grid), audio_len, text.shape[0]
        self.valid = self.V + self.A + L
        self.total = math.ceil(self.valid / parallel.world_size()) * parallel.world_size()
        pad = self.total - self.valid

        self.modality = torch.repeat_interleave(
            torch.tensor([VIDEO, AUDIO, TEXT], device=device), torch.tensor([self.V, self.A, L + pad], device=device)
        )
        pad_coords = get_coords((pad, 1, 1), (pad, 1, 1), device=device)
        pad_coords = to_4axis(pad_coords, torch.zeros(pad, device=device), zero_thw=True)
        self.coords = torch.cat(_coords(grid, fps, audio_len, L, device) + [pad_coords])
        self.text = torch.cat([text, text.new_zeros(pad, text.shape[1])])
        self._contexts: dict[bool, ForwardContext] = {}

    @functools.cached_property
    def local_order(self) -> torch.Tensor:
        """The rows [L] with the video along a 3D space-filling curve: neighbours in the clip are neighbours in the
        sequence, so a block of keys that a sparse backend averages is a compact patch and not a strip of a frame."""
        from xfuser.core.sparge_attention.sparge import get_gilbert_perm

        video, _ = get_gilbert_perm(self.grid, torch.device(self.device))
        return torch.cat([video, torch.arange(self.V, self.total, device=self.device)])

    def _context(self, model: Magi2Transformer, local: bool) -> ForwardContext:
        """What the steps of this request share, with ``local`` in :attr:`local_order`."""
        if local not in self._contexts:
            order = self.local_order if local else None
            self._contexts[local] = model.context(self.text, self.coords, self.modality, self.valid, order)
        return self._contexts[local]

    def forward(
        self, model: Magi2Transformer, video: torch.Tensor, video_t: torch.Tensor, audio: torch.Tensor, audio_t: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocity of the video [C, T, H, W] (diffusion time ``video_t`` [T] per latent frame) and of the audio
        [A, 64] (``audio_t``), both fp32."""
        x = torch.zeros(self.total, C.AUDIO_CHANNELS, device=self.device)
        x[: self.V, : video.shape[0]] = tokens(video).float()
        x[self.V : self.V + self.A, : audio.shape[1]] = audio.float()
        raw_t = torch.zeros(self.total, device=self.device)
        raw_t[: self.V] = video_t.float().to(self.device).repeat_interleave(self.V // video_t.numel())
        raw_t[self.V : self.V + self.A] = audio_t
        time_features = sinusoidal_embedding_1d(C.TIME_CHANNELS, raw_t)
        time_features[self.valid :] = 0

        out = model(x, time_features, lambda local: self._context(model, local))
        T, H, W = self.grid
        video_v = out[: self.V, : video.shape[0]].reshape(T, H, W, -1).permute(3, 0, 1, 2)
        return video_v, out[self.V : self.V + self.A]
