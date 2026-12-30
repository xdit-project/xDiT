# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: text-to-video and image-to-video only, no LLM prompt rewriting; the VAEs are MAGI-2-preview's
# copies; sizes, frame counts and steps come from the runner.

"""MAGI-2 end to end: prompt (+ first frame) -> video and audio latents -> frames and waveform.

Every rank holds its share of the transformer and runs every denoising step. The last rank alone holds the text
encoder and the VAEs: it encodes the request, broadcasts the conditions, and decodes the result.
"""

import hashlib
import math
from typing import Callable, Optional

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from xfuser.core.distributed.parallel_state import get_ulysses_parallel_group

from . import config as C
from . import parallel
from .sequence import Sequence
from .transformer import Magi2Transformer

FRAME_RATES = (25.0, 12.5)
# Frames of the uint8 conversion per GPU chunk after the decode.
_DECODE_CHUNK = 16


def tail_frames(fps: float) -> int:
    """Copies of the last decoded frame that end a clip: one at 25 fps, none at 12.5 fps."""
    return 1 if fps == 25.0 else 0


def latent_lengths(num_frames: int, fps: float) -> tuple[int, int]:
    """(video, audio) latent frames of a clip of at least ``num_frames`` frames. The video VAE decodes 1 + 4k frames
    and ``tail_frames`` follow them (250 frames at 25 fps: 63 latents, 249 decoded frames; 125 at 12.5 fps: 32
    latents); the audio latents (44.1 kHz / 1024) cover the clip."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    tail, stride = tail_frames(fps), C.VAE_STRIDE[0]
    video = max(1, math.ceil((num_frames - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    return video, max(1, math.ceil(clip * C.SAMPLE_RATE / C.AUDIO_STRIDE))


def center_crop(image: Image.Image, height: int, width: int) -> Image.Image:
    """Center-crop ``image`` to the height:width aspect ratio."""
    w, h = image.size
    if w == width and h == height:
        return image
    if h / w > height / width:
        new_w, new_h = int(w), int(int(w) * height / width)
    else:
        new_w, new_h = int(int(h) * width / height), int(h)
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def sample_noise(shape, *, seed: int, stream: str, device) -> torch.Tensor:
    """fp32 standard normal noise of one stream ("base_video", "base_audio") of a request seed, drawn on the host from
    the stream's own generator: the same on every rank."""
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator).to(device)


def _shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * t / (1 + (shift - 1) * t)


@torch.no_grad()
def denoise(
    model: Magi2Transformer,
    seq: Sequence,
    *,
    video: torch.Tensor,
    audio: torch.Tensor,
    first_frame: Optional[torch.Tensor],
    steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Euler from noise video [C, T, H, W] / audio [A, 64] on the shifted schedules, every step
    x <- x - v(x, t) (t - t_next). ``first_frame`` [C, 1, H, W] (image-to-video) is held clean at time 0."""
    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    video_ts, audio_ts = _shift(schedule, C.VIDEO_SHIFT), _shift(schedule, C.AUDIO_SHIFT)
    T = video.shape[1]

    def hold(x: torch.Tensor) -> torch.Tensor:
        return x if first_frame is None else torch.cat([first_frame.to(x), x[:, 1:]], dim=1)

    for i in range(steps):
        video = hold(video)
        video_t = video_ts[i].repeat(T)
        if first_frame is not None:
            video_t[0] = 0
        v_video, v_audio = seq.forward(model, video, video_t, audio, audio_t=float(audio_ts[i]))
        video = hold(video - v_video * (video_ts[i] - video_ts[i + 1]).to(video.device))
        audio = audio - v_audio * (audio_ts[i] - audio_ts[i + 1]).to(audio.device)
    return video, audio


class Magi2BasePipeline:
    """The transformer on every rank; ``text_encoder``, ``load_vae``, ``video_decoder`` (Turbo-VAED) and
    ``audio_decoder`` on the last rank, None on the others. ``load_vae`` returns the Wan2.2 VAE, which only encodes a
    first frame: it is loaded with the first request that has one."""

    def __init__(
        self,
        transformer,
        text_encoder,
        load_vae: Optional[Callable],
        video_decoder,
        audio_decoder,
        device: torch.device,
    ) -> None:
        self.transformer, self.text_encoder, self.vae, self._load_vae = transformer, text_encoder, None, load_vae
        self.video_decoder, self.audio_decoder = video_decoder, audio_decoder
        self._execution_device = device

    @property
    def components(self) -> dict:
        return {
            "transformer": self.transformer,
            "text_encoder": self.text_encoder and self.text_encoder.model,
            "vae": self.vae and self.vae.vae,
            "video_decoder": self.video_decoder,
            "audio_decoder": self.audio_decoder,
        }

    def _encode_image(self, image: Image.Image, height: int, width: int) -> torch.Tensor:
        """First frame -> [C, 1, h, w] latent: center-cropped to the aspect ratio, then lanczos-resized."""
        if self.vae is None:
            self.vae = self._load_vae()
        image = center_crop(image.convert("RGB"), height, width).resize((width, height), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)
        pixels = (2.0 * pixels - 1.0).to(self._execution_device, torch.bfloat16)
        # One frame: compiling the VAE's blocks for it would cost far more than it saves.
        with torch.compiler.set_stance("force_eager"):
            return self.vae.encode(pixels[None, :, None].float())[0]

    @staticmethod
    def _on_main(compute: Callable, share: bool):
        """``compute()`` on the last rank, and with ``share`` its result on every rank (None there otherwise). Every rank
        waits for it, and an error in it ends the request on all of them: none is left waiting in a collective."""
        result, failure, message = None, None, None
        if parallel.is_main():
            try:
                result = compute()
            except Exception as error:
                failure, message = error, f"{type(error).__name__}: {error}"
        if parallel.world_size() > 1:
            group = get_ulysses_parallel_group()
            box = [message, result if share else None]
            dist.broadcast_object_list(box, src=dist.get_global_rank(group, parallel.world_size() - 1), group=group)
            message = box[0]
            result = result if parallel.is_main() else box[1]
        if failure is not None:
            raise failure
        if message is not None:
            raise RuntimeError(f"MAGI-2 failed on the last rank: {message}")
        return result

    def _encode(self, prompt: str, image: Optional[Image.Image], height: int, width: int) -> dict:
        """The conditions of a request."""
        first_frame = None if image is None else self._encode_image(image, height, width).cpu()
        return {"text": self.text_encoder.encode(prompt), "first_frame": first_frame}

    def _decode_video(self, latent: torch.Tensor, tail: int) -> np.ndarray:
        """[C, T, H, W] latent -> [T' + tail, H', W', 3] uint8, ending in ``tail`` copies of the last frame."""
        video = self.video_decoder.decode(latent[None].to(self._execution_device, torch.bfloat16))[0]
        chunks = []
        for start in range(0, video.shape[1], _DECODE_CHUNK):
            chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
        return torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        *,
        height: int,
        width: int,
        num_frames: int,
        fps: float,
        num_inference_steps: int,
        seed: int,
        image: Optional[Image.Image] = None,
    ) -> Optional[tuple[np.ndarray, torch.Tensor]]:
        """Frames [T, H, W, 3] uint8 and the waveform [2, S] at 44.1 kHz on the last rank, None on the others."""
        device = self._execution_device
        T, A = latent_lengths(num_frames, fps)
        grid = (T, height // C.VAE_STRIDE[1], width // C.VAE_STRIDE[2])
        cond = self._on_main(lambda: self._encode(prompt, image, height, width), share=True)
        seq = Sequence(grid=grid, fps=fps, audio_len=A, text=cond["text"].to(device), device=device)
        video, audio = denoise(
            self.transformer,
            seq,
            video=sample_noise((1, C.VIDEO_CHANNELS, *grid), seed=seed, stream="base_video", device=device)[0],
            audio=sample_noise((1, A, C.AUDIO_CHANNELS), seed=seed, stream="base_audio", device=device)[0],
            first_frame=None if cond["first_frame"] is None else cond["first_frame"].to(device),
            steps=num_inference_steps,
        )
        del seq
        return self._on_main(
            lambda: (self._decode_video(video, tail_frames(fps)), self.audio_decoder(audio).float().cpu()), share=False
        )
