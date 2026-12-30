# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: text-to-video and image-to-video only, no LLM prompt rewriting; the VAEs are MAGI-2-preview's
# copies; sizes, frame counts and steps come from the runner.

"""MAGI-2 end to end: prompt (+ first frame) -> video and audio latents -> frames and waveform.

Every rank holds its share of the transformer and runs every denoising step. The last rank also holds the text encoder,
the VAE and the decoders: it encodes the request, broadcasts the conditions, and decodes the result. With
--use_parallel_vae every rank holds the video decoder and decodes some of the clip's time windows.
"""

import hashlib
import math
from typing import Callable, Iterable, Optional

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


def decode_windows(decoder, latent: torch.Tensor, rank: int, world_size: int) -> dict[int, torch.Tensor]:
    """The windows of :meth:`TurboVAED.decode` that ``rank`` decodes, by index: [t, H, W, 3] uint8 frames without the
    frames they share with their neighbours. latent [C, T, H, W].

    The decoder has no state between windows: a first one of ``first_chunk_size`` latent frames, then one per
    ``step_size``, each with one more latent frame of context on every side that has a neighbour."""
    first, step, ratio = decoder.first_chunk_size, decoder.step_size, decoder.temporal_compression_ratio
    mean, inverse_std = (t.to(latent.device).view(-1, 1, 1, 1) for t in decoder.scale)
    z = (latent / inverse_std + mean).to(latent.dtype)
    T = z.shape[1]
    padded = first + max(0, math.ceil((T - first) / step)) * step
    z = torch.cat([z, z[:, -1:].expand(-1, padded - T, -1, -1)], dim=1)
    starts = [0, *range(first, padded, step)]
    frames = {}
    for index in range(rank, len(starts), world_size):
        start, end = starts[index], (starts + [padded])[index + 1]
        left, right = int(start > 0), int(end < padded)
        out = decoder.decoder(z[None, :, start - left : end + right], is_first_chunk=start == 0)[0]
        out = out[:, left * ratio : out.shape[1] - right * ratio]
        out = out.float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
        frames[index] = out.permute(1, 2, 3, 0).to(torch.uint8)
    return frames


def decode_video(decoder, latent: torch.Tensor, tail: int, distributed: bool) -> Optional[np.ndarray]:
    """[C, T, H, W] latent -> [1 + 4 (T - 1) + tail, H', W', 3] uint8, ending in ``tail`` copies of the last frame, on
    the last rank. ``distributed`` spreads the windows over the ranks, which must all call this."""
    ws, rank = (parallel.world_size(), parallel.rank()) if distributed else (1, 0)
    frames, failure = None, None
    try:
        frames = decode_windows(decoder, latent, rank, ws)
    except Exception as error:
        failure = error
    if ws == 1 and failure is not None:
        raise failure
    if ws > 1:
        # Before the gather: a rank that failed would leave the others waiting in it.
        failures = [None] * ws
        message = failure and f"{type(failure).__name__}: {failure}"
        dist.all_gather_object(failures, message, group=get_ulysses_parallel_group())
        if failure is not None:
            raise failure
        for other, message in enumerate(failures):
            if message is not None:
                raise RuntimeError(f"MAGI-2 failed to decode on rank {other}: {message}")
        # Equal blocks for the gather: a rank's windows one after another, each as long as the longest.
        first, step, ratio = decoder.first_chunk_size, decoder.step_size, decoder.temporal_compression_ratio
        count = 1 + max(0, math.ceil((latent.shape[1] - first) / step))
        lengths = [1 + ratio * (first - 1), *[ratio * step] * (count - 1)]
        size = [latent.shape[2] * C.VAE_STRIDE[1], latent.shape[3] * C.VAE_STRIDE[2], 3]
        block = torch.zeros(math.ceil(count / ws), max(lengths), *size, dtype=torch.uint8, device=latent.device)
        for index, out in frames.items():
            block[index // ws, : out.shape[0]] = out
        group = get_ulysses_parallel_group()
        blocks = [torch.empty_like(block) for _ in range(ws)] if parallel.is_main() else None
        dist.gather(block, blocks, dst=dist.get_global_rank(group, ws - 1), group=group)
        if blocks is None:
            return None
        frames = {i: blocks[i % ws][i // ws, :n] for i, n in enumerate(lengths)}
    length = 1 + C.VAE_STRIDE[0] * (latent.shape[1] - 1)
    video = torch.cat([frames[i] for i in sorted(frames)])[:length]
    return torch.cat([video] + [video[-1:]] * tail).cpu().numpy()


class Magi2BasePipeline:
    """The transformer on every rank; ``text_encoder``, ``load_vae``, ``video_decoder`` (Turbo-VAED) and
    ``audio_decoder`` on the last rank, None on the others. ``load_vae`` returns the Wan2.2 VAE, which only encodes a
    first frame: it is loaded with the first request that has one. With ``parallel_decode`` every rank has the video
    decoder and decodes a share of the clip."""

    def __init__(
        self,
        transformer,
        text_encoder,
        load_vae: Optional[Callable],
        video_decoder,
        audio_decoder,
        device: torch.device,
        parallel_decode: bool = False,
    ) -> None:
        self.transformer, self.text_encoder, self.vae, self._load_vae = transformer, text_encoder, None, load_vae
        self.video_decoder, self.audio_decoder = video_decoder, audio_decoder
        self._execution_device = device
        self.parallel_decode = parallel_decode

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

    def _start(
        self,
        prompt: str,
        image: Optional[Image.Image],
        *,
        height: int,
        width: int,
        num_frames: int,
        fps: float,
        seed: int,
    ) -> tuple[Sequence, dict]:
        """The token sequence of a request and :func:`denoise`'s noise and first frame."""
        device = self._execution_device
        T, A = latent_lengths(num_frames, fps)
        grid = (T, height // C.VAE_STRIDE[1], width // C.VAE_STRIDE[2])
        cond = self._on_main(lambda: self._encode(prompt, image, height, width), share=True)
        seq = Sequence(grid=grid, fps=fps, audio_len=A, text=cond["text"].to(device), device=device)
        return seq, {
            "video": sample_noise((1, C.VIDEO_CHANNELS, *grid), seed=seed, stream="base_video", device=device)[0],
            "audio": sample_noise((1, A, C.AUDIO_CHANNELS), seed=seed, stream="base_audio", device=device)[0],
            "first_frame": None if cond["first_frame"] is None else cond["first_frame"].to(device),
        }

    @torch.no_grad()
    def warm_up(
        self, prompt: str, image: Optional[Image.Image] = None, *, before: Iterable[Callable], **request
    ) -> None:
        """Run the transformer once on a request for every callable in ``before``, which is called first. Nothing is
        decoded."""
        seq, start = self._start(prompt, image, **request)
        for prepare in before:
            prepare()
            denoise(self.transformer, seq, **start, steps=1)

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
        seq, start = self._start(prompt, image, height=height, width=width, num_frames=num_frames, fps=fps, seed=seed)
        video, audio = denoise(self.transformer, seq, **start, steps=num_inference_steps)
        del seq, start
        latent, tail = video.to(torch.bfloat16), tail_frames(fps)
        if self.parallel_decode:
            frames = decode_video(self.video_decoder, latent, tail, distributed=True)
            return self._on_main(lambda: (frames, self.audio_decoder(audio).float().cpu()), share=False)
        return self._on_main(
            lambda: (
                decode_video(self.video_decoder, latent, tail, distributed=False),
                self.audio_decoder(audio).float().cpu(),
            ),
            share=False,
        )
