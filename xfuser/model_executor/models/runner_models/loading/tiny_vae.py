"""Tiny AutoEncoders adapted from these MIT-licensed sources.

* madebyollin/taesd at fdbae2df989db95761f482efb8977e1182fb68d2
  Copyright (c) 2023 Ollin Boer Bohan
* madebyollin/taehv at 9055eee0391548d1787938d040a161cbe396bf98
  Copyright (c) 2025 Ollin Boer Bohan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import torch
from diffusers import AutoencoderTiny, ConfigMixin, ModelMixin
from diffusers.models.autoencoders.vae import DecoderOutput
from diffusers.utils import BaseOutput
from diffusers.utils.accelerate_utils import apply_forward_hook
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

_TAEHV_REVISION = "9055eee0391548d1787938d040a161cbe396bf98"
_HF_REVISIONS = {
    "taef1": "b1b2d00e9e440cfbf3dedb34266864da86016ceb",
    "taesd3": "d58dcaccd2b36fcb7a6b9e93c1cc507acab5a778",
    "taef2": "bd244ebfe4398c84fbf312a2f1c868c676b500e3",
    "taeqi2_1": "5d62f11fee0068b4df7bd699ddab685e32174010",
}
_NATIVE_CONFIG = {
    "latent_channels": 16,
    "scaling_factor": 1.0,
    "shift_factor": 0.0,
    "force_upcast": False,
}
_CHECKPOINTS = {
    "taef1": {
        "standard": (
            "diffusion_pytorch_model.safetensors",
            "47a6c2bff850da04b267cab70fe3553fef57255eb9a8e76852baa0a87850e54d",
        ),
    },
    "taesd3": {
        "standard": (
            "diffusion_pytorch_model.safetensors",
            "6f79c1397cb9ce1dac363722dbe70147aee0ccca75e28338f8482fe515891399",
        ),
    },
    "taef2": {
        "standard": ("taef2.safetensors", "701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a"),
    },
    "taeqi2_1": {
        "standard": ("taeqi2_1.safetensors", "6578b31cc5e336233a2c842eba61b56425bbcac97c7088705f7c7db93291887e"),
        "tinier": ("taeqi2_1_tinier.safetensors", "5798911cadf744ac9a80117457d0044f4897ca69d053464ccf333f742e9012d6"),
    },
    "taeh3": {
        "standard": ("taeh3.safetensors", "4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13"),
    },
    "taehv": {
        "standard": ("taehv.safetensors", "032ad4ddc689513287ce02fcc099b5278592526ed1eac0324a7fab94bb690ed9"),
    },
    "taehv1_5": {
        "standard": ("taehv1_5.safetensors", "b52e245bb86c62e159f50338e2e8f422d4b6f98b467164939c1c031c7d61352e"),
        "super": ("taehv1_5_super.safetensors", "55eeefa766ea8ab26fd929ce59dc6ba908451c548880c2c63b7c498474acf294"),
    },
    "taew2_1": {
        "standard": ("taew2_1.safetensors", "04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f"),
    },
    "taew2_2": {
        "standard": ("taew2_2.safetensors", "b84609b2a133d48434bd9636bfcb44bf05168dc436e2d3cecf26256faa1f5325"),
        "super": ("taew2_2_super.safetensors", "06503c1f388993e5314e2d1c7ab1276af57b4adab2f467196ceff100d3a216c4"),
    },
}


def resolve_tiny_vae_variant(codec: str, variant: str | None) -> str:
    variants = _CHECKPOINTS.get(codec)
    if variants is None:
        raise ValueError(f"Unknown Tiny VAE codec {codec!r}.")
    if variant is None:
        return "super" if "super" in variants else "standard"
    if variant not in variants:
        raise ValueError(f"Invalid --tiny_vae_variant {variant!r} for {codec}. Choose from {', '.join(variants)}.")
    return variant


def _verify_sha256(path: Path, expected: str) -> None:
    with path.open("rb") as checkpoint:
        actual = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Tiny VAE SHA-256 mismatch for {path}: expected {expected}, got {actual}.")


def _offline() -> bool:
    return any(
        os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def _download_video_checkpoint(filename: str, digest: str) -> Path:
    import fcntl

    cache_root = Path(os.environ.get("HF_HOME") or "~/.cache/huggingface").expanduser()
    target = cache_root / "tiny_vae" / filename
    if target.exists():
        _verify_sha256(target, digest)
        return target
    if _offline():
        raise FileNotFoundError(f"Tiny VAE checkpoint {target} is not cached and offline mode is enabled.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(target.suffix + ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            _verify_sha256(target, digest)
            return target

        url = f"https://raw.githubusercontent.com/madebyollin/taehv/{_TAEHV_REVISION}/safetensors/{filename}"
        with NamedTemporaryFile(dir=target.parent, prefix=f"{filename}.", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            try:
                with urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, output)
                output.close()
                _verify_sha256(temporary, digest)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        return target


def _checkpoint(codec: str, variant: str) -> Path:
    filename, digest = _CHECKPOINTS[codec][variant]
    if codec in _HF_REVISIONS:
        repo_id = f"madebyollin/{codec}"
        revision = _HF_REVISIONS[codec]
        try:
            path = Path(hf_hub_download(repo_id, filename, revision=revision, local_files_only=True))
        except LocalEntryNotFoundError:
            if _offline():
                raise
            path = Path(hf_hub_download(repo_id, filename, revision=revision))
        _verify_sha256(path, digest)
        return path
    return _download_video_checkpoint(filename, digest)


def _conv(in_channels: int, out_channels: int, *, stride: int = 1, bias: bool = True) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=bias)


def _rgb_sample(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0, 1).mul(2).sub(1)


class _ClampedDecoder(nn.Module):
    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x).clamp(-1, 1)


class _Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class _ImageBlock(nn.Module):
    def __init__(self, channels: int = 64, *, use_midblock_gn: bool = False):
        super().__init__()
        self.conv = nn.Sequential(
            _conv(channels, channels), nn.ReLU(), _conv(channels, channels), nn.ReLU(), _conv(channels, channels)
        )
        self.pool = None
        if use_midblock_gn:
            self.pool = nn.Sequential(
                nn.Conv2d(channels, 4 * channels, 1, bias=False),
                nn.GroupNorm(4, 4 * channels),
                nn.ReLU(),
                nn.Conv2d(4 * channels, channels, 1, bias=False),
            )

    def forward(self, x):
        if self.pool is not None:
            x = x + self.pool(x)
        return F.relu(self.conv(x) + x)


class _SuperImageBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 7, padding=3, groups=channels, bias=False),
            nn.Conv2d(channels, 2 * channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * channels, channels, 1, bias=False),
        )

    def forward(self, x):
        return self.conv(x) + x


class _ImageEncoder(nn.Sequential):
    def __init__(self):
        layers = [_conv(3, 64), _ImageBlock()]
        for stage in range(3):
            layers.append(_conv(64, 64, stride=2, bias=False))
            layers.extend(_ImageBlock(use_midblock_gn=stage == 2) for _ in range(3))
        super().__init__(*layers, _conv(64, 32))


class _F16ImageEncoder(nn.Sequential):
    def __init__(self, variant: str):
        lowres_block = _SuperImageBlock if variant == "tinier" else _ImageBlock
        layers = [nn.PixelUnshuffle(2), _conv(16, 64), nn.ReLU(inplace=True), _ImageBlock()]
        for in_channels, out_channels, block in (
            (64, 64, _ImageBlock),
            (64, 128, lowres_block),
            (128, 256, lowres_block),
        ):
            layers.append(_conv(in_channels, out_channels, stride=2, bias=False))
            layers.extend(block(out_channels) for _ in range(3))
        super().__init__(*layers, _conv(256, 64))

    def forward(self, x):
        x = x.squeeze(2)
        if x.shape[1] == 3:
            x = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
        return super().forward(x).unsqueeze(2)


class _ImageDecoder(nn.Sequential):
    def __init__(self):
        layers = [_Clamp(), _conv(32, 64), nn.ReLU()]
        for stage in range(3):
            layers.extend(_ImageBlock(use_midblock_gn=stage == 0) for _ in range(3))
            layers.extend((nn.Upsample(scale_factor=2), _conv(64, 64, bias=False)))
        layers.extend((_ImageBlock(), _conv(64, 3)))
        super().__init__(*layers)

    def forward(self, z):
        return _rgb_sample(super().forward(z))


class _Qwen21Decoder(nn.Sequential):
    def __init__(self, variant: str):
        lowres_block = _SuperImageBlock if variant == "tinier" else _ImageBlock
        layers = [_Clamp(), _conv(64, 256), nn.ReLU()]
        for channels, next_channels, block in (
            (256, 128, lowres_block),
            (128, 64, lowres_block),
            (64, 64, _ImageBlock),
        ):
            layers.extend(block(channels) for _ in range(3))
            layers.extend((nn.Upsample(scale_factor=2), _conv(channels, next_channels, bias=False)))
        layers.extend((_ImageBlock(), _conv(64, 16), nn.PixelShuffle(2)))
        super().__init__(*layers)

    def forward(self, z):
        # Qwen-Image 2.1 uses a singleton time axis and straight-alpha RGBA.
        return _rgb_sample(super().forward(z.squeeze(2))).unsqueeze(2)


class _MemBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            _conv(2 * channels, channels),
            nn.ReLU(inplace=True),
            _conv(channels, channels),
            nn.ReLU(inplace=True),
            _conv(channels, channels),
        )

    def forward(self, x, past):
        return F.relu(self.conv(torch.cat((x, past), dim=1)) + x)


class _SuperMemBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2 * channels, 2 * channels, 7, padding=3, groups=2 * channels, bias=False),
            nn.Conv2d(2 * channels, 4 * channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(4 * channels, channels, 1, bias=False),
        )

    def forward(self, x, past):
        return self.conv(torch.cat((x, past), dim=1)) + x


_MEMBLOCKS = (_MemBlock, _SuperMemBlock)


class _TPool(nn.Module):
    def __init__(self, channels: int, stride: int):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(channels * stride, channels, 1, bias=False)

    def forward(self, x):
        _, channels, height, width = x.shape
        return self.conv(x.reshape(-1, channels * self.stride, height, width))


class _TGrow(nn.Module):
    def __init__(self, channels: int, stride: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * stride, 1, bias=False)

    def forward(self, x):
        return self.conv(x).reshape(-1, *x.shape[1:])


def _apply_memblocks_parallel(layers: nn.Sequential, z: torch.Tensor) -> torch.Tensor:
    batch_size = z.shape[0]
    x = z.flatten(0, 1)
    for layer in layers:
        if isinstance(layer, _MEMBLOCKS):
            frames = x.reshape(batch_size, -1, *x.shape[1:])
            past = torch.cat((torch.zeros_like(frames[:, :1]), frames[:, :-1]), dim=1)
            x = layer(x, past.reshape_as(x))
        else:
            x = layer(x)
    return x.reshape(batch_size, -1, *x.shape[1:])


class _VideoEncoder(nn.Sequential):
    def __init__(self, latent_channels: int, patch_size: int, *, is_h3: bool = False):
        layers = [_conv(3 * patch_size**2, 64), nn.ReLU(inplace=True)]
        for stride in (2, 2, 1):
            layers.extend((_TPool(64, stride), _conv(64, 64, stride=2, bias=False)))
            layers.extend(_MemBlock(64) for _ in range(3))
        super().__init__(*layers, _conv(64, latent_channels))
        self.patch_size = patch_size
        self.is_h3 = is_h3

    def forward(self, x):
        x = x.transpose(1, 2)
        frames = x.shape[1]
        chunk_size = 17 if self.is_h3 else 4
        if pad := (-frames) % chunk_size:
            x = torch.cat((x, x[:, -1:].expand(-1, pad, -1, -1, -1)), dim=1)
        if self.is_h3:
            x = F.pad(x.unflatten(1, (-1, 17)), (0, 0, 0, 0, 0, 0, 3, 0)).flatten(0, 1)
        if self.patch_size > 1:
            x = F.pixel_unshuffle(x, self.patch_size)
        x = _apply_memblocks_parallel(self, x)
        if self.is_h3:
            x = x.reshape(-1, (frames + 16) // 17 * 5, *x.shape[2:])[:, :-3]
            # Diffusers reserves exactly one latent frame for an H3 keyframe.
            if frames == 1:
                x = x[:, :1]
        return x.transpose(1, 2)


class _VideoDecoder(nn.Sequential):
    def __init__(self, latent_channels: int, patch_size: int, super_variant: bool):
        if super_variant:
            widths = (512, 256, 128, 64)
            layers = [nn.Conv2d(latent_channels, widths[0], 1, bias=False)]
        else:
            widths = (256, 128, 64, 64)
            layers = [_Clamp(), _conv(latent_channels, widths[0]), nn.ReLU(inplace=True)]

        for in_channels, out_channels, time_stride in zip(widths[:-1], widths[1:], (1, 2, 2)):
            if super_variant:
                layers.extend(_SuperMemBlock(in_channels) for _ in range(3))
                layers.extend(
                    (
                        _conv(in_channels, out_channels * 4),
                        nn.ReLU(inplace=True),
                        nn.PixelShuffle(2),
                        _TGrow(out_channels, time_stride),
                    )
                )
            else:
                layers.extend(_MemBlock(in_channels) for _ in range(3))
                layers.extend(
                    (
                        nn.Upsample(scale_factor=2),
                        _TGrow(in_channels, time_stride),
                        _conv(in_channels, out_channels, bias=False),
                    )
                )

        if not super_variant:
            layers.append(nn.ReLU(inplace=True))
        layers.append(_conv(widths[-1], 3 * patch_size**2))
        super().__init__(*layers)
        self.patch_size = patch_size

    def forward(self, z):
        decoded = _apply_memblocks_parallel(self, z.transpose(1, 2))
        if self.patch_size > 1:
            decoded = F.pixel_shuffle(decoded, self.patch_size)
        return _rgb_sample(decoded[:, 3:]).transpose(1, 2)


def _h3_pixel_stats(shape):
    # Integer thousandths preserve the constants when the VAE is cast to bf16.
    return torch.tensor([485, 456, 406]).view(shape), torch.tensor([229, 224, 225]).view(shape)


class _H3Decoder(_VideoDecoder):
    def __init__(self):
        super().__init__(latent_channels=24, patch_size=2, super_variant=False)
        mean, std = _h3_pixel_stats((1, 1, 3, 1, 1))
        self.register_buffer("_h3_mean", mean, persistent=False)
        self.register_buffer("_h3_std", std, persistent=False)

    def forward(self, z):
        x = _apply_memblocks_parallel(self, z.to(dtype=self[1].weight.dtype).transpose(1, 2))
        # Each five-token chunk produces 20 frames before its three-frame prefix is removed.
        chunk_frames = 20
        pad = (-x.shape[1]) % chunk_frames
        if pad:
            x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, pad))
        x = x.unflatten(1, (-1, chunk_frames))[:, :, 3:].flatten(1, 2)
        rgb = F.pixel_shuffle(x[:, :-12], self.patch_size).clamp(0, 1)
        # Diffusers applies the forward ImageNet affine before video postprocessing.
        return ((rgb.float() - self._h3_mean.float() / 1000) / (self._h3_std.float() / 1000)).transpose(1, 2)


@dataclass
class _DeterministicLatentDist:
    mean: torch.Tensor

    def mode(self):
        return self.mean

    def sample(self, generator=None):
        return self.mean


@dataclass
class _EncoderOutput(BaseOutput):
    latent_dist: _DeterministicLatentDist

    @property
    def latents(self):
        return self.latent_dist.mean


class _TinyVAE(ModelMixin, ConfigMixin):
    config_name = "config.json"

    def _encoder_pixels(self, x):
        return (x * 0.5 + 0.5).clamp(0, 1)

    @apply_forward_hook
    def encode(self, x, return_dict=True):
        dist = _DeterministicLatentDist(self.encoder(self._encoder_pixels(x).to(dtype=self.dtype)))
        return _EncoderOutput(latent_dist=dist) if return_dict else (dist,)

    @apply_forward_hook
    def decode(self, z, return_dict=True):
        sample = self.decoder(z)
        if return_dict:
            return DecoderOutput(sample=sample)
        return (sample,)


class _PackedBNImageTinyVAE(_TinyVAE):
    def __init__(self):
        super().__init__()
        self.register_to_config(block_out_channels=(128, 256, 512, 512), batch_norm_eps=0.0)
        # TAEF2 consumes normalized latents. FLUX.2 and FLUX.3 read these statistics
        # before unpatchifying latents and passing them to decode.
        self.bn = nn.BatchNorm2d(128, affine=False, eps=0.0)
        self.encoder = _ImageEncoder()
        self.decoder = _ImageDecoder()


class _Qwen21TinyVAE(_TinyVAE):
    def __init__(self, variant: str):
        super().__init__()
        self.register_to_config(
            z_dim=64,
            latents_mean=[0.0] * 64,
            latents_std=[1.0] * 64,
            scale_factor_spatial=16,
            scale_factor_temporal=8,
        )
        self.encoder = _F16ImageEncoder(variant)
        self.decoder = _Qwen21Decoder(variant)


class _MiniMaxH3TinyVAE(_TinyVAE):
    spatial_compression_ratio = 16
    tokens_chunk_size = 5

    def __init__(self):
        super().__init__()
        self.register_to_config(latent_channels=24, clip_length=17, latents_mean=[0.0] * 24, latents_std=[1.0] * 24)
        mean, std = _h3_pixel_stats((1, 3, 1, 1, 1))
        self.register_buffer("_h3_mean", mean, persistent=False)
        self.register_buffer("_h3_std", std, persistent=False)
        self.encoder = _VideoEncoder(24, 2, is_h3=True)
        self.decoder = _H3Decoder()

    def _encoder_pixels(self, x):
        # MiniMax-H3's conditioning blocks send ImageNet-normalized FP32 pixels.
        return (x.float() * (self._h3_std.float() / 1000) + self._h3_mean.float() / 1000).clamp(0, 1)


class _HunyuanTinyVAE(_TinyVAE):
    temporal_compression_ratio = 4

    def __init__(self, latent_channels: int, patch_size: int, spatial_ratio: int, variant: str):
        super().__init__()
        self.spatial_compression_ratio = spatial_ratio
        self.register_to_config(
            latent_channels=latent_channels,
            scaling_factor=1.0,
            spatial_compression_ratio=spatial_ratio,
            temporal_compression_ratio=self.temporal_compression_ratio,
        )
        self.encoder = _VideoEncoder(latent_channels, patch_size)
        self.decoder = _VideoDecoder(latent_channels, patch_size, super_variant=variant == "super")


class _WanTinyVAE(_TinyVAE):
    # This spelling is part of the Diffusers pipeline interface.
    temperal_downsample = (False, True, True)

    def __init__(self, latent_channels: int, patch_size: int, spatial_ratio: int, variant: str):
        super().__init__()
        self.register_to_config(
            z_dim=latent_channels,
            latents_mean=[0.0] * latent_channels,
            latents_std=[1.0] * latent_channels,
            scale_factor_spatial=spatial_ratio,
            scale_factor_temporal=4,
            patch_size=patch_size if patch_size > 1 else None,
        )
        self.encoder = _VideoEncoder(latent_channels, patch_size)
        self.decoder = _VideoDecoder(latent_channels, patch_size, super_variant=variant == "super")


_VIDEO_CODECS = {
    "taehv": (_HunyuanTinyVAE, 16, 1, 8),
    "taehv1_5": (_HunyuanTinyVAE, 32, 2, 16),
    "taew2_1": (_WanTinyVAE, 16, 1, 8),
    "taew2_2": (_WanTinyVAE, 48, 2, 16),
}


def _load_adapter_weights(vae: _TinyVAE, state: dict[str, torch.Tensor], codec: str) -> None:
    weights = {"encoder": {}, "decoder": {}}
    for key, value in state.items():
        component, _, suffix = key.partition(".")
        if component not in weights:
            raise ValueError(f"Unexpected {codec.upper()} checkpoint key {key!r}.")
        if codec in ("taef2", "taeqi2_1"):
            match = re.fullmatch(r"layers\.(0|[1-9][0-9]*)\.(.+)", suffix)
            if match is None:
                raise ValueError(f"Unexpected {codec.upper()} {component} key {key!r}.")
            index, name = match.groups()
            suffix = f"{int(index) + (component == 'decoder')}.{name}"
        weights[component][suffix] = value
    for component, tensors in weights.items():
        getattr(vae, component).load_state_dict(tensors, strict=True)


def build_tiny_vae(
    codec: str,
    *,
    variant: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> ModelMixin:
    """Load a Tiny VAE on CPU with verified, pinned weights."""
    variant = resolve_tiny_vae_variant(codec, variant)
    path = _checkpoint(codec, variant)
    state = load_file(path, device="cpu")
    try:
        with torch.device("cpu"):
            if codec in _VIDEO_CODECS:
                adapter, channels, patch_size, spatial_ratio = _VIDEO_CODECS[codec]
                vae = adapter(channels, patch_size, spatial_ratio, variant)
            elif codec == "taef2":
                vae = _PackedBNImageTinyVAE()
            elif codec == "taeqi2_1":
                vae = _Qwen21TinyVAE(variant)
            elif codec == "taeh3":
                vae = _MiniMaxH3TinyVAE()
            else:
                vae = AutoencoderTiny(**_NATIVE_CONFIG)
        if isinstance(vae, AutoencoderTiny):
            vae.load_state_dict(state, strict=True)
            vae.decoder = _ClampedDecoder(vae.decoder)
        else:
            _load_adapter_weights(vae, state, codec)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Incompatible Tiny VAE checkpoint {path} for {codec} variant {variant!r}: {error}") from error
    return vae.to(dtype=dtype).eval().requires_grad_(False)
