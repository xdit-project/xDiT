"""MAGI-1 from its upstream inference code (https://github.com/SandAI-org/MAGI-1).

The upstream checkout must be importable as the ``inference`` package (put it on
``PYTHONPATH``). Missing flash-attn and FlashInfer modules are replaced while it imports
(see ``kernels``). Weights come from the Hugging Face repository ``sand-ai/MAGI-1``.

``Magi1Runtime`` loads the model once and generates a video chunk by chunk: each chunk
is 24 frames, and ``chunks`` yields every chunk as soon as it is denoised and decoded.
"""

import gc
import os
import tempfile
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch

from xfuser.model_executor.models.customized.magi1.kernels import stand_in_modules

REPO_ID = "sand-ai/MAGI-1"
# Frames per chunk: chunk_width latents at 4x temporal compression.
FRAMES_PER_CHUNK = 24
# variant -> (upstream config name, checkpoint directory under snapshot/ckpt)
VARIANTS = {
    "4.5B_distill": ("4.5B_distill", "magi/4.5B_distill"),
    "4.5B_base": ("4.5B_base", "magi/4.5B_base"),
    "24B_distill": ("24B_distill", "magi/24B_distill"),
    "24B_base": ("24B_base", "magi/24B_base"),
    "24B_1.1_distill_quant": ("24B_distill_quant", "magi1.1/24B_distill_quant"),
    "24B_1.1_base": ("24B_base", "magi1.1/24B_base"),
}


def _checkout_root() -> Path:
    import importlib.util

    spec = importlib.util.find_spec("inference")
    locations = list(spec.submodule_search_locations or []) if spec is not None else []
    for location in locations:
        root = Path(location).resolve().parent
        if (root / "example").is_dir():
            return root
    raise ImportError("MAGI-1 needs its upstream checkout on PYTHONPATH (the 'inference' package)")


def _import_upstream():
    # The prompt module reads this file at import, by default relative to the working directory.
    os.environ.setdefault("SPECIAL_TOKEN_PATH", str(_checkout_root() / "example" / "assets" / "special_tokens.npz"))
    with stand_in_modules():
        from inference.common import MagiConfig, set_random_seed
        from inference.infra.distributed import dist_init
        from inference.model.dit import get_dit
        from inference.pipeline import prompt_process, video_generate, video_process
    return MagiConfig, set_random_seed, dist_init, get_dit, prompt_process, video_generate, video_process


def _snapshot_dir() -> Path:
    from huggingface_hub import snapshot_download, try_to_load_from_cache

    cached = try_to_load_from_cache(REPO_ID, "ckpt/vae/config.json")
    if isinstance(cached, str):
        return Path(cached).parents[2]
    return Path(snapshot_download(REPO_ID, allow_patterns=["ckpt/vae/*"])).resolve()


def _example_config(variant: str) -> Path:
    config_variant = VARIANTS[variant][0]
    size = config_variant.split("_", 1)[0]
    path = _checkout_root() / "example" / size / f"{config_variant}_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"The MAGI-1 checkout has no config for {variant} at {path}")
    return path


class Magi1Runtime:
    """One loaded MAGI-1 model: text embeddings, optional prefix, and chunked generation."""

    def __init__(self, variant: str, world_size: int, t5_device: str, kv_offload: bool) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"MAGI-1 variant must be one of {VARIANTS}, got {variant!r}")
        (MagiConfig, self._set_seed, dist_init, get_dit, self._prompts, self._generate, self._video) = (
            _import_upstream()
        )
        self.config = MagiConfig.from_json(str(_example_config(variant)))
        snapshot = _snapshot_dir()
        runtime = self.config.runtime_config
        runtime.load = str(snapshot / "ckpt" / VARIANTS[variant][1])
        runtime.t5_pretrained = str(snapshot / "ckpt" / "t5")
        runtime.vae_pretrained = str(snapshot / "ckpt" / "vae")
        # A bare "cuda" would place T5 on device 0 on every rank; name this rank's device.
        runtime.t5_device = f"cuda:{torch.cuda.current_device()}" if t5_device == "cuda" else t5_device
        groups = self.config.model_config.num_query_groups
        if groups % world_size:
            raise ValueError(
                f"MAGI-1 {variant} has {groups} key/value heads; the context parallel size {world_size} must divide them"
            )
        engine = self.config.engine_config
        engine.cp_size = world_size
        engine.cp_strategy = "cp_ulysses"
        engine.pp_size = 1
        engine.kv_offload = kv_offload
        dist_init(self.config)
        self.dit = get_dit(self.config)
        self._default_window = runtime.window_size
        self.defaults = {
            "num_frames": runtime.num_frames,
            "height": runtime.video_size_h,
            "width": runtime.video_size_w,
            "num_steps": runtime.num_steps,
            "seed": runtime.seed,
        }

    @property
    def fps(self) -> int:
        return self.config.runtime_config.fps

    def _configure(self, num_frames: int, height: int, width: int, num_steps: int) -> None:
        runtime = self.config.runtime_config
        runtime.num_frames = num_frames
        runtime.video_size_h = height
        runtime.video_size_w = width
        runtime.num_steps = num_steps

    def _prefix_from_image(self, image) -> torch.Tensor:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "image.png")
            image.save(path)
            return self._video.process_image(path, self.config)

    def _prefix_from_video(self, frames: np.ndarray) -> torch.Tensor:
        from xfuser.core.utils.video_utils import encode_video

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "prefix.mp4")
            encode_video(frames, fps=self.fps, output_path=path)
            return self._video.process_prefix_video(path, self.config)

    def start(
        self,
        prompt: str,
        num_frames: int,
        height: int,
        width: int,
        num_steps: int,
        seed: int,
        image=None,
        prefix_frames: Optional[np.ndarray] = None,
        window_size: Optional[int] = None,
    ) -> "Magi1Stream":
        """Prepare a generation: text embeddings, the optional prefix and the sampler state.

        ``window_size`` is the number of chunks denoised at the same time (1 to 4); None
        uses the checkpoint config.
        """
        self._configure(num_frames, height, width, num_steps)
        self.config.runtime_config.window_size = window_size or self._default_window
        self._set_seed(seed)
        prefix = None
        if image is not None:
            prefix = self._prefix_from_image(image)
        elif prefix_frames is not None:
            prefix = self._prefix_from_video(prefix_frames)
        caption_embs, emb_masks = self._prompts.get_txt_embeddings(prompt, self.config)
        device = f"cuda:{torch.cuda.current_device()}"
        inputs = self._generate.extract_feature_for_inference(self.dit, prefix, caption_embs, emb_masks)
        transport = self._generate.SampleTransport(model=self.dit, transport_inputs=[inputs], device=device)
        clean_chunks = 0 if prefix is None else prefix.size(2) // self.config.runtime_config.chunk_width
        return Magi1Stream(self, inputs, transport, clean_chunks)

    def chunks(self, *args, **kwargs) -> Iterator[np.ndarray]:
        """Yield the video chunk by chunk, each as ``uint8 [frames, H, W, 3]`` (see ``start``)."""
        return iter(self.start(*args, **kwargs))

    def _decode(self, latent_chunks) -> Iterator[np.ndarray]:
        try:
            for _, _, latent in latent_chunks:
                frames = self._video.post_chunk_process(latent, self.config)  # uint8 [T, C, H, W]
                yield frames.permute(0, 2, 3, 1).cpu().numpy()
        finally:
            gc.collect()
            torch.cuda.empty_cache()


class Magi1Stream:
    """One generation in progress: its chunks in order, and steering by prompt.

    Every chunk has its own text condition. ``set_prompt`` replaces it for every chunk
    that has not been returned yet. Chunks that are already partly denoised use the new
    prompt for their remaining steps, so the change takes effect gradually over the
    chunks in flight (the window), and fully from the first chunk that starts after it.
    """

    def __init__(self, runtime: Magi1Runtime, inputs, transport, clean_chunks: int) -> None:
        self._runtime = runtime
        self._inputs = inputs
        self._clean_chunks = clean_chunks
        self._chunks = runtime._decode(transport.walk())
        self.returned = 0
        self.total = inputs.chunk_num - clean_chunks

    def __iter__(self) -> Iterator[np.ndarray]:
        return self

    def __next__(self) -> np.ndarray:
        frames = next(self._chunks)
        self.returned += 1
        return frames

    def set_prompt(self, prompt: str) -> None:
        """Condition every chunk not yet returned on ``prompt``."""
        runtime = self._runtime
        caption_embs, emb_masks = runtime._prompts.get_txt_embeddings(prompt, runtime.config)
        null_caption = runtime.dit.y_embedder.null_caption_embedding.unsqueeze(0)
        # The same per-chunk processing as the first prompt, special tokens included.
        caption_embs, emb_masks = runtime._generate._process_txt_embeddings(
            caption_embs, emb_masks, null_caption, self._inputs.chunk_num, self._clean_chunks
        )
        first = self._clean_chunks + self.returned
        # Row 0 is the text condition; row 1 is the null condition for guidance.
        self._inputs.y[0, first:] = caption_embs[0, first:].to(self._inputs.y.dtype)
        self._inputs.emb_masks[0, first:] = emb_masks[0, first:].to(self._inputs.emb_masks.dtype)

    def close(self) -> None:
        self._chunks.close()
