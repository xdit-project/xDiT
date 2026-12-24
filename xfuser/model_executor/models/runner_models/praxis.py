"""Praxis-1 (Runway): the video rollout of praxis-1-oss as a v2 model with sessions.

The model needs the ``praxis`` package of praxis-1-oss (https://github.com/runwayml/praxis-1-oss)
on the Python path. It imports it when it loads, so the model registers without it.
"""

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from xfuser.interface.outputs import ModelOutput, VideoOutput
from xfuser.model_executor.models.runner_models.base_model import ModelCapabilities, ModelSettings, register_model
from xfuser.model_executor.models.runner_models.interface_model import xFuserInterfaceModel
from xfuser.model_executor.models.runner_models.praxis_interface import (
    CHUNK_FRAMES,
    FPS,
    PRAXIS_INTERFACE,
    PraxisNext,
    PraxisOptions,
    PraxisRequest,
    PraxisStream,
)

VAE_FILE = "Wan2.2_VAE.pth"
# praxis.vae and the Triton autotuner read these when praxis is imported.
REPEATABLE_ENV = {"PRAXIS_ROCM_VAE_MIOPEN_FIND": "0", "TRITON_CACHE_AUTOTUNING": "1"}


def frames_digest(frames: np.ndarray) -> str:
    """The first 16 hex digits of the SHA-256 of the frame bytes, as in the chunk logs of praxis-1-oss."""
    return hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest()[:16]


def _resolve(name: str, filename: Optional[str] = None) -> str:
    """A local file or directory, or the Hugging Face cache path of a repo (or of one file in it)."""
    path = Path(name)
    if path.is_file():
        return str(path)
    if path.is_dir():
        return str(path / filename) if filename else str(path)
    from huggingface_hub import hf_hub_download, snapshot_download

    return hf_hub_download(name, filename) if filename else snapshot_download(name)


@dataclasses.dataclass
class PraxisPipe:
    policy: Any  # praxis.model.PraxisPolicy
    vae: Any  # praxis.vae.Autoencoder
    text: Any  # praxis.text_encoder.TextEncoder


@dataclasses.dataclass
class PraxisStreamState:
    """The rollout of one session, the prompt in effect, and the chunks where it changed."""

    rollout: Any  # praxis.eval.autoregressive.rollout.VideoRollout
    prompt: str
    text: Any
    negative: Any
    chunks: Optional[int]
    prompt_changes: List[int] = dataclasses.field(default_factory=list)

    def close(self) -> None:
        self.rollout = None


@register_model("runwayml/praxis-1-base")
@register_model("Praxis-1-Base")
class xFuserPraxisModel(xFuserInterfaceModel):
    """The video rollout of Praxis-1: a whole rollout per request, or one chunk per session step."""

    interface = PRAXIS_INTERFACE
    options_type = PraxisOptions
    capabilities = ModelCapabilities(
        ulysses_degree=False, ring_degree=False, data_parallel_degree=False, use_cfg_parallel=True
    )
    settings = ModelSettings(
        model_name="runwayml/praxis-1-base", output_name="praxis", model_output_type="video", fps=FPS
    )

    def _load_model(self) -> PraxisPipe:
        if self.options.repeatable:
            for key, value in REPEATABLE_ENV.items():
                os.environ.setdefault(key, value)
        from praxis.text_encoder import TextEncoder
        from praxis.vae import Autoencoder

        device = self.device
        policy = self._load_policy(_resolve(self.options.checkpoint), device)
        vae = Autoencoder.from_pretrained(_resolve(self.options.vae_weights, VAE_FILE), device=device)
        text = TextEncoder(_resolve(self.options.text_encoder), device=device)
        return PraxisPipe(policy, vae, text)

    def _load_policy(self, path: str, device):
        import torch
        from praxis.model import PraxisPolicy

        backend = self.options.attention_backend
        if json.loads((Path(path) / "config.json").read_text()).get("embodiment") != "base":
            return PraxisPolicy.from_pretrained(
                path, device=device, decoder_attention_backend=backend, encoder_attention_backend=backend
            )
        from praxis.checkpoint import load_base_config, load_state_dict_from_dir, strict_load
        from praxis.rig import init_head_tensors, single_arm_config

        options = self.options
        config = single_arm_config(
            load_base_config(path),
            tile_height=options.tile_height,
            tile_width=options.tile_width,
            antialias=options.antialias,
        )
        if backend is not None:
            for tower in ("encoder", "decoder"):
                config["backbone"][tower]["attention_backend"] = backend
        weights = load_state_dict_from_dir(path, device=device)
        weights.update({name: tensor.to(device) for name, tensor in init_head_tensors(config).items()})
        with torch.device("meta"):
            policy = PraxisPolicy.from_config(config)
        strict_load(policy, weights, assign=True)
        return policy.eval().requires_grad_(False)

    def _post_load(self) -> None:
        self._default_negative = None
        from xfuser.core.distributed import (
            get_cfg_group,
            get_classifier_free_guidance_world_size,
            model_parallel_is_initialized,
        )

        # The praxis sampler runs both guidance passes in one process unless this is set.
        # Rank 0 of the group runs the unguided pass and rank 1 the guided pass.
        # Unit tests build the model with no process groups, and one GPU never sets the attribute.
        if model_parallel_is_initialized() and get_classifier_free_guidance_world_size() == 2:
            self.pipe.policy._xdit_cfg_group = get_cfg_group().device_group

    def _encode(self, prompt: str):
        return self.pipe.text.encode([prompt])[0]

    def _negative(self, prompt: Optional[str]):
        # A custom negative lives on the session. Only the default is kept on the model.
        if prompt is not None:
            return self._encode(prompt)
        if self._default_negative is None:
            from praxis.eval.autoregressive.rollout import NEGATIVE_PROMPT

            self._default_negative = self._encode(NEGATIVE_PROMPT)
        return self._default_negative

    def _new_rollout(self, first_frame: np.ndarray, seed: int):
        from praxis.eval.autoregressive import rollout as R

        pipe = self.pipe
        frame = R.first_frame_clip(first_frame, pipe.policy.config)
        return R.VideoRollout(
            pipe.policy,
            pipe.vae.encode,
            pipe.vae.decode_unit,
            frame,
            seed=seed,
            max_chunks=self.options.max_chunks,
            settings=R.EVAL_SAMPLER,
        )

    def _seed(self, seed: Optional[int]) -> int:
        if seed is None:
            seed = self.config.seed
        return 0 if seed is None else int(seed)

    def _open(self, request) -> PraxisStreamState:
        # The negative prompt first, as in the praxis-1-oss eval.
        negative = self._negative(request.negative_prompt)
        return PraxisStreamState(
            rollout=self._new_rollout(request.first_frame.numpy(), self._seed(request.seed)),
            prompt=request.prompt,
            text=self._encode(request.prompt),
            negative=negative,
            chunks=request.chunks,
        )

    def infer(self, request: PraxisRequest) -> ModelOutput:
        state = self._open(request)
        digests: List[str] = []
        for _ in range(request.chunks):
            digests.append(frames_digest(state.rollout.step(state.text, state.negative)))
        video = state.rollout.video()
        return ModelOutput(
            items=[VideoOutput("video", video, fps=FPS)],
            metadata={
                "chunks": request.chunks,
                "frames": len(video),
                "chunk_sha256_16": digests,
                "sha256_16": frames_digest(video),
            },
        )

    def open_session(self, options: PraxisStream) -> PraxisStreamState:
        return self._open(options)

    def step(self, state: PraxisStreamState, request: PraxisNext) -> ModelOutput:
        rollout = state.rollout
        chunk = len(rollout.log)
        if state.chunks is not None and chunk >= state.chunks:
            raise ValueError(f"The stream has ended after {state.chunks} chunks")
        if request.prompt is not None and request.prompt != state.prompt:
            state.prompt, state.text = request.prompt, self._encode(request.prompt)
            state.prompt_changes.append(chunk)
        frames = rollout.step(state.text, state.negative)
        # A call reads the last 24 k - 3 frames, k <= max_chunks - 1, and k = max_chunks - 1
        # from 24 (max_chunks - 1) - 3 frames on, so a long session keeps only the window.
        keep = CHUNK_FRAMES * (self.options.max_chunks - 1)
        if len(rollout.frames) > keep:
            rollout.frames = rollout.frames[-keep:]
        return ModelOutput(
            items=[VideoOutput("video", frames, fps=FPS)],
            metadata={
                "chunk": chunk,
                "chunks": state.chunks,
                "last": state.chunks is not None and chunk + 1 == state.chunks,
                "prompt": state.prompt,
                "prompt_changed_at": list(state.prompt_changes),
                "sha256_16": frames_digest(frames),
            },
        )

    def close_session(self, state: PraxisStreamState) -> None:
        state.close()

    @classmethod
    def example_request(cls, directory: Path) -> Any:
        """A short rollout and a two-chunk stream on a random canvas; the video has no meaning."""
        from PIL import Image

        rng = np.random.default_rng(0)
        Image.fromarray(rng.integers(0, 256, size=(224, 832, 3), dtype=np.uint8)).save(directory / "first_frame.png")
        common = {"first_frame": "first_frame.png", "prompt": "pick up the cup", "chunks": 2, "seed": 0}
        return [common, {"session": common, "steps": [{}, {"prompt": "put the cup down"}]}]
