"""MAGI-1: chunk-wise autoregressive video generation, one-shot or streamed chunk by chunk.

MAGI-1 generates a video in chunks of 24 frames. Each chunk attends to the chunks before
it, and up to four chunks are denoised at the same time at different noise levels.

- A request generates the whole video and returns it.
- A session streams it: opening the session prepares the text, the optional first frame
  or prefix video, and the sampler; each step then returns the next finished chunk.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from xfuser.interface.contract import ModelInterface, OutputSpec
from xfuser.interface.fields import ImageInput, VideoInput
from xfuser.interface.outputs import ModelOutput, VideoOutput
from xfuser.interface.request import Request, seed_field
from xfuser.model_executor.models.runner_models.base_model import (
    ModelCapabilities,
    ModelSettings,
    register_model,
)
from xfuser.model_executor.models.runner_models.interface_model import xFuserInterfaceModel

FRAMES_PER_CHUNK = 24
# Steps run in stages over a window of four chunks.
WINDOW = 4
SIZE_MULTIPLE = 16


class Magi1Options(BaseModel):
    """Deployment settings of MAGI-1."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    variant: Literal[
        "4.5B_distill",
        "4.5B_base",
        "24B_distill",
        "24B_base",
        "24B_1.1_distill_quant",
        "24B_1.1_base",
    ] = Field(
        "4.5B_distill",
        description="MAGI-1 checkpoint under ckpt/magi; the 24B_1.1 variants use ckpt/magi1.1 of sand-ai/MAGI-1.",
    )
    t5_device: Literal["cuda", "cpu"] = Field("cuda", description="Device of the T5 text encoder.")
    kv_offload: bool = Field(True, description="Keep the key/value cache of finished chunks in CPU memory.")


class Magi11Options(Magi1Options):
    """Deployment settings of MAGI-1.1."""

    variant: Literal["24B_1.1_distill_quant", "24B_1.1_base"] = Field(
        "24B_1.1_distill_quant",
        description="MAGI-1.1 checkpoint under ckpt/magi1.1 of sand-ai/MAGI-1.",
    )


class Magi1Request(Request):
    """Generate a video from text, from a first frame, or as a continuation of a prefix video."""

    prompt: str = Field(description="Text prompt.")
    image: Optional[ImageInput] = Field(None, description="First frame (image to video).")
    prefix_video: Optional[VideoInput] = Field(
        None, description="Video to continue (video to video); its first 32 frames condition the generation."
    )
    num_frames: Optional[int] = Field(
        None, gt=0, description="Frames to generate, a multiple of 24. None uses the checkpoint config."
    )
    height: Optional[int] = Field(None, gt=0, description="Height in pixels, a multiple of 16. None uses the config.")
    width: Optional[int] = Field(None, gt=0, description="Width in pixels, a multiple of 16. None uses the config.")
    num_inference_steps: Optional[int] = Field(
        None, gt=0, description="Denoising steps per chunk, a multiple of 4. None uses the checkpoint config."
    )
    seed: Optional[int] = seed_field()

    @model_validator(mode="after")
    def _check(self) -> "Magi1Request":
        if self.image is not None and self.prefix_video is not None:
            raise ValueError("Give image or prefix_video, not both")
        if self.num_frames is not None and self.num_frames % FRAMES_PER_CHUNK:
            raise ValueError(f"num_frames: must be a multiple of {FRAMES_PER_CHUNK}, got {self.num_frames}")
        for name in ("height", "width"):
            value = getattr(self, name)
            if value is not None and value % SIZE_MULTIPLE:
                raise ValueError(f"{name}: must be a multiple of {SIZE_MULTIPLE}, got {value}")
        if self.num_inference_steps is not None and self.num_inference_steps % WINDOW:
            raise ValueError(f"num_inference_steps: must be a multiple of {WINDOW}, got {self.num_inference_steps}")
        return self


class Magi1Stream(Magi1Request):
    """Open a stream: the request fields and the window; each step then returns the next chunk."""

    window_size: Optional[int] = Field(
        None,
        ge=1,
        le=WINDOW,
        description="Chunks denoised at the same time (1 to 4); it must divide the steps. A smaller window "
        "makes a new prompt take effect sooner and generates more slowly. None uses the checkpoint config (4).",
    )


class Magi1Next(Request):
    """Return the next finished chunk of the stream, optionally steering it with a new prompt.

    A new prompt applies to every chunk not yet returned: the chunks already in progress
    use it for their remaining steps, so the video changes gradually over the next
    window of chunks while the scene continues.
    """

    prompt: Optional[str] = Field(
        None, description="New prompt for the chunks not yet returned. None keeps the prompt."
    )


class Magi1StreamState:
    """The stream of one session and the prompt in effect."""

    def __init__(self, stream, total: int, prompt: str) -> None:
        self.stream = stream
        self.total = total
        self.prompt = prompt
        self.prompt_changes = []

    def close(self) -> None:
        self.stream.close()


@register_model("sand-ai/MAGI-1")
@register_model("MAGI-1")
class xFuserMagi1Model(xFuserInterfaceModel):
    interface = ModelInterface(
        summary="Chunk-wise autoregressive video generation (text, image or video to video), one-shot or streamed.",
        request_type=Magi1Request,
        outputs=(
            OutputSpec(
                "video", VideoOutput, "The generated video (request), or the next 24-frame chunk (session step)."
            ),
        ),
        session_type=Magi1Stream,
        step_type=Magi1Next,
    )
    options_type = Magi1Options
    # parallel.ulysses_degree sets the upstream context parallel size: MAGI-1 splits the
    # sequence over the ranks and exchanges heads with all-to-all (its cp_ulysses strategy).
    capabilities = ModelCapabilities(ulysses_degree=True, ring_degree=False, data_parallel_degree=False)
    # Head counts of the 4.5B variants. Every variant has 8 key/value heads, so the context
    # parallel size must divide 8.
    attention_heads = 24
    attention_kv_heads = 8
    # Head size of the DiT in every released variant (kv_channels).
    attention_head_dims = frozenset({128})
    settings = ModelSettings(model_name="sand-ai/MAGI-1", output_name="magi1")

    def _load_model(self):
        from xfuser.model_executor.models.customized.magi1 import Magi1Runtime

        return Magi1Runtime(
            self.options.variant,
            world_size=torch.distributed.get_world_size(),
            t5_device=self.options.t5_device,
            kv_offload=self.options.kv_offload,
        )

    def _post_load(self) -> None:
        from xfuser.core.distributed import get_runtime_state
        from xfuser.core.utils.runner_utils import log
        from xfuser.model_executor.layers.usp import attention
        from xfuser.model_executor.models.customized.magi1 import kernels

        # MAGI-1 runs its own context parallelism around attention, so each call here is
        # local: it uses xDiT's selected backend without xDiT's sequence parallelism.
        kernels.set_dense_attention(lambda query, key, value: attention(query, key, value))
        log(f"MAGI-1 attention backend: {get_runtime_state().attention_backend.name}")

    def _start(self, request: Magi1Request, window_size: Optional[int] = None):
        runtime = self.pipe
        defaults = runtime.defaults
        num_frames = request.num_frames or defaults["num_frames"]
        num_steps = request.num_inference_steps or defaults["num_steps"]
        if window_size is not None and num_steps % window_size:
            raise ValueError(f"window_size {window_size} must divide the {num_steps} steps")
        stream = runtime.start(
            prompt=request.prompt,
            num_frames=num_frames,
            height=request.height or defaults["height"],
            width=request.width or defaults["width"],
            num_steps=num_steps,
            seed=defaults["seed"] if request.seed is None else request.seed,
            image=request.image.pil() if request.image is not None else None,
            prefix_frames=request.prefix_video.frames() if request.prefix_video is not None else None,
            window_size=window_size,
        )
        return stream, num_frames // FRAMES_PER_CHUNK

    def infer(self, request: Magi1Request) -> ModelOutput:
        stream, total = self._start(request)
        frames = np.concatenate(list(stream), axis=0)
        return ModelOutput(
            items=[VideoOutput("video", frames, fps=self.pipe.fps)], metadata={"chunks": total, "frames": len(frames)}
        )

    def open_session(self, options: Magi1Stream) -> Magi1StreamState:
        stream, total = self._start(options, window_size=options.window_size)
        return Magi1StreamState(stream, total, options.prompt)

    def step(self, state: Magi1StreamState, request: Magi1Next) -> ModelOutput:
        stream = state.stream
        if stream.returned >= state.total:
            raise ValueError(f"The stream has ended after {state.total} chunks")
        if request.prompt is not None and request.prompt != state.prompt:
            stream.set_prompt(request.prompt)
            state.prompt = request.prompt
            state.prompt_changes.append(stream.returned)
        frames = next(stream)
        return ModelOutput(
            items=[VideoOutput("video", frames, fps=self.pipe.fps)],
            metadata={
                "chunk": stream.returned - 1,
                "chunks": state.total,
                "last": stream.returned == state.total,
                "prompt": state.prompt,
                "prompt_changed_at": list(state.prompt_changes),
            },
        )

    def close_session(self, state: Magi1StreamState) -> None:
        state.close()

    @classmethod
    def example_request(cls, directory: Path) -> Any:
        """A short text-to-video request and a two-chunk stream at a small size."""
        common = {
            "prompt": "A red fox walks across a snowy clearing, fixed camera, daylight.",
            "num_frames": 2 * FRAMES_PER_CHUNK,
            "height": 256,
            "width": 448,
            "num_inference_steps": 8,
            "seed": 0,
        }
        return [common, {"session": common, "steps": [{}, {}]}]


@register_model("sand-ai/MAGI-1.1")
@register_model("MAGI-1.1")
class xFuserMagi11Model(xFuserMagi1Model):
    """MAGI-1.1: the same chunk interface, with the two released 24B checkpoints."""

    options_type = Magi11Options
    # The MAGI-1.1 checkpoints keep the 24B MAGI-1 geometry.
    attention_heads = 48
    settings = replace(xFuserMagi1Model.settings, model_name="sand-ai/MAGI-1.1")
