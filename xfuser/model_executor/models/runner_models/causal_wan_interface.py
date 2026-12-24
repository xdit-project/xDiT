"""Typed (v2) interface of CausalWan: one video per request, or a steerable block stream.

CausalWan generates video autoregressively in blocks of latent frames, each attending
to the blocks before it through key/value caches. A stream returns every block as soon as
it is finished (12 frames for a block of 3 latent frames), and a step can carry a new
prompt for the blocks that follow.
"""

from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import Field

from xfuser.interface.contract import ModelInterface, OutputSpec
from xfuser.interface.fields import ImageInput
from xfuser.interface.outputs import ModelOutput, VideoOutput
from xfuser.interface.request import Request, seed_field
from xfuser.model_executor.models.runner_models.interface_model import TypedDiffusionModel


class CausalWanRequest(Request):
    """One video from a first frame and a prompt."""

    prompt: str = Field(description="Text prompt.")
    image: ImageInput = Field(description="First frame.")
    height: Optional[int] = Field(None, gt=0, description="Height in pixels, a multiple of 16. None uses 512.")
    width: Optional[int] = Field(None, gt=0, description="Width in pixels, a multiple of 16. None uses 512.")
    num_frames: Optional[int] = Field(None, gt=0, description="Frames to generate. None uses 81.")
    seed: Optional[int] = seed_field()


class CausalWanStreamOptions(CausalWanRequest):
    """Open a stream: each step returns the next block of frames."""

    num_frames: Optional[int] = Field(
        81,
        gt=0,
        description="Frames in the stream. None streams until the session closes (experimental: the key/value "
        "caches then evict the oldest frames and keep the first one).",
    )


class CausalWanNext(Request):
    """Return the next block of the stream, optionally steering it with a new prompt."""

    prompt: Optional[str] = Field(None, description="Prompt for the blocks that have not started. None keeps it.")


class CausalWanStreamState:
    def __init__(self, stream, prompt: str) -> None:
        self.stream = stream
        self.prompt = prompt
        self.blocks = 0


CAUSAL_WAN_INTERFACE = ModelInterface(
    summary="Autoregressive image-to-video (Wan 2.2 A14B, DMD): one video, or a stream of blocks steered by prompt.",
    request_type=CausalWanRequest,
    outputs=(OutputSpec("video", VideoOutput, "The video (request), or the next block of frames (stream step)."),),
    session_type=CausalWanStreamOptions,
    step_type=CausalWanNext,
)


class CausalWanTypedModel(TypedDiffusionModel):
    """The v2 interface of the CausalWan runner."""

    interface = CAUSAL_WAN_INTERFACE

    def __init__(self, config, options: Optional[dict] = None) -> None:
        # Only a v2 deployment passes options; the flag path keeps its --task.
        if options is not None:
            config.task = "i2v"
        super().__init__(config, options)

    def _initial_args(self) -> dict:
        from PIL import Image

        args = super()._initial_args()
        # Loading checks the i2v inputs; a blank first frame of the default size stands in.
        defaults = self.default_input_values
        args.setdefault("height", defaults.height)
        args["input_images"] = [Image.new("RGB", (args["width"] or defaults.width, args["height"] or defaults.height))]
        args["task"] = "i2v"
        return args

    def _size(self, request: CausalWanRequest):
        defaults = self.default_input_values
        return request.height or defaults.height, request.width or defaults.width

    def infer(self, request: CausalWanRequest) -> ModelOutput:
        height, width = self._size(request)
        args = self._initial_args()
        args.update(
            prompt=request.prompt,
            height=height,
            width=width,
            num_frames=request.num_frames or self.default_input_values.num_frames,
            seed=self.config.seed if request.seed is None else request.seed,
            input_images=[request.image.pil()],
            task="i2v",
        )
        args = self.preprocess_args(args)
        self.prepare_run(args)
        return self._run_pipe(args).to_model_output(fps=self.settings.fps)

    def _stream_settings(self, open_ended: bool) -> dict:
        settings = dict(
            num_frames_per_block=self._NUM_FRAMES_PER_BLOCK,
            sliding_window_num_frames=self._SLIDING_WINDOW_NUM_FRAMES,
            context_noise=self._CONTEXT_NOISE,
            local_attn_size=self._LOCAL_ATTN_SIZE,
            sink_size=self._SINK_SIZE,
            max_attention_size=self._MAX_ATTENTION_SIZE,
            dmd_denoising_steps=self._DMD_DENOISING_STEPS,
            flow_shift=self._FLOW_SHIFT,
        )
        if open_ended:
            # Evict the oldest frames once the caches are full, and keep the first (image) frame.
            settings.update(local_attn_size=self._SLIDING_WINDOW_NUM_FRAMES, sink_size=1)
        return settings

    def open_session(self, options: CausalWanStreamOptions) -> CausalWanStreamState:
        from xfuser.model_executor.pipelines.causal_wan_stream import CausalWanStream

        height, width = self._size(options)
        seed = self.config.seed if options.seed is None else options.seed
        stream = CausalWanStream(
            self.pipe,
            prompt=options.prompt,
            image=options.image.pil(),
            height=height,
            width=width,
            num_frames=options.num_frames,
            generator=self._make_generator(seed),
            **self._stream_settings(open_ended=options.num_frames is None),
        )
        return CausalWanStreamState(stream, options.prompt)

    def step(self, state: CausalWanStreamState, request: CausalWanNext) -> ModelOutput:
        if state.stream.done:
            raise ValueError(f"The stream has ended after {state.blocks} blocks")
        if request.prompt is not None and request.prompt != state.prompt:
            state.stream.set_prompt(request.prompt)
            state.prompt = request.prompt
        frames = state.stream.next_block()
        state.blocks += 1
        return ModelOutput(
            items=[VideoOutput("video", frames, fps=self.settings.fps)],
            metadata={"block": state.blocks - 1, "last": state.stream.done, "prompt": state.prompt},
        )

    def close_session(self, state: CausalWanStreamState) -> None:
        state.stream.close()

    @classmethod
    def example_request(cls, directory: Path) -> Any:
        """A short video and a short stream on a synthetic first frame."""
        from PIL import Image

        rng = np.random.default_rng(0)
        frame = directory / "first_frame.png"
        Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)).save(frame)
        common = {
            "prompt": "Waves roll onto a sandy beach.",
            "image": frame.name,
            "height": 256,
            "width": 256,
            "num_frames": 21,
            "seed": 0,
        }
        return [common, {"session": common, "steps": [{}, {"prompt": "A storm gathers over the sea."}]}]
