"""Typed (v2) interface of MiniMax-H3: one audiovisual clip per request, or an extend stream.

MiniMax-H3 generates a whole clip with audio in one pass. It can anchor the clip on a
first and/or a last keyframe. An extend stream chains clips: every step generates the next
clip from the last frame of the previous one, optionally with a new prompt. Each clip
sees only that one frame of the past, so motion and detail can change at the joins, and
the audio of each clip is generated without the audio before it.
"""

from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from xfuser.interface.contract import ModelInterface, OutputSpec
from xfuser.interface.fields import ImageInput
from xfuser.interface.outputs import AudioOutput, ModelOutput, VideoOutput
from xfuser.interface.request import Request, seed_field
from xfuser.model_executor.models.runner_models.interface_model import TypedDiffusionModel


# MiniMax-H3 generates 5 to 15 seconds at 24 fps.
MIN_FRAMES, MAX_FRAMES = 120, 360


class MiniMaxH3Options(BaseModel):
    """Deployment settings of MiniMax-H3."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow: Optional[Literal["t2va", "keyframes"]] = Field(
        None,
        description="Transformer partition to load: t2va (text only) or keyframes (first and/or last frame, and "
        "extend streams). None uses keyframes where the model has it.",
    )


class _ClipFields(Request):
    prompt: str = Field(description="Text prompt for the clip, including what should be heard.")
    height: Optional[int] = Field(None, gt=0, description="Height in pixels, a multiple of 32. None uses the default.")
    width: Optional[int] = Field(None, gt=0, description="Width in pixels, a multiple of 32. None uses the default.")
    num_frames: Optional[int] = Field(
        None,
        ge=MIN_FRAMES,
        le=MAX_FRAMES,
        description="Frames per clip, 120 to 360 (5 to 15 s at 24 fps). None uses the default (124).",
    )
    num_inference_steps: Optional[int] = Field(None, gt=0, description="Denoising steps. None uses the default.")
    seed: Optional[int] = seed_field()


class MiniMaxH3Generate(_ClipFields):
    """One clip with audio, from text, optionally anchored on a first and/or a last frame."""

    image: Optional[ImageInput] = Field(None, description="First frame (keyframes workflow).")
    last_image: Optional[ImageInput] = Field(None, description="Last frame (keyframes workflow).")


class MiniMaxH3Extend(_ClipFields):
    """Open an extend stream: each step generates the next clip from the last frame of the one before."""

    image: Optional[ImageInput] = Field(
        None, description="First frame of the stream. Required with the keyframes workflow."
    )
    clips: Optional[int] = Field(
        None, ge=1, description="Clips in the stream. None continues until the session closes."
    )


class MiniMaxH3Next(Request):
    """Generate the next clip of the stream, optionally with a new prompt."""

    prompt: Optional[str] = Field(None, description="Prompt for this and later clips. None keeps the prompt.")


class MiniMaxH3StreamState:
    def __init__(self, options: MiniMaxH3Extend, seed: int) -> None:
        self.options = options
        self.prompt = options.prompt
        self.frame = options.image.pil() if options.image is not None else None
        self.seed = seed
        self.clips = 0


MINIMAX_H3_INTERFACE = ModelInterface(
    summary="Audiovisual generation: video with sound from text and optional first/last frames; extend streams.",
    request_type=MiniMaxH3Generate,
    outputs=(
        OutputSpec("video", VideoOutput, "Generated video (one clip, or the next clip of a stream)."),
        OutputSpec("audio", AudioOutput, "Generated sound of the same clip."),
    ),
    session_type=MiniMaxH3Extend,
    step_type=MiniMaxH3Next,
)


class MiniMaxH3TypedModel(TypedDiffusionModel):
    """The v2 interface of the MiniMax-H3 runners."""

    interface = MINIMAX_H3_INTERFACE
    options_type = MiniMaxH3Options

    def __init__(self, config, options: Optional[dict] = None) -> None:
        parsed = self.options_type.model_validate(options or {})
        workflow = parsed.workflow or ("keyframes" if "i2va" in self.settings.valid_tasks else "t2va")
        # Only a v2 deployment passes options; the flag path keeps its --task.
        if options is not None:
            # The task decides which transformer partition loads: t2va, or fl2va for keyframes.
            config.task = "t2va" if workflow == "t2va" else "i2va"
        super().__init__(config, options)
        self.workflow = workflow

    def _clip(self, fields: _ClipFields, prompt: str, seed: int, image=None, last_image=None):
        args = self._initial_args()
        for name in ("height", "width", "num_frames", "num_inference_steps"):
            value = getattr(fields, name)
            args[name] = value
        args["prompt"] = prompt
        args["seed"] = seed
        images = [frame for frame in (image, last_image) if frame is not None]
        if images and self.workflow == "t2va":
            raise ValueError("Keyframes need the keyframes workflow (model_options.workflow)")
        if not images and self.workflow == "keyframes":
            raise ValueError("The keyframes workflow needs a first or a last frame")
        args["input_images"] = images
        args["task"] = "t2va" if not images else ("fl2va" if len(images) == 2 else ("i2va" if image else "l2va"))
        args = self.preprocess_args(args)
        self.prepare_run(args)
        return self._run_pipe(args).to_model_output(fps=self.settings.fps)

    def infer(self, request: MiniMaxH3Generate) -> ModelOutput:
        seed = self.config.seed if request.seed is None else request.seed
        image = request.image.pil() if request.image is not None else None
        last_image = request.last_image.pil() if request.last_image is not None else None
        return self._clip(request, request.prompt, seed, image=image, last_image=last_image)

    def open_session(self, options: MiniMaxH3Extend) -> MiniMaxH3StreamState:
        if self.workflow == "keyframes" and options.image is None:
            raise ValueError("image: an extend stream with the keyframes workflow starts from a first frame")
        if self.workflow == "t2va":
            raise ValueError("Extend streams need the keyframes workflow (model_options.workflow)")
        return MiniMaxH3StreamState(options, self.config.seed if options.seed is None else options.seed)

    def step(self, state: MiniMaxH3StreamState, request: MiniMaxH3Next) -> ModelOutput:
        from PIL import Image

        options = state.options
        if options.clips is not None and state.clips >= options.clips:
            raise ValueError(f"The stream has ended after {options.clips} clips")
        if request.prompt is not None:
            state.prompt = request.prompt
        output = self._clip(options, state.prompt, state.seed + state.clips, image=state.frame)
        video = output.get("video")
        audio = output.get("audio")
        frames = np.asarray(video.frames)
        samples = np.asarray(audio.samples) if audio is not None else None
        if state.clips > 0:
            # The clip starts with the frame it continues from, which the stream already has.
            frames = frames[1:]
            if samples is not None:
                drop = int(round(audio.sample_rate / video.fps))
                samples = samples[..., drop:]
        state.frame = Image.fromarray(frames[-1])
        state.clips += 1
        items = [VideoOutput("video", frames, fps=video.fps)]
        if samples is not None:
            items.append(AudioOutput("audio", samples, audio.sample_rate))
        last = options.clips is not None and state.clips == options.clips
        return ModelOutput(
            items=items,
            metadata={"clip": state.clips - 1, "clips": options.clips, "last": last, "prompt": state.prompt},
        )

    @classmethod
    def example_request(cls, directory: Path) -> Any:
        """A short keyframe clip and a two-clip extend stream on a synthetic first frame."""
        from PIL import Image

        rng = np.random.default_rng(0)
        frame = directory / "first_frame.png"
        Image.fromarray(rng.integers(0, 256, size=(384, 640, 3), dtype=np.uint8)).save(frame)
        common = {
            "prompt": "A small boat drifts on a calm lake at sunrise; water laps softly against the hull.",
            "height": 384,
            "width": 640,
            "num_frames": 124,
            "num_inference_steps": 4,
            "seed": 0,
            "image": frame.name,
        }
        return [common, {"session": {**common, "clips": 2}, "steps": [{}, {"prompt": common["prompt"]}]}]
