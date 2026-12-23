"""Typed (v2) interface of Cosmos3: generation and the three action tasks.

Tasks, selected by the ``task`` field of a request:

- ``generate``: text to video, or image to video.
- ``policy``: from a first frame, roll out the future video and the actions.
- ``forward_dynamics``: from a first frame and an action chunk, roll out the future video.
- ``inverse_dynamics``: from a video, infer the actions between its frames.

The action tasks pass a ``CosmosActionCondition`` to the diffusers pipeline. Actions are
the model's per-embodiment vectors in model space: the pipeline gives them to the model
as they are (only zero-padded to the model's action width), and returns predictions in
the same space. Row t is the motion from frame t to frame t+1, expressed in the frame-t
coordinates. A pose block is 9 values: translation, then the first two columns of the
rotation matrix. Most embodiments were trained with per-dataset quantile normalization to
[-1, 1]; convert to and from physical units with the statistics of that dataset.
"""

import enum
from pathlib import Path
from typing import Any, List, Literal, Optional, Union

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from xfuser.interface.contract import ModelInterface, OutputSpec
from xfuser.interface.fields import ArrayInput, ImageInput, VideoInput, array_field
from xfuser.interface.outputs import ActionChunkOutput, ModelOutput, VideoOutput
from xfuser.interface.request import Request, seed_field
from xfuser.model_executor.models.runner_models.interface_model import TypedDiffusionModel


class Embodiment(str, enum.Enum):
    """Embodiment domains with a fixed action width."""

    av = "av"
    camera_pose = "camera_pose"
    pusht = "pusht"
    umi = "umi"
    bridge_orig_lerobot = "bridge_orig_lerobot"
    droid_lerobot = "droid_lerobot"
    robomind_franka = "robomind-franka"
    robomind_franka_dual = "robomind-franka-dual"
    robomind_ur = "robomind-ur"
    galbot = "galbot"
    agibotworld = "agibotworld"
    agibot_gear_gripper = "agibot_gear_gripper"
    agibot_gear_gripper_ext = "agibot_gear_gripper_ext"
    fractal = "fractal"
    hand_pose = "hand_pose"


# Action width of each embodiment, as the diffusers pipeline defines it
# (_EMBODIMENT_TO_RAW_ACTION_DIM in pipeline_cosmos3_omni).
ACTION_WIDTH = {
    Embodiment.av: 9,
    Embodiment.camera_pose: 9,
    Embodiment.pusht: 2,
    Embodiment.umi: 10,
    Embodiment.bridge_orig_lerobot: 10,
    Embodiment.droid_lerobot: 10,
    Embodiment.robomind_franka: 10,
    Embodiment.robomind_franka_dual: 20,
    Embodiment.robomind_ur: 10,
    Embodiment.galbot: 30,
    Embodiment.agibotworld: 29,
    Embodiment.agibot_gear_gripper: 29,
    Embodiment.agibot_gear_gripper_ext: 29,
    Embodiment.fractal: 10,
    Embodiment.hand_pose: 57,
}

# A 9D pose block: translation, then the first two columns of the rotation matrix.
_POSE = ("tx", "ty", "tz", "r00", "r10", "r20", "r01", "r11", "r21")


def _prefixed(prefix: str, names) -> List[str]:
    return [f"{prefix}_{name}" for name in names]


def action_dims(embodiment: Embodiment) -> List[str]:
    """Names of the action dimensions of an embodiment."""
    width = ACTION_WIDTH[embodiment]
    if width == 9:
        return list(_POSE)
    if width == 10:
        return list(_POSE) + ["gripper"]
    if embodiment == Embodiment.robomind_franka_dual:
        return _prefixed("left", (*_POSE, "gripper")) + _prefixed("right", (*_POSE, "gripper"))
    if width == 29:
        return (
            _prefixed("ego", _POSE) + _prefixed("right", (*_POSE, "gripper")) + _prefixed("left", (*_POSE, "gripper"))
        )
    if embodiment == Embodiment.hand_pose:
        fingertips = [f"tip{finger}_{axis}" for finger in range(5) for axis in "xyz"]
        return (
            _prefixed("ego", _POSE)
            + _prefixed("right", _POSE)
            + _prefixed("right", fingertips)
            + _prefixed("left", _POSE)
            + _prefixed("left", fingertips)
        )
    return [f"a{index}" for index in range(width)]


class ViewPoint(str, enum.Enum):
    """Camera viewpoint, written into the action caption that the model was trained with."""

    ego_view = "ego_view"
    third_person_view = "third_person_view"
    wrist_view = "wrist_view"
    concat_view = "concat_view"


class Cosmos3Options(BaseModel):
    """Deployment settings of Cosmos3."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    flow_shift: float = Field(10.0, gt=0, description="Shift of the UniPC flow-matching schedule.")


class Cosmos3Generate(Request):
    """Text to video, or image to video when an image is given."""

    task: Literal["generate"] = Field(description="Generation task.")
    prompt: str = Field(description="Text prompt; Cosmos3 works best with a JSON-formatted prompt string.")
    negative_prompt: str = Field("", description="Negative prompt for classifier-free guidance.")
    image: Optional[ImageInput] = Field(None, description="First frame for image to video.")
    height: int = Field(720, gt=0, description="Output height in pixels.")
    width: int = Field(1280, gt=0, description="Output width in pixels.")
    num_frames: int = Field(189, ge=1, description="Frames to generate; with 1, the video has one frame.")
    fps: float = Field(24.0, gt=0, description="Frame rate of the video; the model is also conditioned on it.")
    num_inference_steps: int = Field(35, ge=1, description="Denoising steps.")
    guidance_scale: float = Field(6.0, description="Classifier-free guidance scale.")
    seed: Optional[int] = seed_field()


class _ActionRequest(Request):
    prompt: str = Field(description="Task description, for example 'You are an autonomous vehicle planning system.'")
    embodiment: Embodiment = Field(description="Embodiment domain; it sets the action width and the action weights.")
    chunk_size: int = Field(ge=1, description="Action steps in the chunk; the video has chunk_size + 1 frames.")
    fps: float = Field(gt=0, description="Frame rate of the video and of the actions (one action per frame step).")
    resolution_tier: Literal[256, 480, 704, 720] = Field(
        480, description="Conditioning resolution tier; match it to the input's native resolution."
    )
    view_point: ViewPoint = Field(ViewPoint.ego_view, description="Camera viewpoint of the input.")
    negative_prompt: str = Field("", description="Negative prompt; used only with guidance_scale != 1.")
    num_inference_steps: int = Field(30, ge=1, description="Denoising steps.")
    guidance_scale: float = Field(1.0, description="Classifier-free guidance scale; 1 disables guidance.")
    seed: Optional[int] = seed_field()


class Cosmos3Policy(_ActionRequest):
    """From a first frame, roll out the future video and the actions."""

    task: Literal["policy"] = Field(description="Policy task.")
    image: ImageInput = Field(description="First frame.")


class Cosmos3ForwardDynamics(_ActionRequest):
    """From a first frame and an action chunk, roll out the future video."""

    task: Literal["forward_dynamics"] = Field(description="Forward dynamics task.")
    image: ImageInput = Field(description="First frame.")
    actions: ArrayInput = array_field(
        "Action chunk in model space: row t is the motion from frame t to frame t+1 in frame-t coordinates "
        "(pose blocks: translation, then rotation matrix columns 0 and 1), normalized as the embodiment's "
        "training data. D is the embodiment's action width.",
        shape=("chunk_size", "D"),
        unit="model space (embodiment-specific normalization)",
        dtype="float",
    )

    @model_validator(mode="after")
    def _check_actions(self) -> "Cosmos3ForwardDynamics":
        rows, width = self.actions.shape
        expected = ACTION_WIDTH[self.embodiment]
        if width != expected:
            raise ValueError(f"actions: {self.embodiment.value} actions have {expected} values per step, got {width}")
        if rows != self.chunk_size:
            raise ValueError(f"actions: expected chunk_size={self.chunk_size} steps, got {rows}")
        return self


class Cosmos3InverseDynamics(_ActionRequest):
    """From a video, infer the actions between its frames."""

    task: Literal["inverse_dynamics"] = Field(description="Inverse dynamics task.")
    video: VideoInput = Field(description="Video of chunk_size + 1 frames (a video file or a list of images).")

    @model_validator(mode="after")
    def _check_video(self) -> "Cosmos3InverseDynamics":
        frames = len(self.video)
        if frames != self.chunk_size + 1:
            raise ValueError(f"video: expected chunk_size + 1 = {self.chunk_size + 1} frames, got {frames}")
        return self


COSMOS3_INTERFACE = ModelInterface(
    summary="Omnimodal world model: text/image to video, and action policy, forward and inverse dynamics.",
    request_type=(Cosmos3Generate, Cosmos3Policy, Cosmos3ForwardDynamics, Cosmos3InverseDynamics),
    outputs=(
        OutputSpec("video", VideoOutput, "Generated video (generate, policy, forward_dynamics).", optional=True),
        OutputSpec(
            "actions",
            ActionChunkOutput,
            "Predicted actions [chunk_size, D] (policy, inverse_dynamics) in model space, as the actions field.",
            optional=True,
        ),
    ),
)

ActionRequest = Union[Cosmos3Policy, Cosmos3ForwardDynamics, Cosmos3InverseDynamics]


class Cosmos3TypedModel(TypedDiffusionModel):
    """The v2 interface of the Cosmos3 runners."""

    interface = COSMOS3_INTERFACE
    options_type = Cosmos3Options

    def _initial_args(self) -> dict:
        args = super()._initial_args()
        args["flow_shift"] = self.options.flow_shift
        return args

    def infer(self, request: Request) -> ModelOutput:
        if request.task == "generate":
            return self._generate(request)
        return self._act(request)

    def _generate(self, request: Cosmos3Generate) -> ModelOutput:
        # The prompt is text: unlike a runner flag, a typed request does not name a prompt file.
        args = {
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "height": request.height,
            "width": request.width,
            "num_frames": request.num_frames,
            "num_inference_steps": request.num_inference_steps,
            "guidance_scale": request.guidance_scale,
            "fps": request.fps,
            "seed": self.config.seed if request.seed is None else request.seed,
        }
        if request.image is not None:
            args["image"] = request.image.pil()
        self._validate_args(args)
        self.prepare_run(args)
        return self._run_pipe(args).to_model_output(fps=request.fps)

    def _act(self, request: ActionRequest) -> ModelOutput:
        from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import (
            _ACTION_RESOLUTION_BINS,
            CosmosActionCondition,
        )
        from diffusers.video_processor import VideoProcessor

        if isinstance(request, Cosmos3InverseDynamics):
            from PIL import Image

            frames = request.video.frames()
            # diffusers scales PIL frames to [0, 1]; it reads NumPy frames as already in [0, 1].
            condition_inputs = {"video": [Image.fromarray(frame) for frame in frames]}
            source_height, source_width = frames.shape[1:3]
        else:
            image = request.image.pil()
            condition_inputs = {"image": image}
            source_width, source_height = image.size
        raw_actions = None
        if isinstance(request, Cosmos3ForwardDynamics):
            raw_actions = torch.from_numpy(request.actions.numpy().astype(np.float32))
        condition = CosmosActionCondition(
            mode=request.task,
            chunk_size=request.chunk_size,
            domain_name=request.embodiment.value,
            resolution_tier=request.resolution_tier,
            raw_actions=raw_actions,
            view_point=request.view_point.value,
            **condition_inputs,
        )
        height, width = VideoProcessor.classify_height_width_bin(
            source_height, source_width, ratios=_ACTION_RESOLUTION_BINS[str(request.resolution_tier)]
        )
        self.prepare_run({"height": height, "width": width})
        seed = self.config.seed if request.seed is None else request.seed
        output = self.pipe(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            fps=float(request.fps),
            num_inference_steps=request.num_inference_steps,
            guidance_scale=request.guidance_scale,
            enable_sound=False,
            generator=self._make_generator(seed),
            action=condition,
            output_type="np",
        )
        items = []
        if request.task != "inverse_dynamics" and output.video is not None:
            items.append(VideoOutput("video", _first_video(output.video), fps=request.fps))
        actions = _first_actions(output.action)
        if actions is not None:
            dims = action_dims(request.embodiment)
            items.append(
                ActionChunkOutput(
                    "actions",
                    # The pipeline zero-pads the actions to the model's action width.
                    actions[..., : len(dims)],
                    dt=1.0 / request.fps,
                    dims=dims,
                    units=["model space"] * len(dims),
                )
            )
        return ModelOutput(items=items, metadata={"task": request.task, "embodiment": request.embodiment.value})

    @classmethod
    def example_request(cls, directory: Path) -> Any:
        """Synthetic inputs for each task at the smallest resolution tier; the outputs have no meaning."""
        from PIL import Image

        rng = np.random.default_rng(0)
        image_path = directory / "frame.png"
        Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)).save(image_path)
        chunk = 8
        frames = []
        for index in range(chunk + 1):
            path = directory / f"video_{index:02d}.png"
            Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)).save(path)
            frames.append(path.name)
        common = {
            "prompt": "You are an autonomous vehicle planning system.",
            "embodiment": "av",
            "chunk_size": chunk,
            "fps": 10,
            "resolution_tier": 256,
        }
        return [
            {**common, "task": "policy", "image": image_path.name},
            {**common, "task": "forward_dynamics", "image": image_path.name, "actions": np.zeros((chunk, 9)).tolist()},
            {**common, "task": "inverse_dynamics", "video": frames},
        ]


def _first_video(videos) -> np.ndarray:
    """One video [T, H, W, 3] from the pipeline's output (a batch array or a list)."""
    if isinstance(videos, list):
        videos = videos[0]
    videos = np.asarray(videos)
    return videos[0] if videos.ndim == 5 else videos


def _first_actions(actions) -> Optional[np.ndarray]:
    """The actions of the first sample [..., T, D] from the pipeline's output (a batch tensor or a list), or None."""
    if actions is None or len(actions) == 0:
        return None
    first = actions[0]
    if hasattr(first, "detach"):
        return first.detach().float().cpu().numpy()
    return np.asarray(first, dtype=np.float32)
