"""Alpamayo 2 Super: a driving policy that plans a 6.4 s ego trajectory from six cameras.

The model is a VLM that writes its reasoning, then a flow-matching expert that
samples the trajectory while it attends to the VLM's cache. The model code comes from
the ``alpamayo2_super`` package (https://github.com/NVlabs/alpamayo2); this runner
builds its inputs from typed requests and returns typed outputs.

Two ways to call it:

- A request carries the full input window: four frames per camera and 16 ego poses
  (1.6 s at 10 Hz), all ending at the planning time t0, in the ego frame at t0.
- A session keeps that window on the server. Each step sends the newest frame of each
  camera and the newest ego pose in a fixed world frame, 0.1 s after the previous
  step. The session converts the poses to the ego frame at t0 and returns the plan
  in both frames.
"""

import collections
import enum
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from xfuser.interface.contract import ModelInterface, OutputSpec
from xfuser.interface.fields import ArrayInput, ImageInput, array_field
from xfuser.interface.outputs import ModelOutput, TextOutput, TrajectoryOutput
from xfuser.interface.request import Request, seed_field
from xfuser.model_executor.models.runner_models.base_model import (
    ModelCapabilities,
    ModelSettings,
    register_model,
)
from xfuser.model_executor.models.runner_models.interface_model import xFuserInterfaceModel

# Time between two history poses, two camera frames, and two planned waypoints.
STEP_S = 0.1
STEP_US = 100_000
HISTORY_STEPS = 16
FRAMES_PER_CAMERA = 4
PLANNED_WAYPOINTS = 64
# A step may arrive this far from 0.1 s after the previous one.
STEP_TOLERANCE_US = 5_000
# The last history pose is the origin of the ego frame at t0, within this tolerance.
ORIGIN_TOLERANCE = 1e-3

INSTALL_HINT = (
    "Alpamayo 2 Super needs the alpamayo2_super package and its model dependencies: "
    "pip install --no-deps git+https://github.com/NVlabs/alpamayo2 && pip install hydra-core omegaconf colorlog scipy"
)


class Camera(str, enum.Enum):
    """The six cameras of the trajectory task, in the order the model reads them."""

    cross_left = "camera_cross_left_120fov"
    front_wide = "camera_front_wide_120fov"
    cross_right = "camera_cross_right_120fov"
    rear_left = "camera_rear_left_70fov"
    rear_right = "camera_rear_right_70fov"
    front_tele = "camera_front_tele_30fov"


# Camera ids of the checkpoint, in Camera order (ascending, as the prompt requires).
CAMERA_IDS = {
    Camera.cross_left: 0,
    Camera.front_wide: 1,
    Camera.cross_right: 2,
    Camera.rear_left: 3,
    Camera.rear_right: 5,
    Camera.front_tele: 6,
}


def _checkpoint_path(repo_id: str) -> str:
    """The cached snapshot directory of ``repo_id``, or ``repo_id`` when it is not cached.

    Loading from the directory reads only the files the model needs. With HF_HUB_OFFLINE=1,
    transformers refuses a hub id whose cached snapshot lacks other files of the repository.
    """
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(repo_id, "config.json")
    return str(Path(cached).parent) if isinstance(cached, str) else repo_id


def _check_all_cameras(cameras: dict) -> None:
    missing = [camera.value for camera in Camera if camera not in cameras]
    if missing:
        raise ValueError(f"cameras: all six cameras are required, missing {missing}")


class Alpamayo2Options(BaseModel):
    """Sampling settings of the deployment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    diffusion_steps: int = Field(10, ge=1, description="Euler steps of the trajectory flow matching.")
    num_traj_samples: int = Field(1, ge=1, description="Trajectories sampled per call, unless a request sets it.")
    temperature: float = Field(0.6, gt=0, description="Sampling temperature of the reasoning text.")
    top_p: float = Field(0.98, gt=0, le=1, description="Nucleus sampling threshold of the reasoning text.")
    max_generation_length: Optional[int] = Field(
        None, ge=1, description="Most reasoning tokens before the trajectory. None uses the model default."
    )


class Alpamayo2Request(Request):
    """One planning call with the full input window, which ends at the planning time t0."""

    cameras: Dict[Camera, List[ImageInput]] = Field(
        description="Four RGB frames of each of the six cameras at t0-0.3, t0-0.2, t0-0.1 and t0 s, oldest first. "
        "All frames have the same size."
    )
    ego_history_xyz: ArrayInput = array_field(
        "Ego positions at t0-1.5 s ... t0, oldest first. The last one is the origin.",
        shape=(HISTORY_STEPS, 3),
        unit="m",
        dtype="float",
        frame="ego at t0 (x forward, y left, z up)",
        rate_hz=10,
    )
    ego_history_rot: ArrayInput = array_field(
        "Ego orientations at the same times: the rotation from the ego frame at each time to the ego frame at t0. "
        "The last one is the identity.",
        shape=(HISTORY_STEPS, 3, 3),
        unit="1",
        dtype="float",
        frame="ego at t0",
        rate_hz=10,
    )
    num_traj_samples: Optional[int] = Field(None, ge=1, description="Trajectories to sample. None uses the options.")
    seed: Optional[int] = seed_field()

    @model_validator(mode="after")
    def _check_window(self) -> "Alpamayo2Request":
        _check_all_cameras(self.cameras)
        for camera, frames in self.cameras.items():
            if len(frames) != FRAMES_PER_CAMERA:
                raise ValueError(f"cameras.{camera.value}: expected {FRAMES_PER_CAMERA} frames, got {len(frames)}")
        if np.abs(self.ego_history_xyz.numpy()[-1]).max() > ORIGIN_TOLERANCE:
            raise ValueError(
                "ego_history_xyz: the last position must be the origin (the history is in the ego frame at t0)"
            )
        if np.abs(self.ego_history_rot.numpy()[-1] - np.eye(3)).max() > ORIGIN_TOLERANCE:
            raise ValueError("ego_history_rot: the last rotation must be the identity (the ego frame at t0)")
        return self


class Alpamayo2SessionOptions(Request):
    """Options of a closed-loop session."""

    num_traj_samples: Optional[int] = Field(None, ge=1, description="Trajectories per step. None uses the options.")


class Alpamayo2Step(Request):
    """One closed-loop step: the newest camera frames and ego pose, 0.1 s after the previous step.

    The first 15 steps only fill the 1.6 s history and return no trajectory
    (``metadata.status`` is ``buffering``); every later step plans.
    """

    timestamp_us: int = Field(description="Time of this step in microseconds, on any clock that the session keeps.")
    seed: Optional[int] = seed_field()
    cameras: Dict[Camera, ImageInput] = Field(description="The newest RGB frame of each of the six cameras.")
    ego_position: ArrayInput = array_field(
        "Ego position at this step.", shape=(3,), unit="m", dtype="float", frame="world (any fixed frame, z up)"
    )
    ego_rotation: ArrayInput = array_field(
        "Rotation from the ego frame at this step to the world frame.",
        shape=(3, 3),
        unit="1",
        dtype="float",
        frame="world",
    )

    @model_validator(mode="after")
    def _check_cameras(self) -> "Alpamayo2Step":
        _check_all_cameras(self.cameras)
        return self


class Alpamayo2Session:
    """The input window of a closed-loop session."""

    def __init__(self, options: Alpamayo2SessionOptions) -> None:
        self.options = options
        self.timestamps: Deque[int] = collections.deque(maxlen=HISTORY_STEPS)
        self.positions: Deque[np.ndarray] = collections.deque(maxlen=HISTORY_STEPS)
        self.rotations: Deque[np.ndarray] = collections.deque(maxlen=HISTORY_STEPS)
        self.frames: Dict[Camera, Deque[ImageInput]] = {
            camera: collections.deque(maxlen=FRAMES_PER_CAMERA) for camera in Camera
        }

    def add(self, step: Alpamayo2Step) -> None:
        """Add a step to the window; refuse a step that is not 0.1 s after the previous one."""
        if self.timestamps:
            delta = step.timestamp_us - self.timestamps[-1]
            if abs(delta - STEP_US) > STEP_TOLERANCE_US:
                raise ValueError(
                    f"timestamp_us: steps are {STEP_US} us apart (10 Hz), this one is {delta} us after the previous"
                )
        self.timestamps.append(step.timestamp_us)
        self.positions.append(step.ego_position.numpy().astype(np.float64))
        self.rotations.append(step.ego_rotation.numpy().astype(np.float64))
        for camera in Camera:
            self.frames[camera].append(step.cameras[camera])

    def steps_until_ready(self) -> int:
        return HISTORY_STEPS - len(self.timestamps)

    def window(self):
        """The window in the ego frame at t0, and the t0 pose in the world frame."""
        positions = np.stack(self.positions)
        rotations = np.stack(self.rotations)
        origin, rotation_t0 = positions[-1], rotations[-1]
        inverse = rotation_t0.T
        history_xyz = (positions - origin) @ inverse.T
        history_rot = inverse[None] @ rotations
        frames = {camera: list(self.frames[camera]) for camera in Camera}
        return frames, history_xyz, history_rot, origin, rotation_t0


@register_model("nvidia/Alpamayo2-Super")
@register_model("Alpamayo2-Super")
class xFuserAlpamayo2SuperModel(xFuserInterfaceModel):
    interface = ModelInterface(
        summary="Driving policy: plans a 6.4 s ego trajectory and writes its reasoning from six cameras "
        "and 1.6 s of ego history.",
        request_type=Alpamayo2Request,
        outputs=(
            OutputSpec(
                "trajectory",
                TrajectoryOutput,
                "Planned ego poses at t0+0.1 ... t0+6.4 s in the ego frame at t0, one per sample.",
            ),
            OutputSpec(
                "trajectory_world",
                TrajectoryOutput,
                "The same plan in the session's world frame. Sessions only.",
                optional=True,
            ),
            OutputSpec("reasoning", TextOutput, "The model's reasoning before the plan, one per sample."),
            OutputSpec(
                "meta_action",
                TextOutput,
                "Longitudinal and lateral meta action, one per sample; empty when the model writes none.",
            ),
        ),
        session_type=Alpamayo2SessionOptions,
        step_type=Alpamayo2Step,
    )
    options_type = Alpamayo2Options
    # The model runs on one GPU; no parallel degree applies.
    capabilities = ModelCapabilities(ulysses_degree=False, ring_degree=False, data_parallel_degree=False)
    settings = ModelSettings(model_name="nvidia/Alpamayo2-Super", output_name="alpamayo2_super")

    def _load_model(self):
        try:
            from alpamayo2_super import helper
            from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
        except ImportError as e:
            raise ImportError(f"{INSTALL_HINT} ({e})") from e

        class Alpamayo2SuperModel(Alpamayo2Super):
            """Alpamayo2Super with the model hooks that transformers 5 calls.

            transformers 5 requires post_init() after __init__, passes keyword arguments
            to tie_weights(), and needs mm_token_type_ids beside the image inputs to
            compute the multimodal RoPE positions.
            """

            def __init__(self, config) -> None:
                super().__init__(config)
                self.post_init()

            def tie_weights(self, *args, **kwargs) -> None:
                if hasattr(self, "vlm") and hasattr(self.vlm, "tie_weights"):
                    self.vlm.tie_weights(*args, **kwargs)

            def _generate_with_shared_prefill(self, tokenized_data, generation_config, n_samples_total, **kwargs):
                # The reference prefill passes the prompt without its last token; the
                # token types must match that length.
                token_types = tokenized_data.get("mm_token_type_ids")
                if token_types is None:
                    return super()._generate_with_shared_prefill(
                        tokenized_data, generation_config, n_samples_total, **kwargs
                    )
                generation_config.num_return_sequences = 1
                generation_config.output_logits = False
                input_ids = tokenized_data["input_ids"]
                attention_mask = tokenized_data["attention_mask"]
                vision_keys = ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw")
                vision_inputs = {key: tokenized_data[key] for key in vision_keys if key in tokenized_data}
                prefill = self.vlm.model(
                    input_ids=input_ids[:, :-1],
                    attention_mask=attention_mask[:, :-1],
                    mm_token_type_ids=token_types[:, :-1],
                    use_cache=True,
                    **vision_inputs,
                )
                cache = prefill.past_key_values
                del prefill
                cache.batch_repeat_interleave(n_samples_total)
                outputs = self.vlm.generate(
                    input_ids=torch.repeat_interleave(input_ids, n_samples_total, dim=0),
                    attention_mask=torch.repeat_interleave(attention_mask, n_samples_total, dim=0),
                    past_key_values=cache,
                    generation_config=generation_config,
                    **kwargs,
                )
                outputs.rope_deltas = torch.repeat_interleave(self.vlm.model.rope_deltas, n_samples_total, dim=0)
                return outputs

        model = Alpamayo2SuperModel.from_pretrained(
            _checkpoint_path(self.settings.model_name), dtype=torch.bfloat16, device_map=str(self.device)
        )
        model.eval()
        # The processor is loaded once here; the reference helper loads it on every call.
        self._processor = helper.get_processor(model.tokenizer, model.config)
        return model

    # Inference

    def _model_inputs(self, frames: Dict[Camera, List[ImageInput]], history_xyz: np.ndarray, history_rot: np.ndarray):
        from alpamayo2_super import helper

        decoded = [[frame.numpy() for frame in frames[camera]] for camera in Camera]
        sizes = {image.shape for camera_frames in decoded for image in camera_frames}
        if len(sizes) != 1:
            raise ValueError(f"cameras: all frames must have the same size, got {sorted(sizes)}")
        # [camera, frame, H, W, 3] -> [camera, frame, 3, H, W]
        image_frames = torch.from_numpy(np.stack([np.stack(f) for f in decoded])).permute(0, 1, 4, 2, 3)
        data = {
            "image_frames": image_frames,
            "camera_indices": torch.tensor([CAMERA_IDS[camera] for camera in Camera], dtype=torch.int64),
        }
        messages = helper.create_messages(data, self.pipe.config)
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, add_vision_id=False
        )
        images = image_frames.flatten(0, 1).float() / 255.0
        tokenized = dict(
            self._processor(text=text, images=images, videos=None, padding=False, return_tensors="pt", do_rescale=False)
        )
        inputs = {
            "tokenized_data": tokenized,
            "ego_history_xyz": torch.from_numpy(history_xyz).float().view(1, 1, HISTORY_STEPS, 3),
            "ego_history_rot": torch.from_numpy(history_rot).float().view(1, 1, HISTORY_STEPS, 3, 3),
        }
        return helper.to_device(inputs, self.device)

    def _plan(
        self,
        frames: Dict[Camera, List[ImageInput]],
        history_xyz: np.ndarray,
        history_rot: np.ndarray,
        seed: Optional[int],
        num_traj_samples: Optional[int],
    ) -> ModelOutput:
        options = self.options
        samples = num_traj_samples or options.num_traj_samples
        start = time.perf_counter()
        inputs = self._model_inputs(frames, history_xyz, history_rot)
        torch.cuda.synchronize()
        prepared = time.perf_counter()

        seed = self.config.seed if seed is None else seed
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            pred_xyz, pred_rot, _, extra = self.pipe.sample_trajectories_from_data(
                data=inputs,
                top_p=options.top_p,
                temperature=options.temperature,
                num_traj_samples=samples,
                max_generation_length=options.max_generation_length,
                diffusion_kwargs={"inference_step": options.diffusion_steps},
                return_extra=True,
            )
        torch.cuda.synchronize()
        done = time.perf_counter()

        # [batch=1, sets=1, samples, T, ...] -> [samples, T, ...]
        positions = pred_xyz[0, 0].float().cpu().numpy()
        rotations = pred_rot[0, 0].float().cpu().numpy()
        items = [
            TrajectoryOutput("trajectory", positions, STEP_S, "ego at t0", rotations=rotations),
            TextOutput("reasoning", [str(text) for text in np.asarray(extra.get("cot", [""])).reshape(-1)]),
            TextOutput("meta_action", [str(text) for text in np.asarray(extra.get("meta_action", [""])).reshape(-1)]),
        ]
        return ModelOutput(
            items=items, metadata={"status": "planned", "preprocess_s": prepared - start, "model_s": done - prepared}
        )

    def infer(self, request: Alpamayo2Request) -> ModelOutput:
        return self._plan(
            request.cameras,
            request.ego_history_xyz.numpy().astype(np.float64),
            request.ego_history_rot.numpy().astype(np.float64),
            request.seed,
            request.num_traj_samples,
        )

    # Sessions

    def open_session(self, options: Alpamayo2SessionOptions) -> Alpamayo2Session:
        return Alpamayo2Session(options)

    def step(self, state: Alpamayo2Session, request: Alpamayo2Step) -> ModelOutput:
        state.add(request)
        remaining = state.steps_until_ready()
        if remaining > 0:
            return ModelOutput(metadata={"status": "buffering", "steps_until_ready": remaining})
        frames, history_xyz, history_rot, origin, rotation_t0 = state.window()
        output = self._plan(frames, history_xyz, history_rot, request.seed, state.options.num_traj_samples)
        local = output.get("trajectory")
        world_positions = np.asarray(local.positions) @ rotation_t0.T + origin
        world_rotations = rotation_t0[None, None] @ np.asarray(local.rotations)
        output.items.insert(
            1, TrajectoryOutput("trajectory_world", world_positions, STEP_S, "world", rotations=world_rotations)
        )
        return output

    @classmethod
    def example_request(cls, directory: Path) -> Any:
        """A stateless request and a 17-step session episode on synthetic frames, driving straight at 10 m/s."""
        rng = np.random.default_rng(0)
        frames_dir = directory / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        steps = HISTORY_STEPS + 1

        def frame_path(camera: Camera, index: int) -> str:
            path = frames_dir / f"{camera.name}_{index:02d}.png"
            if not path.exists():
                image = rng.integers(0, 256, size=(270, 480, 3), dtype=np.uint8)
                from PIL import Image

                Image.fromarray(image).save(path)
            return str(path.relative_to(directory))

        history_xyz = np.zeros((HISTORY_STEPS, 3))
        history_xyz[:, 0] = np.arange(-(HISTORY_STEPS - 1), 1) * 10.0 * STEP_S
        request = {
            "cameras": {
                camera.value: [frame_path(camera, steps - FRAMES_PER_CAMERA + i) for i in range(FRAMES_PER_CAMERA)]
                for camera in Camera
            },
            "ego_history_xyz": history_xyz.tolist(),
            "ego_history_rot": np.broadcast_to(np.eye(3), (HISTORY_STEPS, 3, 3)).tolist(),
        }
        episode = {
            "session": {},
            "steps": [
                {
                    "timestamp_us": index * STEP_US,
                    "cameras": {camera.value: frame_path(camera, index) for camera in Camera},
                    "ego_position": [index * 10.0 * STEP_S, 0.0, 0.0],
                    "ego_rotation": np.eye(3).tolist(),
                }
                for index in range(steps)
            ],
        }
        return [request, episode]
