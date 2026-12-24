"""Typed (v2) interface of Optimist: one YAM action chunk, or a closed-loop session.

Optimist (CMU-AIRe) is an LTX-2.5 trunk with a blockwise mask and an action expert.
A call takes the observation latents, Gemma text features, and proprioception, runs
four unguided PDD video passes, then one L1 action readout, and returns actions
``[90, 20]`` in model space at 30 Hz.

The session shape follows MAGI-1 and Praxis-1: a request, a session subclass, and a
step that carries only the fields that can change. Opening a session fixes the task
text. Each step sends the next observation and returns the next action chunk.

The observation is already a latent. This interface does not encode pixels or text.
"""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from xfuser.interface.contract import ModelInterface, OutputSpec
from xfuser.interface.fields import ArrayInput, array_field
from xfuser.interface.outputs import ActionChunkOutput
from xfuser.interface.request import Request, seed_field

ACTION_HZ = 30.0
ACTION_DT = 1.0 / ACTION_HZ
# Unified bimanual end-effector action, 20D: positions, Zhou 6D rotations, grippers.
ACTION_DIMS = (
    "left_eef_x",
    "left_eef_y",
    "left_eef_z",
    "right_eef_x",
    "right_eef_y",
    "right_eef_z",
    "left_rot6d_0",
    "left_rot6d_1",
    "left_rot6d_2",
    "left_rot6d_3",
    "left_rot6d_4",
    "left_rot6d_5",
    "right_rot6d_0",
    "right_rot6d_1",
    "right_rot6d_2",
    "right_rot6d_3",
    "right_rot6d_4",
    "right_rot6d_5",
    "left_gripper",
    "right_gripper",
)


class OptimistOptions(BaseModel):
    """Deployment settings of Optimist."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    checkpoint: Optional[str] = Field(
        None,
        description="Orbax directory policy/99999, a parent that contains it, or a torch state_dict .pt. "
        "None uses download_dir or OPTIMIST_CHECKPOINT (CMU-AIRe/Optimist @ 6670ff0).",
    )


class OptimistRequest(Request):
    """Predict one action chunk from one observation."""

    observation_latents: ArrayInput = array_field(
        "Observation latents [channels, frames, height, width]. YAM serve is 128 channels, "
        "3 frames, 6 x 24 (three cameras tiled to 192 x 768).",
        shape=("channels", "frames", "height", "width"),
        unit="latent",
        dtype="float",
    )
    text_features: ArrayInput = array_field(
        "Gemma features of the task text, [tokens, text_dim]. The connector pads to 128 positions.",
        shape=("tokens", "text_dim"),
        unit="feature",
        dtype="float",
    )
    proprio_prefix_current: ArrayInput = array_field(
        "Current proprioception for the action expert, [proprio]. YAM is 20.",
        shape=("proprio",),
        unit="normalized model space",
        dtype="float",
    )
    proprio_prefix_lags: ArrayInput = array_field(
        "Lagged proprioception, [lags, proprio]. YAM keeps 15 lags of 1.5 s.",
        shape=("lags", "proprio"),
        unit="normalized model space",
        dtype="float",
    )
    video_latents: Optional[ArrayInput] = array_field(
        "Future latents to denoise, [channels, video_frames, height, width]. "
        "None draws 4 frames at the observation's spatial size.",
        shape=("channels", "video_frames", "height", "width"),
        unit="latent",
        dtype="float",
        default=None,
    )
    text_mask: Optional[ArrayInput] = array_field(
        "Mask over text tokens, [tokens]. None treats every token as valid.",
        shape=("tokens",),
        unit="1",
        dtype="bool",
        default=None,
    )
    proprio: Optional[ArrayInput] = array_field(
        "Gripper poses appended to the text context, [grippers]. YAM is 2.",
        shape=("grippers",),
        unit="normalized",
        dtype="float",
        default=None,
    )
    proprio_prefix_lags_is_pad: Optional[ArrayInput] = array_field(
        "Pad mask over the lagged proprioception, [lags].",
        shape=("lags",),
        unit="1",
        dtype="bool",
        default=None,
    )
    seed: Optional[int] = seed_field()


class OptimistStream(OptimistRequest):
    """Open a control loop: the request fields; each step then returns the next chunk."""

    steps: Optional[int] = Field(
        None,
        ge=1,
        description="Chunks in the loop; the metadata of the last step has last true. "
        "None runs until the session closes.",
    )


class OptimistNext(Request):
    """Return the next action chunk. Omitted fields keep the session's values.

    A new observation applies to this chunk only. A new text embedding applies from
    this chunk on.
    """

    observation_latents: Optional[ArrayInput] = array_field(
        "Next observation latents. None repeats the session's observation.",
        shape=("channels", "frames", "height", "width"),
        unit="latent",
        dtype="float",
        default=None,
    )
    text_features: Optional[ArrayInput] = array_field(
        "New task-text features from this chunk on. None keeps the text.",
        shape=("tokens", "text_dim"),
        unit="feature",
        dtype="float",
        default=None,
    )
    text_mask: Optional[ArrayInput] = array_field(
        "Mask for a new text embedding. None keeps the session mask.",
        shape=("tokens",),
        unit="1",
        dtype="bool",
        default=None,
    )
    proprio_prefix_current: Optional[ArrayInput] = array_field(
        "Next current proprioception. None keeps the session value.",
        shape=("proprio",),
        unit="normalized model space",
        dtype="float",
        default=None,
    )
    proprio_prefix_lags: Optional[ArrayInput] = array_field(
        "Next lagged proprioception. None keeps the session value.",
        shape=("lags", "proprio"),
        unit="normalized model space",
        dtype="float",
        default=None,
    )
    proprio_prefix_lags_is_pad: Optional[ArrayInput] = array_field(
        "Pad mask for the next lags. None keeps the session mask.",
        shape=("lags",),
        unit="1",
        dtype="bool",
        default=None,
    )
    proprio: Optional[ArrayInput] = array_field(
        "Next gripper poses. None keeps the session value.",
        shape=("grippers",),
        unit="normalized",
        dtype="float",
        default=None,
    )
    video_latents: Optional[ArrayInput] = array_field(
        "Future latents for this chunk. None draws them, as a request does.",
        shape=("channels", "video_frames", "height", "width"),
        unit="latent",
        dtype="float",
        default=None,
    )
    seed: Optional[int] = seed_field()


OPTIMIST_INTERFACE = ModelInterface(
    summary="YAM action chunk from observation latents, one-shot or as a closed-loop session.",
    request_type=OptimistRequest,
    outputs=(
        OutputSpec(
            "actions",
            ActionChunkOutput,
            "The action chunk [90, 20] in normalized model space, at 30 Hz.",
        ),
    ),
    session_type=OptimistStream,
    step_type=OptimistNext,
)
