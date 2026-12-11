"""Cosmos3 typed requests and calls: action widths, chunk lengths and frame counts, and the
arguments that reach the pipeline, with a stub in place of the model."""

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from xfuser.interface.fields import ImageInput
from xfuser.model_executor.models.runner_models.cosmos3_interface import (
    ACTION_WIDTH,
    COSMOS3_INTERFACE,
    Cosmos3ForwardDynamics,
    Cosmos3InverseDynamics,
    action_dims,
)

FRAME = ImageInput.from_array(np.zeros((8, 8, 3), dtype=np.uint8))
COMMON = {"prompt": "drive", "chunk_size": 4, "fps": 10}


def test_every_embodiment_names_each_action_dimension():
    for embodiment, width in ACTION_WIDTH.items():
        dims = action_dims(embodiment)
        assert len(dims) == width and len(set(dims)) == width, embodiment


def test_action_widths_match_the_diffusers_pipeline():
    pipeline = pytest.importorskip("diffusers.pipelines.cosmos.pipeline_cosmos3_omni")
    widths = getattr(pipeline, "_EMBODIMENT_TO_RAW_ACTION_DIM", None)
    if widths is None:
        pytest.skip("the installed diffusers has no Cosmos3 action table")
    assert {embodiment.value: width for embodiment, width in ACTION_WIDTH.items()} == widths


def test_forward_dynamics_checks_width_and_chunk_length():
    request = COSMOS3_INTERFACE.parse_request(
        {**COMMON, "task": "forward_dynamics", "embodiment": "av", "image": FRAME, "actions": np.zeros((4, 9)).tolist()}
    )
    assert isinstance(request, Cosmos3ForwardDynamics)
    with pytest.raises(ValidationError, match="av actions have 9 values per step, got 10"):
        Cosmos3ForwardDynamics.parse(
            {
                **COMMON,
                "task": "forward_dynamics",
                "embodiment": "av",
                "image": FRAME,
                "actions": np.zeros((4, 10)).tolist(),
            }
        )
    with pytest.raises(ValidationError, match="expected chunk_size=4 steps, got 3"):
        Cosmos3ForwardDynamics.parse(
            {
                **COMMON,
                "task": "forward_dynamics",
                "embodiment": "av",
                "image": FRAME,
                "actions": np.zeros((3, 9)).tolist(),
            }
        )


def test_inverse_dynamics_needs_chunk_size_plus_one_frames():
    Cosmos3InverseDynamics.parse({**COMMON, "task": "inverse_dynamics", "embodiment": "av", "video": [FRAME] * 5})
    with pytest.raises(ValidationError, match="expected chunk_size \\+ 1 = 5 frames, got 4"):
        Cosmos3InverseDynamics.parse({**COMMON, "task": "inverse_dynamics", "embodiment": "av", "video": [FRAME] * 4})


def test_unknown_embodiment_is_refused():
    with pytest.raises(ValidationError, match="embodiment"):
        COSMOS3_INTERFACE.parse_request({**COMMON, "task": "policy", "embodiment": "libero", "image": FRAME})


class _Pipe:
    """Stands in for the diffusers pipeline: records the arguments of each call."""

    def __init__(self, video, action=None):
        self.output = SimpleNamespace(video=video, action=action)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.output


def _model(pipe):
    """A Cosmos3-Super runner with the stub pipeline, built without loading anything."""
    from xfuser.model_executor.models.runner_models.cosmos3 import xFuserCosmos3SuperModel

    model = object.__new__(xFuserCosmos3SuperModel)
    model.config = SimpleNamespace(seed=0)
    model.pipe = pipe
    model.prepare_run = lambda args: None
    model._make_generator = lambda seed: seed
    return model


def _video(frames):
    return np.zeros((1, frames, 16, 16, 3), dtype=np.float32)


def test_generate_conditions_the_pipeline_on_the_requested_frame_rate():
    model = _model(_Pipe(_video(3)))
    request = COSMOS3_INTERFACE.parse_request(
        {"task": "generate", "prompt": "a red car", "fps": 10, "num_frames": 3, "height": 16, "width": 16, "seed": 3}
    )

    output = model.infer(request)

    (call,) = model.pipe.calls
    assert call["fps"] == 10.0 and call["generator"] == 3
    assert (call["num_frames"], call["height"], call["width"]) == (3, 16, 16)
    assert output.get("video").fps == 10.0 and output.get("video").frames.shape == (3, 16, 16, 3)


def test_generate_sends_a_prompt_that_ends_in_json_as_text():
    model = _model(_Pipe(_video(1)))
    request = COSMOS3_INTERFACE.parse_request({"task": "generate", "prompt": "prompt.json", "num_frames": 1})

    model.infer(request)

    assert model.pipe.calls[0]["prompt"] == "prompt.json"


@pytest.mark.parametrize("as_list", [False, True])
def test_policy_returns_the_video_and_the_actions_cut_to_the_embodiment_width(as_list):
    pytest.importorskip("diffusers.pipelines.cosmos.pipeline_cosmos3_omni")
    torch = pytest.importorskip("torch")
    # The pipeline zero-pads actions to the model's action width; here 12 for 9 av values.
    padded = torch.zeros(1, 4, 12)
    padded[..., :9] = 1.0
    model = _model(_Pipe(_video(5), [padded[0]] if as_list else padded))
    request = COSMOS3_INTERFACE.parse_request({**COMMON, "task": "policy", "embodiment": "av", "image": FRAME})

    output = model.infer(request)

    (call,) = model.pipe.calls
    assert call["fps"] == 10.0 and call["action"].mode == "policy"
    actions = output.get("actions")
    assert actions.actions.shape == (4, 9) and (actions.actions == 1.0).all()
    assert actions.dt == pytest.approx(0.1) and actions.dims == action_dims(request.embodiment)
    assert output.get("video").fps == 10.0


def test_inverse_dynamics_returns_only_the_actions():
    pytest.importorskip("diffusers.pipelines.cosmos.pipeline_cosmos3_omni")
    torch = pytest.importorskip("torch")
    model = _model(_Pipe(_video(5), torch.zeros(1, 4, 9)))
    request = COSMOS3_INTERFACE.parse_request(
        {**COMMON, "task": "inverse_dynamics", "embodiment": "av", "video": [FRAME] * 5}
    )

    output = model.infer(request)

    assert [item.name for item in output] == ["actions"]
    assert model.pipe.calls[0]["action"].mode == "inverse_dynamics"
