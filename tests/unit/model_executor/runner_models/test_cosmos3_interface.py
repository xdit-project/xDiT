"""Cosmos3 typed requests: action widths, chunk lengths and frame counts, without the model."""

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
