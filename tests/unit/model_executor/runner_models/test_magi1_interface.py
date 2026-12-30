"""MAGI-1 typed requests, without the model."""

import numpy as np
import pytest
from pydantic import ValidationError

from xfuser.interface.fields import ImageInput
from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY
from xfuser.model_executor.models.runner_models.magi1 import (
    Magi1Next,
    Magi1Options,
    Magi1Request,
    Magi1Stream,
    Magi11Options,
    xFuserMagi11Model,
)

FRAME = ImageInput.from_array(np.zeros((8, 8, 3), dtype=np.uint8))


def test_defaults_come_from_the_checkpoint_config():
    request = Magi1Request.parse({"prompt": "a fox"})
    assert request.num_frames is None and request.num_inference_steps is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"num_frames": 30}, "multiple of 24"),
        ({"height": 250}, "height: must be a multiple of 16"),
        ({"num_inference_steps": 10}, "multiple of 4"),
        ({"image": FRAME, "prefix_video": [FRAME, FRAME]}, "not both"),
    ],
)
def test_invalid_requests_name_the_field(changes, message):
    with pytest.raises(ValidationError, match=message):
        Magi1Request.parse({"prompt": "a fox", **changes})


def test_a_step_takes_only_an_optional_prompt():
    assert Magi1Next.parse({}).prompt is None
    assert Magi1Next.parse({"prompt": "the fox sits down"}).prompt == "the fox sits down"
    with pytest.raises(ValidationError, match="num_frames"):
        Magi1Next.parse({"num_frames": 24})


def test_stream_window_is_one_to_four():
    Magi1Stream.parse({"prompt": "a fox", "window_size": 2})
    with pytest.raises(ValidationError, match="window_size"):
        Magi1Stream.parse({"prompt": "a fox", "window_size": 5})


def test_magi1_1_is_registered_with_its_own_checkpoint_options():
    assert MODEL_REGISTRY["MAGI-1.1"] is xFuserMagi11Model
    assert MODEL_REGISTRY["sand-ai/MAGI-1.1"] is xFuserMagi11Model
    assert xFuserMagi11Model.options_type is Magi11Options
    assert xFuserMagi11Model.settings.model_name == "sand-ai/MAGI-1.1"
    assert xFuserMagi11Model.attention_heads == 48

    default = Magi11Options.model_validate({})
    assert default.variant == "24B_1.1_distill_quant"
    assert Magi11Options.model_validate({"variant": "24B_1.1_base"}).variant == "24B_1.1_base"
    with pytest.raises(ValidationError):
        Magi11Options.model_validate({"variant": "4.5B_distill"})

    assert Magi1Options.model_validate({"variant": "24B_1.1_base"}).variant == "24B_1.1_base"
