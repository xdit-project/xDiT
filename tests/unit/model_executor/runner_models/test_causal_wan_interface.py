"""CausalWan typed requests, without the model."""

import numpy as np
import pytest
from pydantic import ValidationError

from xfuser.interface.fields import ImageInput
from xfuser.model_executor.models.runner_models.causal_wan_interface import (
    CausalWanNext,
    CausalWanRequest,
    CausalWanStreamOptions,
)

FRAME = ImageInput.from_array(np.zeros((8, 8, 3), dtype=np.uint8))


def test_requests_need_a_first_frame():
    with pytest.raises(ValidationError, match="image"):
        CausalWanRequest.parse({"prompt": "waves"})
    assert CausalWanRequest.parse({"prompt": "waves", "image": FRAME}).num_frames is None


def test_streams_have_a_length_unless_set_open_ended():
    assert CausalWanStreamOptions.parse({"prompt": "waves", "image": FRAME}).num_frames == 81
    assert CausalWanStreamOptions.parse({"prompt": "waves", "image": FRAME, "num_frames": None}).num_frames is None


def test_a_step_takes_only_an_optional_prompt():
    assert CausalWanNext.parse({}).prompt is None
    with pytest.raises(ValidationError, match="image"):
        CausalWanNext.parse({"image": FRAME})
