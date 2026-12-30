"""Optimist typed requests and sessions, with a stub in place of the policy."""

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from xfuser.model_executor.models.runner_models.optimist import xFuserOptimistModel
from xfuser.model_executor.models.runner_models.optimist_interface import (
    OptimistNext,
    OptimistOptions,
    OptimistRequest,
    OptimistStream,
)


def _arrays(**overrides):
    values = {
        "observation_latents": np.zeros((4, 1, 2, 2), dtype=np.float32),
        "text_features": np.zeros((3, 8), dtype=np.float32),
        "proprio_prefix_current": np.zeros((5,), dtype=np.float32),
        "proprio_prefix_lags": np.zeros((2, 5), dtype=np.float32),
    }
    values.update(overrides)
    return values


class _Policy:
    """Records each call and returns a chunk filled with the call index."""

    def __init__(self):
        self.calls = []

    def predict(self, observation, text, current, lags, **kwargs):
        self.calls.append(
            SimpleNamespace(
                observation=observation.detach().cpu().numpy(),
                text=text.detach().cpu().numpy(),
                video=None if kwargs["video_latents"] is None else kwargs["video_latents"].detach().cpu().numpy(),
            )
        )
        chunk = np.full((1, 3, 4), len(self.calls), dtype=np.float32)
        return observation.new_tensor(chunk)


def _model():
    model = object.__new__(xFuserOptimistModel)
    model.options = OptimistOptions()
    model.pipe = model.policy = _Policy()
    model.config = SimpleNamespace(seed=7)
    return model


def _session(model, **fields):
    payload = _arrays()
    payload["steps"] = 3
    payload.update(fields)
    options = OptimistStream.parse(payload)
    return model.open_session(options)


def test_the_example_is_one_chunk_and_a_two_step_loop(tmp_path):
    from xfuser.engine.plan import build_plan

    data = xFuserOptimistModel.example_request(tmp_path)
    plan = build_plan(data, xFuserOptimistModel.interface, base_dir=tmp_path)

    assert isinstance(data, list) and len(data) == 2
    assert data[1]["session"]["text_features"] == data[0]["text_features"]
    assert plan.calls() == 3


def test_the_model_registers_as_a_v2_session_without_sequence_parallel():
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    assert MODEL_REGISTRY["CMU-AIRe/Optimist"] is xFuserOptimistModel
    assert MODEL_REGISTRY["Optimist"] is xFuserOptimistModel
    assert xFuserOptimistModel.config_versions == frozenset({2})
    assert xFuserOptimistModel.interface.supports_sessions
    assert not xFuserOptimistModel.capabilities.ulysses_degree
    assert not xFuserOptimistModel.capabilities.use_cfg_parallel


def test_a_session_returns_one_chunk_per_step_and_marks_the_last():
    model = _model()
    state = _session(model)

    outputs = [model.step(state, OptimistNext.parse({})) for _ in range(3)]

    assert [output.metadata["chunk"] for output in outputs] == [0, 1, 2]
    assert [output.metadata["last"] for output in outputs] == [False, False, True]
    assert [output.metadata["text_changed_at"] for output in outputs] == [[], [], []]
    assert all(output.get("actions").dt == pytest.approx(1 / 30) for output in outputs)
    assert outputs[0].get("actions").actions.shape == (3, 4)
    with pytest.raises(ValueError, match="ended after 3 chunks"):
        model.step(state, OptimistNext.parse({}))


def test_a_step_sends_only_the_new_observation_and_keeps_the_text():
    model = _model()
    state = _session(model)
    nxt = np.full((4, 1, 2, 2), 9, dtype=np.float32)
    text = np.full((3, 8), 4, dtype=np.float32)

    model.step(state, OptimistNext.parse({}))
    model.step(state, OptimistNext.parse({"observation_latents": nxt}))
    output = model.step(state, OptimistNext.parse({"text_features": text}))

    calls = model.policy.calls
    np.testing.assert_array_equal(calls[0].observation[0], 0)
    np.testing.assert_array_equal(calls[1].observation[0], nxt)
    np.testing.assert_array_equal(calls[1].text[0], 0)
    np.testing.assert_array_equal(calls[2].observation[0], nxt)
    np.testing.assert_array_equal(calls[2].text[0], text)
    assert output.metadata["text_changed_at"] == [2]


def test_an_open_ended_session_does_not_end():
    model = _model()
    state = _session(model, steps=None)

    outputs = [model.step(state, OptimistNext.parse({})) for _ in range(4)]

    assert all(output.metadata["steps"] is None and not output.metadata["last"] for output in outputs)


def test_a_request_returns_one_chunk():
    model = _model()
    request = OptimistRequest.parse(_arrays())

    output = model.infer(request)

    assert output.get("actions").actions.shape == (3, 4)
    assert output.metadata == {"horizon": 3, "action_dim": 4}
    assert len(model.policy.calls) == 1


def test_a_step_cannot_carry_the_session_length():
    assert OptimistNext.parse({}).observation_latents is None
    with pytest.raises(ValidationError, match="steps"):
        OptimistNext.parse({"steps": 2})
    with pytest.raises(ValidationError, match="steps"):
        OptimistStream.parse(_arrays(steps=0))
