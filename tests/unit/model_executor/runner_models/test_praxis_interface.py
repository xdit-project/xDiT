"""Praxis-1 typed requests, sessions and rollouts, with a stub in place of the praxis rollout."""

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from xfuser.interface.fields import ImageInput
from xfuser.model_executor.models.runner_models.praxis import frames_digest, xFuserPraxisModel
from xfuser.model_executor.models.runner_models.praxis_interface import (
    PraxisNext,
    PraxisOptions,
    PraxisRequest,
    PraxisStream,
)

FRAME = ImageInput.from_array(np.zeros((8, 16, 3), dtype=np.uint8))


class _Rollout:
    """Stands in for praxis' VideoRollout: chunk 0 has 21 frames and replaces the first frame,
    later chunks add 24. Records the text embeddings and the frames held at each call."""

    def __init__(self, first_frame, seed):
        self.seed = seed
        self.frames = [first_frame]
        self.log = []
        self.calls = []

    def step(self, text, negative):
        chunk = len(self.log)
        self.calls.append(SimpleNamespace(text=text, negative=negative, held=len(self.frames)))
        new = np.full((21 if chunk == 0 else 24, 8, 16, 3), chunk, dtype=np.uint8)
        self.frames = list(new) if chunk == 0 else self.frames + list(new)
        self.log.append({"chunk": chunk})
        return new

    def video(self):
        return np.stack(self.frames)


def _model(**options):
    """A Praxis model with stub text encoding and rollouts, built without loading anything."""
    model = object.__new__(xFuserPraxisModel)
    model.config = SimpleNamespace(seed=7)
    model.options = PraxisOptions(**options)
    model.pipe = None
    model._post_load()
    model.encoded = []
    model.rollouts = []

    def encode(prompt):
        model.encoded.append(prompt)
        return f"emb:{prompt}"

    def new_rollout(first_frame, seed):
        model.rollouts.append(_Rollout(first_frame, seed))
        return model.rollouts[-1]

    model._encode = encode
    model._new_rollout = new_rollout
    return model


def _session(model, **fields):
    options = PraxisStream.parse({"first_frame": FRAME, "prompt": "a", "negative_prompt": "static", **fields})
    return model.open_session(options)


def test_the_example_is_a_rollout_and_a_two_chunk_stream(tmp_path):
    from xfuser.engine.plan import build_plan

    data = xFuserPraxisModel.example_request(tmp_path)
    plan = build_plan(data, xFuserPraxisModel.interface, base_dir=tmp_path)

    assert isinstance(data, list) and len(data) == 2
    assert data[1]["session"] == data[0]
    assert plan.calls() == 3


def test_the_model_registers_without_praxis():
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    assert MODEL_REGISTRY["runwayml/praxis-1-base"] is xFuserPraxisModel
    assert MODEL_REGISTRY["Praxis-1-Base"] is xFuserPraxisModel
    assert xFuserPraxisModel.capabilities.use_cfg_parallel
    assert not xFuserPraxisModel.capabilities.ulysses_degree


def test_a_session_streams_21_then_24_frames_and_marks_the_last_chunk():
    model = _model()
    state = _session(model, chunks=3)

    outputs = [model.step(state, PraxisNext.parse({})) for _ in range(3)]

    assert [len(output.get("video").frames) for output in outputs] == [21, 24, 24]
    assert [output.metadata["chunk"] for output in outputs] == [0, 1, 2]
    assert [output.metadata["chunks"] for output in outputs] == [3, 3, 3]
    assert [output.metadata["last"] for output in outputs] == [False, False, True]
    assert [output.metadata["prompt_changed_at"] for output in outputs] == [[], [], []]
    assert all(output.get("video").fps == 15.0 for output in outputs)
    assert outputs[1].metadata["sha256_16"] == frames_digest(np.full((24, 8, 16, 3), 1, dtype=np.uint8))
    with pytest.raises(ValueError, match="stream has ended after 3 chunks"):
        model.step(state, PraxisNext.parse({}))


def test_a_new_prompt_conditions_its_chunk_and_later_ones_and_is_encoded_once():
    model = _model()
    state = _session(model, chunks=4)

    for step in ({}, {"prompt": "b"}, {"prompt": "b"}, {}):
        output = model.step(state, PraxisNext.parse(step))

    (rollout,) = model.rollouts
    assert [call.text for call in rollout.calls] == ["emb:a", "emb:b", "emb:b", "emb:b"]
    assert all(call.negative == "emb:static" for call in rollout.calls)
    assert model.encoded == ["static", "a", "b"]
    assert output.metadata["prompt"] == "b"
    assert output.metadata["prompt_changed_at"] == [1]


def test_the_seed_of_the_request_or_the_run_seeds_the_rollout():
    model = _model()
    _session(model, seed=3)
    _session(model)

    assert [rollout.seed for rollout in model.rollouts] == [3, 7]


def test_a_custom_negative_is_encoded_for_each_session():
    model = _model()
    _session(model)
    _session(model)

    assert model.encoded == ["static", "a", "static", "a"]


def test_a_request_returns_the_whole_rollout():
    model = _model()
    request = xFuserPraxisModel.interface.parse_request(
        {"first_frame": FRAME, "prompt": "a", "negative_prompt": "x", "chunks": 3}
    )

    output = model.infer(request)

    video = output.get("video").frames
    assert video.shape == (21 + 2 * 24, 8, 16, 3)
    assert output.metadata["chunks"] == 3
    assert output.metadata["frames"] == len(video)
    assert len(output.metadata["chunk_sha256_16"]) == 3
    assert output.metadata["sha256_16"] == frames_digest(video)


def test_an_open_ended_session_keeps_only_the_frames_of_the_window():
    model = _model(max_chunks=4)
    state = _session(model, chunks=None)

    outputs = [model.step(state, PraxisNext.parse({})) for _ in range(6)]

    (rollout,) = model.rollouts
    assert not any(output.metadata["last"] for output in outputs)
    assert all(output.metadata["chunks"] is None for output in outputs)
    assert len(rollout.frames) == 72
    assert (rollout.frames[-1] == 5).all()
    # Frames held at each call without trimming: 1, 21, 45, 69, 93, 117.
    held = [call.held for call in rollout.calls]
    assert held == [1, 21, 45, 69, 72, 72]
    for full, kept in zip([1, 21, 45, 69, 93, 117], held):
        # praxis' history_window: k = min(max_chunks - 1, (n + 3) // 24) past chunks.
        assert min(3, (full + 3) // 24) == min(3, (kept + 3) // 24)


def test_options_and_requests_are_checked():
    assert PraxisOptions().attention_backend == "triton"
    with pytest.raises(ValidationError, match="multiple of 32"):
        PraxisOptions(tile_width=400)
    assert issubclass(PraxisStream, PraxisRequest)
    with pytest.raises(ValidationError, match="chunks"):
        PraxisRequest.parse({"first_frame": FRAME, "prompt": "a", "chunks": 0})
    with pytest.raises(ValidationError, match="chunks"):
        PraxisStream.parse({"first_frame": FRAME, "prompt": "a", "chunks": 0})
    assert PraxisStream.parse({"first_frame": FRAME, "prompt": "a", "chunks": None}).chunks is None
    with pytest.raises(ValidationError, match="seed"):
        PraxisNext.parse({"seed": 1})
