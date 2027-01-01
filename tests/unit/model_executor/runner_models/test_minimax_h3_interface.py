"""MiniMax-H3 extend streams, with a stand-in for the clip generation."""

from types import SimpleNamespace

import numpy as np
import pytest

from xfuser.interface.fields import ImageInput
from xfuser.interface.outputs import AudioOutput, ModelOutput, VideoOutput
from xfuser.model_executor.models.runner_models.minimax_h3_interface import (
    MiniMaxH3Extend,
    MiniMaxH3Next,
    MiniMaxH3TypedModel,
)

FPS, RATE, FRAMES = 24.0, 48000, 5
FIRST = ImageInput.from_array(np.full((8, 8, 3), 7, dtype=np.uint8))


class Stub(MiniMaxH3TypedModel):
    """Records each clip request; the clip's frames carry the clip index as their value."""

    def __init__(self, workflow="keyframes"):
        self.workflow = workflow
        self.config = SimpleNamespace(seed=42)
        self.calls = []

    def _clip(self, fields, prompt, seed, image=None, last_image=None):
        index = len(self.calls)
        self.calls.append({"prompt": prompt, "seed": seed, "image": np.asarray(image)[0, 0, 0]})
        frames = np.full((FRAMES, 8, 8, 3), 10 * (index + 1), dtype=np.uint8)
        frames[-1] = 100 + index
        samples = np.tile(np.arange(FRAMES * RATE / FPS, dtype=np.float32), (2, 1))
        return ModelOutput(items=[VideoOutput("video", frames, fps=FPS), AudioOutput("audio", samples, RATE)])


def test_each_clip_continues_from_the_last_frame_without_repeating_it():
    model = Stub()
    state = model.open_session(MiniMaxH3Extend.parse({"prompt": "a boat", "image": FIRST, "clips": 3}))

    first = model.step(state, MiniMaxH3Next.parse({}))
    second = model.step(state, MiniMaxH3Next.parse({"prompt": "a storm comes"}))
    third = model.step(state, MiniMaxH3Next.parse({}))

    assert [call["image"] for call in model.calls] == [7, 100, 101]  # first frame, then each clip's last frame
    assert [call["seed"] for call in model.calls] == [42, 43, 44]
    assert [call["prompt"] for call in model.calls] == ["a boat", "a storm comes", "a storm comes"]
    assert len(first.get("video").frames) == FRAMES and len(second.get("video").frames) == FRAMES - 1
    samples_per_frame = int(RATE / FPS)
    assert second.get("audio").samples.shape[1] == FRAMES * samples_per_frame - samples_per_frame
    assert [o.metadata["last"] for o in (first, second, third)] == [False, False, True]
    with pytest.raises(ValueError, match="ended after 3 clips"):
        model.step(state, MiniMaxH3Next.parse({}))


def test_open_ended_stream_never_reports_last():
    model = Stub()
    state = model.open_session(MiniMaxH3Extend.parse({"prompt": "a boat", "image": FIRST}))
    assert all(not model.step(state, MiniMaxH3Next.parse({})).metadata["last"] for _ in range(4))


def test_streams_need_the_keyframes_workflow_and_a_first_frame():
    with pytest.raises(ValueError, match="starts from a first frame"):
        Stub().open_session(MiniMaxH3Extend.parse({"prompt": "a boat"}))
    with pytest.raises(ValueError, match="keyframes workflow"):
        Stub(workflow="t2va").open_session(MiniMaxH3Extend.parse({"prompt": "a boat", "image": FIRST}))
