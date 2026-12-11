"""Typed outputs: files on disk, JSON payloads, and shape checks."""

import base64
import io
import json
import wave

import numpy as np
import pytest
from PIL import Image

from xfuser.interface.arrays import decode_array
from xfuser.interface.outputs import (
    ActionChunkOutput,
    AudioOutput,
    ImageOutput,
    ModelOutput,
    TextOutput,
    TrajectoryOutput,
)


def _trajectory():
    positions = np.cumsum(np.ones((2, 4, 3)), axis=1)
    rotations = np.broadcast_to(np.eye(3), (2, 4, 3, 3)).copy()
    return TrajectoryOutput(name="trajectory", positions=positions, rotations=rotations, dt=0.1, frame="ego")


def test_model_output_saves_each_item_and_an_index(tmp_path):
    output = ModelOutput(
        items=[
            _trajectory(),
            TextOutput(name="reasoning", text=["slow down", "keep lane"]),
            ImageOutput(name="preview", image=Image.new("RGB", (3, 2))),
        ],
        metadata={"status": "ok"},
    )

    paths = output.save(tmp_path, "call")

    assert sorted(path.name for path in paths) == [
        "call.json",
        "call_preview.png",
        "call_reasoning.txt",
        "call_trajectory.json",
    ]
    index = json.loads((tmp_path / "call.json").read_text())
    assert index["metadata"] == {"status": "ok"}
    assert index["files"]["trajectory"] == ["call_trajectory.json"]
    saved = json.loads((tmp_path / "call_trajectory.json").read_text())
    assert np.asarray(saved["positions"]).shape == (2, 4, 3)
    assert saved["dt"] == 0.1 and saved["frame"] == "ego"
    assert (tmp_path / "call_reasoning.txt").read_text() == "slow down\n\nkeep lane\n"


def test_payload_carries_arrays_in_the_wire_format():
    output = ModelOutput(items=[_trajectory(), TextOutput(name="reasoning", text="ok")])

    payload = json.loads(json.dumps(output.to_payload()))

    trajectory = payload["outputs"]["trajectory"]
    assert trajectory["kind"] == "trajectory"
    np.testing.assert_allclose(decode_array(trajectory["positions"]), _trajectory().positions)
    assert payload["outputs"]["reasoning"] == {"kind": "text", "text": "ok"}


def test_audio_payload_is_a_wav_file():
    samples = np.stack([np.linspace(-1, 1, 100), np.zeros(100)])
    payload = AudioOutput(name="sound", samples=samples, sample_rate=16000).to_payload()

    with wave.open(io.BytesIO(base64.b64decode(payload["data"]))) as file:
        assert (file.getnchannels(), file.getframerate(), file.getnframes()) == (2, 16000, 100)


def test_shapes_are_checked_when_an_output_is_built():
    with pytest.raises(ValueError, match=r"\[S, T, 3\]"):
        TrajectoryOutput(name="t", positions=np.zeros((4, 3)), dt=0.1, frame="ego")
    with pytest.raises(ValueError, match="dims and units"):
        ActionChunkOutput(name="a", actions=np.zeros((4, 2)), dt=0.1, dims=("accel",), units=("m/s^2",))


def test_output_names_are_unique():
    with pytest.raises(ValueError, match="repeated"):
        ModelOutput(items=[TextOutput(name="x", text="a"), TextOutput(name="x", text="b")])
