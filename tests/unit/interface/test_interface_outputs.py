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
    VideoOutput,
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


@pytest.mark.parametrize("fps", [0, -1.0, float("nan"), None, True])
def test_video_needs_a_positive_frame_rate(fps):
    with pytest.raises(ValueError, match="fps must be a positive number"):
        VideoOutput("video", np.zeros((2, 4, 4, 3), dtype=np.uint8), fps=fps)


def test_video_and_audio_shapes_are_checked():
    with pytest.raises(ValueError, match=r"\[T, H, W, 3\]"):
        VideoOutput("video", np.zeros((4, 4, 3), dtype=np.uint8), fps=24)
    with pytest.raises(ValueError, match=r"\[T, H, W, 3\]"):
        VideoOutput("video", np.zeros((0, 4, 4, 3), dtype=np.uint8), fps=24)
    with pytest.raises(ValueError, match=r"\[N\] or \[channels, N\]"):
        AudioOutput("audio", np.zeros((1, 2, 10)), sample_rate=16000)
    for rate in (0, 16000.5, None):
        with pytest.raises(ValueError, match="sample_rate must be a positive integer"):
            AudioOutput("audio", np.zeros(10), sample_rate=rate)


def test_video_payload_is_an_mp4_with_the_frame_rate(tmp_path):
    av = pytest.importorskip("av")
    from xfuser.core.utils.video_utils import _select_video_codec

    try:
        _select_video_codec(av)
    except RuntimeError:
        pytest.skip("the FFmpeg that PyAV uses has no H.264 encoder")
    frames = np.zeros((5, 16, 32, 3), dtype=np.uint8)

    payload = VideoOutput("video", frames, fps=np.float32(12.5)).to_payload()

    assert json.loads(json.dumps(payload))["fps"] == 12.5
    path = tmp_path / "video.mp4"
    path.write_bytes(base64.b64decode(payload["data"]))
    with av.open(str(path)) as container:
        times = [frame.time for frame in container.decode(video=0)]
    assert len(times) == 5
    np.testing.assert_allclose(np.diff(times), 1 / 12.5)


def test_float64_values_stay_float64_in_the_payload():
    # Coordinates of this size lose centimeters in float32.
    utm = np.array([[[500000.123456, 4649776.654321, 12.5]]])
    trajectory = TrajectoryOutput(name="t", positions=utm, dt=0.1, frame="utm")

    decoded = decode_array(trajectory.to_payload()["positions"])

    assert decoded.dtype == np.float64
    np.testing.assert_array_equal(decoded, utm)
    actions = ActionChunkOutput("a", np.ones((2, 1), dtype=np.float16), 0.1, ("x",), ("1",))
    assert decode_array(actions.to_payload()["actions"]).dtype == np.float32
