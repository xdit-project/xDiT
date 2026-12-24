"""Request validation: array and image inputs, declared shapes, paths, and unknown fields."""

import base64
import io
import pickle
from typing import Dict, List, Optional

import numpy as np
import pytest
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from xfuser.interface.arrays import decode_array, encode_array
from xfuser.interface.fields import ArrayInput, ImageInput, VideoInput, array_field
from xfuser.interface.request import Request


class PoseRequest(Request):
    """Poses and camera frames of one call."""

    history: ArrayInput = array_field("Past positions.", shape=("T", 3), unit="m", dtype="float", rate_hz=10)
    velocity: Optional[ArrayInput] = array_field("Velocity per step.", shape=("T",), unit="m/s", default=None)
    frames: Dict[str, List[ImageInput]] = Field(default_factory=dict, description="Frames per camera.")


def _png_b64(size=(4, 3)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


@pytest.mark.parametrize("dtype", ["float32", "float64", "int64", "uint8", "bool"])
def test_encoded_array_round_trips(dtype):
    array = (np.arange(24).reshape(2, 3, 4) % 2).astype(dtype)
    decoded = decode_array(encode_array(array))
    assert decoded.dtype == array.dtype
    np.testing.assert_array_equal(decoded, array)


def test_encoded_array_with_wrong_byte_count_is_refused():
    encoded = encode_array(np.zeros((2, 3), dtype=np.float32))
    encoded["shape"] = [2, 4]
    with pytest.raises(ValueError, match="needs 32"):
        decode_array(encoded)


def test_object_dtype_is_refused():
    with pytest.raises(ValueError, match="Unsupported array dtype"):
        decode_array({"dtype": "object", "shape": [1], "data": ""})


@pytest.mark.parametrize(
    "encoded, message",
    [
        # 2**32 * 2**32 elements wrap to 0 in int64; the byte count must still not match.
        ({"dtype": "float32", "shape": [2**32, 2**32], "data": ""}, "needs 73786976294838206464"),
        ({"dtype": "float32", "shape": [True], "data": ""}, "non-negative integers"),
        ({"dtype": "float32", "shape": [1.0], "data": ""}, "non-negative integers"),
        ({"dtype": "float32", "shape": 1, "data": ""}, "non-negative integers"),
        ({"dtype": "float32", "shape": [-1], "data": ""}, "non-negative integers"),
        ({"dtype": ["float32"], "shape": [1], "data": ""}, "Unsupported array dtype"),
        ({"dtype": "float32", "shape": [1], "data": None}, "base64 string"),
        ({"dtype": "float32", "shape": [1], "data": "%%%%"}, "not valid base64"),
        ([1, 2], "exactly the keys"),
    ],
)
def test_malformed_encoded_arrays_are_value_errors(encoded, message):
    with pytest.raises(ValueError, match=message):
        decode_array(encoded)


def test_array_accepts_nested_list_encoded_array_and_npy_path(tmp_path):
    history = np.arange(12, dtype=np.float32).reshape(4, 3)
    np.save(tmp_path / "history.npy", history)

    from_list = PoseRequest.parse({"history": history.tolist()})
    from_encoded = PoseRequest.parse({"history": encode_array(history)})
    from_path = PoseRequest.parse({"history": "history.npy"}, base_dir=tmp_path, allow_paths=True)
    from_mapping = PoseRequest.parse({"history": {"path": "history.npy"}}, base_dir=tmp_path, allow_paths=True)

    for request in (from_list, from_encoded, from_path, from_mapping):
        np.testing.assert_array_equal(request.history.numpy(), history)


def test_declared_shape_and_named_dimensions_are_checked():
    with pytest.raises(ValidationError, match=r"history: expected shape \('T', 3\)"):
        PoseRequest.parse({"history": np.zeros((4, 2)).tolist()})
    with pytest.raises(ValidationError, match="dimension 'T' is 5 here but 4 elsewhere"):
        PoseRequest.parse({"history": np.zeros((4, 3)).tolist(), "velocity": [0, 0, 0, 0, 0]})
    PoseRequest.parse({"history": np.zeros((4, 3)).tolist(), "velocity": [0, 0, 0, 0]})


def test_non_finite_values_are_refused():
    history = np.zeros((2, 3))
    history[1, 2] = np.nan
    with pytest.raises(ValidationError, match="NaN"):
        PoseRequest.parse({"history": history.tolist()})


def test_unknown_field_is_refused():
    with pytest.raises(ValidationError, match="histroy"):
        PoseRequest.parse({"history": [[0, 0, 0]], "histroy": 1})


def test_paths_are_refused_unless_allowed(tmp_path):
    np.save(tmp_path / "history.npy", np.zeros((2, 3)))
    with pytest.raises(ValidationError, match="File paths are not allowed"):
        PoseRequest.parse({"history": "history.npy"}, base_dir=tmp_path)
    with pytest.raises(ValidationError, match="File paths are not allowed"):
        PoseRequest.model_validate({"history": str(tmp_path / "history.npy")})
    PoseRequest.parse({"history": "history.npy"}, base_dir=tmp_path, allow_paths=True)


def test_missing_file_is_reported_with_its_resolved_path(tmp_path):
    with pytest.raises(ValidationError, match="File not found"):
        PoseRequest.parse({"history": "missing.npy"}, base_dir=tmp_path, allow_paths=True)


@pytest.mark.parametrize(
    "history, message",
    [
        ({"path": 123}, "A file path is a string"),
        ({"dtype": ["float32"], "shape": 1, "data": None}, "Unsupported array dtype"),
        (np.zeros((1, 3), dtype=np.complex64), "Unsupported array dtype complex64"),
        ([[2**63, 2**63, 2**63]], "Unsupported array dtype uint64"),
        ([["a", "b", "c"]], "only numbers"),
    ],
)
def test_malformed_arrays_are_validation_errors(history, message):
    with pytest.raises(ValidationError, match=message):
        PoseRequest.parse({"history": history}, allow_paths=True)


@pytest.mark.parametrize("array", [np.array([["a", "b", "c"]]), np.zeros((1, 3), dtype=np.complex128)])
def test_npy_files_of_other_dtypes_are_refused(tmp_path, array):
    np.save(tmp_path / "history.npy", array)
    with pytest.raises(ValidationError, match="Unsupported array dtype"):
        PoseRequest.parse({"history": "history.npy"}, base_dir=tmp_path, allow_paths=True)


@pytest.mark.parametrize("image", [{"data": None}, {"data": 5}, {"path": ["frame.png"]}])
def test_malformed_images_are_validation_errors(image):
    with pytest.raises(ValidationError):
        PoseRequest.parse({"history": [[0, 0, 0]], "frames": {"front": [image]}}, allow_paths=True)


def test_arrays_are_read_only_and_stay_read_only_after_pickling():
    request = PoseRequest.parse({"history": [[1.0, 2.0, 3.0]]})
    with pytest.raises(ValueError, match="read-only"):
        request.history.numpy()[0, 0] = 5.0
    again = pickle.loads(pickle.dumps(request))
    np.testing.assert_array_equal(again.history.numpy(), [[1.0, 2.0, 3.0]])
    assert not again.history.numpy().flags.writeable


class Waypoint(BaseModel):
    """A waypoint."""

    model_config = ConfigDict(extra="forbid")

    position: ArrayInput = array_field("Position.", shape=(3,), unit="m")


class Route(Request):
    """A route."""

    poses: List[ArrayInput] = array_field("Poses.", shape=("T", 3), unit="m")
    waypoints: List[Waypoint] = Field(default_factory=list, description="Waypoints.")


def test_arrays_in_lists_and_nested_models_are_checked():
    route = Route.parse(
        {"poses": [np.zeros((2, 3)).tolist(), np.ones((2, 3)).tolist()], "waypoints": [{"position": [0, 0, 1]}]}
    )
    assert [pose.shape for pose in route.poses] == [(2, 3), (2, 3)]
    with pytest.raises(ValidationError, match="dimension 'T' is 3 here but 2 elsewhere"):
        Route.parse({"poses": [np.zeros((2, 3)).tolist(), np.zeros((3, 3)).tolist()]})
    with pytest.raises(ValidationError, match=r"waypoints.position: expected shape \(3,\)"):
        Route.parse({"poses": [], "waypoints": [{"position": [0, 1]}]})


def test_image_accepts_base64_and_path(tmp_path):
    data = _png_b64()
    (tmp_path / "frame.png").write_bytes(base64.b64decode(data))
    request = PoseRequest.parse(
        {"history": [[0, 0, 0]], "frames": {"front": [{"data": data}, "frame.png"]}},
        base_dir=tmp_path,
        allow_paths=True,
    )
    first, second = request.frames["front"]
    assert first.numpy().shape == (3, 4, 3)
    assert (second.numpy() == (10, 20, 30)).all()


def test_image_is_turned_upright_by_its_exif_orientation():
    # A landscape photo stored on its side: orientation 6 means "rotate 90 degrees clockwise to view".
    stored = np.zeros((8, 16, 3), dtype=np.uint8)
    stored[:, 8:] = 255
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    Image.fromarray(stored).save(buffer, format="JPEG", quality=95, exif=exif)

    decoded = ImageInput(buffer.getvalue()).numpy()

    expected = np.rot90(stored, k=-1)
    assert decoded.shape == expected.shape == (16, 8, 3)
    assert np.abs(decoded.astype(int) - expected.astype(int)).mean() < 10


def test_undecodable_image_is_refused():
    with pytest.raises(ValidationError, match="Cannot decode the image"):
        PoseRequest.parse({"history": [[0, 0, 0]], "frames": {"front": [{"data": base64.b64encode(b"nope").decode()}]}})


def test_request_serializes_to_inline_data_and_parses_back():
    request = PoseRequest.parse(
        {"history": [[1.0, 2.0, 3.0]], "frames": {"front": [ImageInput.from_array(np.zeros((2, 2, 3)))]}}
    )
    again = PoseRequest.parse(request.model_dump(mode="json"), allow_paths=False)
    np.testing.assert_array_equal(again.history.numpy(), request.history.numpy())
    assert again.frames["front"][0].encoded == request.frames["front"][0].encoded


def test_json_schema_lists_input_forms_and_array_facts():
    schema = PoseRequest.model_json_schema()
    history = schema["properties"]["history"]
    assert history["x-array"] == {"shape": ["T", 3], "unit": "m", "dtype": "float", "rate_hz": 10}
    assert history["description"] == "Past positions."
    assert {"dtype", "shape", "data"} <= set(history["anyOf"][0]["properties"])


class Clip(Request):
    """A clip."""

    video: VideoInput = Field(description="Frames.")


FRAME_B64 = {"data": _png_b64()}


def _mp4(frames: int) -> bytes:
    av = pytest.importorskip("av")
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 32, 16, "yuv420p"
        for index in range(frames):
            frame = av.VideoFrame.from_ndarray(np.full((16, 32, 3), index * 10, dtype=np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return buffer.getvalue()


def test_video_from_a_file_and_from_frames(tmp_path):
    (tmp_path / "clip.mp4").write_bytes(_mp4(5))
    from_file = Clip.parse({"video": "clip.mp4"}, base_dir=tmp_path, allow_paths=True)
    from_frames = Clip.parse({"video": [FRAME_B64, FRAME_B64, FRAME_B64]})

    assert from_file.video.frames().shape == (5, 16, 32, 3)
    assert not from_file.video.frames().flags.writeable
    assert len(from_frames.video) == 3
    again = Clip.parse(from_file.model_dump(mode="json"), allow_paths=False)
    assert len(again.video) == 5


def test_video_frames_must_have_one_size():
    small = {"data": _png_b64((2, 2))}
    with pytest.raises(ValidationError, match="same size"):
        Clip.parse({"video": [{"data": _png_b64()}, small]})
