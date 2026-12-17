"""Input field types for model requests.

``ArrayInput`` and ``ImageInput`` accept the same forms in a request file and over HTTP:
inline data, or a path to a file. A request can use paths only when the caller allows
them (``allow_paths`` in the validation context); they are relative to ``base_dir``, the
directory of the request file. The server allows them only with ``serve.allow_local_paths``.

``array_field`` declares an array field with the facts that a caller needs: shape,
unit, coordinate frame and sample rate. ``Request`` checks the shape and the dtype
when it validates.

Decoded arrays and video frames are read-only: one request can run more than once (a
warmup, then the timed iterations), so a model must not change its inputs in place.
"""

import base64
import binascii
import io
import typing
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
from pydantic import Field, GetCoreSchemaHandler, GetJsonSchemaHandler, ValidationInfo
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, core_schema

from xfuser.interface.arrays import check_dtype, decode_array, encode_array

# Validation context keys.
BASE_DIR = "base_dir"
ALLOW_PATHS = "allow_paths"

Dim = Union[int, str]


def _resolve_path(path: Any, info: Optional[ValidationInfo]) -> Path:
    if not isinstance(path, str):
        raise ValueError(f"A file path is a string, got {type(path).__name__}")
    context = (info.context if info is not None else None) or {}
    if not context.get(ALLOW_PATHS, False):
        raise ValueError("File paths are not allowed in this request; send the data inline")
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = Path(context.get(BASE_DIR, ".")) / resolved
    if not resolved.is_file():
        raise ValueError(f"File not found: {resolved}")
    return resolved


def _decode_base64(data: Any, what: str) -> bytes:
    if not isinstance(data, str):
        raise ValueError(f"{what} data is a base64 string, got {type(data).__name__}")
    try:
        return base64.b64decode(data, validate=True)
    except binascii.Error:
        raise ValueError(f"{what} data is not valid base64") from None


def _read_only(array: np.ndarray) -> np.ndarray:
    view = np.asarray(array).view()
    view.flags.writeable = False
    return view


def annotation_contains(annotation: Any, target: type) -> bool:
    """Whether ``annotation`` is ``target`` or holds it, as in ``Optional[List[target]]``."""
    if annotation is target:
        return True
    return any(annotation_contains(arg, target) for arg in typing.get_args(annotation))


_ARRAY_JSON_SCHEMA = {
    "anyOf": [
        {
            "type": "object",
            "description": "Encoded array: dtype name, shape, and base64 of the little-endian C-order bytes.",
            "properties": {
                "dtype": {"type": "string"},
                "shape": {"type": "array", "items": {"type": "integer"}},
                "data": {"type": "string", "contentEncoding": "base64"},
            },
            "required": ["dtype", "shape", "data"],
            "additionalProperties": False,
        },
        {"type": "array", "description": "Nested list of numbers."},
        {
            "type": "object",
            "description": "Path to a .npy file.",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        {"type": "string", "description": "Path to a .npy file."},
    ]
}

_IMAGE_JSON_SCHEMA = {
    "anyOf": [
        {
            "type": "object",
            "description": "Base64 of a PNG or JPEG file.",
            "properties": {"data": {"type": "string", "contentEncoding": "base64"}},
            "required": ["data"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "description": "Path to an image file.",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        {"type": "string", "description": "Path to an image file."},
    ]
}


class ArrayInput:
    """An array, given inline or as a path to a ``.npy`` file.

    Accepted forms: an encoded array (``{"dtype", "shape", "data"}``), a nested list of
    numbers, ``{"path": "file.npy"}``, or a plain string path. Every form must have one of
    the dtypes in ``ALLOWED_DTYPES``. ``value`` is a read-only view of the array.
    """

    __slots__ = ("value",)

    def __init__(self, value: np.ndarray) -> None:
        self.value = _read_only(value)

    def __reduce__(self):
        return (type(self), (self.value,))

    @classmethod
    def _validate(cls, data: Any, info: ValidationInfo) -> "ArrayInput":
        if isinstance(data, ArrayInput):
            return data
        if isinstance(data, np.ndarray):
            return cls(check_dtype(data))
        if isinstance(data, str):
            data = {"path": data}
        if isinstance(data, dict) and set(data) == {"path"}:
            path = _resolve_path(data["path"], info)
            if path.suffix != ".npy":
                raise ValueError(f"An array file must be a .npy file, got {path.name}")
            try:
                array = np.load(path, allow_pickle=False)
            except (OSError, ValueError) as e:
                raise ValueError(f"Cannot read an array from {path}: {e}") from None
            if not isinstance(array, np.ndarray):
                array.close()
                raise ValueError(f"{path} holds several arrays; an array file holds one")
            return cls(check_dtype(array))
        if isinstance(data, dict):
            return cls(decode_array(data))
        if isinstance(data, (list, tuple)):
            try:
                array = np.asarray(data)
            except ValueError:
                raise ValueError("A nested list must be rectangular") from None
            if array.dtype == object or array.dtype.kind not in "biuf":
                raise ValueError("A nested list must be rectangular and contain only numbers")
            return cls(check_dtype(array))
        raise ValueError(f"Cannot read an array from {type(data).__name__}")

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.with_info_plain_validator_function(
            cls._validate,
            serialization=core_schema.plain_serializer_function_ser_schema(lambda v: encode_array(v.value)),
        )

    @classmethod
    def __get_pydantic_json_schema__(cls, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return dict(_ARRAY_JSON_SCHEMA)

    @property
    def shape(self) -> tuple:
        return tuple(self.value.shape)

    def numpy(self) -> np.ndarray:
        return self.value

    def __repr__(self) -> str:
        return f"ArrayInput(shape={self.shape}, dtype={self.value.dtype.name})"


class ImageInput:
    """An image, given as a path or as base64-encoded PNG or JPEG data.

    Accepted forms: ``{"path": "frame.jpg"}``, a plain string path, or ``{"data": "<base64>"}``.
    """

    __slots__ = ("encoded", "source")

    def __init__(self, encoded: bytes, source: str = "inline") -> None:
        self.encoded = encoded
        self.source = source

    @classmethod
    def from_array(cls, array: np.ndarray) -> "ImageInput":
        """Encode a ``uint8`` array of shape ``(H, W, 3)`` as a PNG image input."""
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(np.asarray(array, dtype=np.uint8)).save(buffer, format="PNG")
        return cls(buffer.getvalue())

    @classmethod
    def _validate(cls, data: Any, info: ValidationInfo) -> "ImageInput":
        if isinstance(data, ImageInput):
            image = data
        elif isinstance(data, (str, dict)):
            if isinstance(data, str):
                data = {"path": data}
            if set(data) == {"path"}:
                path = _resolve_path(data["path"], info)
                image = cls(path.read_bytes(), str(path))
            elif set(data) == {"data"}:
                image = cls(_decode_base64(data["data"], "Image"))
            else:
                raise ValueError('An image is {"path": ...}, a path string, or {"data": <base64>}')
        else:
            raise ValueError(f"Cannot read an image from {type(data).__name__}")
        image._check_decodable()
        return image

    def _check_decodable(self) -> None:
        from PIL import Image

        try:
            with Image.open(io.BytesIO(self.encoded)) as image:
                image.verify()
        except Exception as e:
            raise ValueError(f"Cannot decode the image from {self.source}: {e}") from None

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.with_info_plain_validator_function(
            cls._validate,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda v: {"data": base64.b64encode(v.encoded).decode("ascii")}
            ),
        )

    @classmethod
    def __get_pydantic_json_schema__(cls, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return dict(_IMAGE_JSON_SCHEMA)

    def pil(self):
        """Decode the image to an RGB ``PIL.Image``, turned upright by its EXIF orientation tag."""
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(self.encoded)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    def numpy(self) -> np.ndarray:
        """Decode the image to a ``uint8`` array of shape ``(H, W, 3)``."""
        return np.asarray(self.pil())

    def __repr__(self) -> str:
        return f"ImageInput(source={self.source!r}, bytes={len(self.encoded)})"


_VIDEO_JSON_SCHEMA = {
    "anyOf": [
        {
            "type": "object",
            "description": "Base64 of a video file (for example MP4).",
            "properties": {"data": {"type": "string", "contentEncoding": "base64"}},
            "required": ["data"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "description": "Path to a video file.",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        {"type": "string", "description": "Path to a video file."},
        {"type": "array", "description": "Frames: a list of images.", "items": _IMAGE_JSON_SCHEMA},
    ]
}


class VideoInput:
    """A video: a video file (path or base64) or a list of image frames.

    ``frames()`` decodes it to a ``uint8`` array of shape ``(T, H, W, 3)``.
    """

    __slots__ = ("encoded", "images", "source", "_frames")

    def __init__(self, encoded: Optional[bytes] = None, images: Optional[list] = None, source: str = "inline") -> None:
        self.encoded = encoded
        self.images = images
        self.source = source
        self._frames = None

    @classmethod
    def _validate(cls, data: Any, info: ValidationInfo) -> "VideoInput":
        if isinstance(data, VideoInput):
            video = data
        elif isinstance(data, list):
            video = cls(images=[ImageInput._validate(item, info) for item in data])
        elif isinstance(data, (str, dict)):
            if isinstance(data, str):
                data = {"path": data}
            if set(data) == {"path"}:
                path = _resolve_path(data["path"], info)
                video = cls(encoded=path.read_bytes(), source=str(path))
            elif set(data) == {"data"}:
                video = cls(encoded=_decode_base64(data["data"], "Video"))
            else:
                raise ValueError('A video is {"path": ...}, a path string, {"data": <base64>}, or a list of images')
        else:
            raise ValueError(f"Cannot read a video from {type(data).__name__}")
        video.frames()
        return video

    def frames(self) -> np.ndarray:
        """Decode to read-only ``uint8`` frames of shape ``(T, H, W, 3)``; all frames must have the same size."""
        if self._frames is None:
            if self.images is not None:
                decoded = [image.numpy() for image in self.images]
            else:
                decoded = _decode_video(self.encoded, self.source)
            if not decoded:
                raise ValueError(f"The video from {self.source} has no frames")
            sizes = {frame.shape for frame in decoded}
            if len(sizes) != 1:
                raise ValueError(f"All frames of a video must have the same size, got {sorted(sizes)}")
            self._frames = _read_only(np.stack(decoded))
        return self._frames

    def __len__(self) -> int:
        return len(self.frames())

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        def serialize(video: "VideoInput"):
            if video.encoded is not None:
                return {"data": base64.b64encode(video.encoded).decode("ascii")}
            return [{"data": base64.b64encode(image.encoded).decode("ascii")} for image in video.images]

        return core_schema.with_info_plain_validator_function(
            cls._validate, serialization=core_schema.plain_serializer_function_ser_schema(serialize)
        )

    @classmethod
    def __get_pydantic_json_schema__(cls, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return dict(_VIDEO_JSON_SCHEMA)

    def __getstate__(self):
        return (self.encoded, self.images, self.source)

    def __setstate__(self, state):
        self.encoded, self.images, self.source = state
        self._frames = None

    def __repr__(self) -> str:
        count = len(self.images) if self.images is not None else "file"
        return f"VideoInput(source={self.source!r}, frames={count})"


def _decode_video(encoded: bytes, source: str) -> list:
    import av

    try:
        with av.open(io.BytesIO(encoded)) as container:
            return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    except Exception as e:
        raise ValueError(f"Cannot decode the video from {source}: {e}") from None


def array_field(
    description: str,
    *,
    shape: Sequence[Dim],
    unit: str,
    dtype: Optional[str] = None,
    frame: Optional[str] = None,
    rate_hz: Optional[float] = None,
    default: Any = ...,
) -> Any:
    """Declare an ``ArrayInput`` field and the facts a caller needs to fill it.

    ``shape`` gives each dimension as a size, or as a name for a size that can change
    (all dimensions with the same name in one request must have the same size).
    ``unit`` names the units in order, for example ``"m"`` or ``"m/s^2, 1/m"``. ``dtype``
    is ``"float"``, ``"int"``, ``"bool"`` or an exact NumPy dtype name. On a list or a
    dict of arrays, the facts apply to each array.
    """
    spec = {"shape": list(shape), "unit": unit}
    if dtype is not None:
        spec["dtype"] = dtype
    if frame is not None:
        spec["frame"] = frame
    if rate_hz is not None:
        spec["rate_hz"] = rate_hz
    return Field(default, description=description, json_schema_extra={"x-array": spec})


def array_spec(field_info) -> Optional[dict]:
    """The ``array_field`` facts of a pydantic field, or None for other fields."""
    extra = field_info.json_schema_extra
    if isinstance(extra, dict):
        return extra.get("x-array")
    return None


def check_array(name: str, array: np.ndarray, spec: dict, sizes: dict) -> None:
    """Check an array against its ``array_field`` spec; ``sizes`` collects named dimensions."""
    shape = spec["shape"]
    if array.ndim != len(shape):
        raise ValueError(f"{name}: expected {len(shape)} dimensions {tuple(shape)}, got shape {array.shape}")
    for axis, (expected, actual) in enumerate(zip(shape, array.shape)):
        if isinstance(expected, int):
            if actual != expected:
                raise ValueError(f"{name}: expected shape {tuple(shape)}, got {array.shape} (axis {axis})")
        else:
            known = sizes.setdefault(expected, actual)
            if known != actual:
                raise ValueError(f"{name}: dimension {expected!r} is {actual} here but {known} elsewhere")
    dtype = spec.get("dtype")
    if dtype == "float":
        ok = np.issubdtype(array.dtype, np.floating) or np.issubdtype(array.dtype, np.integer)
    elif dtype == "int":
        ok = np.issubdtype(array.dtype, np.integer)
    elif dtype == "bool":
        ok = array.dtype == np.bool_
    elif dtype is None:
        ok = True
    else:
        ok = array.dtype.name == dtype
    if not ok:
        raise ValueError(f"{name}: expected dtype {dtype}, got {array.dtype.name}")
    if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
        raise ValueError(f"{name}: contains NaN or infinite values")
