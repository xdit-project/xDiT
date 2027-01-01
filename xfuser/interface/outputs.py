"""Typed model outputs.

A model returns a ``ModelOutput``: named output items, each of a known type, plus
metadata. Each item type knows how to write itself to files (``save``) and how to
put itself into a JSON response (``to_payload``), so the CLI and the server need no
model-specific code.
"""

import base64
import dataclasses
import io
import json
import math
import numbers
import tempfile
import wave
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

from xfuser.interface.arrays import encode_array


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _encode_floats(values: Any) -> dict:
    """Encode float data for a payload: float64 stays float64, other types become float32."""
    array = np.asarray(values)
    return encode_array(array if array.dtype == np.float64 else array.astype(np.float32))


@dataclasses.dataclass
class OutputItem:
    """One named output of a model call."""

    kind: ClassVar[str] = ""
    # Short text for ``xdit describe``.
    summary: ClassVar[str] = ""

    name: str

    def save(self, directory: Path, stem: str) -> List[Path]:
        raise NotImplementedError

    def to_payload(self) -> dict:
        raise NotImplementedError


@dataclasses.dataclass
class ImageOutput(OutputItem):
    kind: ClassVar[str] = "image"
    summary: ClassVar[str] = "RGB image, saved as PNG"

    image: Any = None  # PIL.Image

    def _png(self) -> bytes:
        buffer = io.BytesIO()
        self.image.save(buffer, format="PNG")
        return buffer.getvalue()

    def save(self, directory: Path, stem: str) -> List[Path]:
        path = directory / f"{stem}_{self.name}.png"
        self.image.save(path)
        return [path]

    def to_payload(self) -> dict:
        return {"kind": self.kind, "format": "png", "data": _b64(self._png())}


@dataclasses.dataclass
class VideoOutput(OutputItem):
    kind: ClassVar[str] = "video"
    summary: ClassVar[str] = "RGB frames [T, H, W, 3] with a frame rate, saved as H.264 MP4"

    frames: Any  # np.ndarray [T, H, W, 3], uint8 or float in [0, 1]
    fps: float

    def __post_init__(self) -> None:
        shape = np.shape(self.frames)
        if len(shape) != 4 or shape[-1] != 3 or shape[0] == 0:
            raise ValueError(f"Video frames must have shape [T, H, W, 3] with T >= 1, got {shape}")
        if isinstance(self.fps, bool) or not isinstance(self.fps, numbers.Real) or not 0 < self.fps < math.inf:
            raise ValueError(f"Video fps must be a positive number, got {self.fps!r}")
        self.fps = float(self.fps)

    def save(self, directory: Path, stem: str) -> List[Path]:
        from xfuser.core.utils.video_utils import encode_video

        path = directory / f"{stem}_{self.name}.mp4"
        encode_video(self.frames, fps=self.fps, output_path=str(path))
        return [path]

    def to_payload(self) -> dict:
        with tempfile.TemporaryDirectory() as directory:
            (path,) = self.save(Path(directory), "payload")
            data = path.read_bytes()
        return {"kind": self.kind, "format": "mp4", "fps": self.fps, "data": _b64(data)}


@dataclasses.dataclass
class AudioOutput(OutputItem):
    kind: ClassVar[str] = "audio"
    summary: ClassVar[str] = "Audio samples [channels, N] in [-1, 1] with a sample rate, saved as 16-bit WAV"

    samples: Any  # np.ndarray [channels, N] or [N]
    sample_rate: int

    def __post_init__(self) -> None:
        shape = np.shape(self.samples)
        if len(shape) not in (1, 2) or 0 in shape:
            raise ValueError(f"Audio samples must have shape [N] or [channels, N], got {shape}")
        rate = self.sample_rate
        if isinstance(rate, bool) or not isinstance(rate, numbers.Integral) or rate <= 0:
            raise ValueError(f"Audio sample_rate must be a positive integer, got {rate!r}")
        self.sample_rate = int(rate)

    def _wav(self) -> bytes:
        samples = np.atleast_2d(np.asarray(self.samples, dtype=np.float32))
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as file:
            file.setnchannels(pcm.shape[0])
            file.setsampwidth(2)
            file.setframerate(int(self.sample_rate))
            file.writeframes(pcm.T.tobytes())
        return buffer.getvalue()

    def save(self, directory: Path, stem: str) -> List[Path]:
        path = directory / f"{stem}_{self.name}.wav"
        path.write_bytes(self._wav())
        return [path]

    def to_payload(self) -> dict:
        return {"kind": self.kind, "format": "wav", "sample_rate": self.sample_rate, "data": _b64(self._wav())}


@dataclasses.dataclass
class TrajectoryOutput(OutputItem):
    """Future poses of an agent.

    ``positions`` has shape ``[S, T, 3]``: S sampled trajectories of T waypoints. Waypoint
    ``i`` is at ``(i + 1) * dt`` seconds after the reference time. ``rotations``, when
    given, has shape ``[S, T, 3, 3]`` and holds the rotation from the agent frame at each
    waypoint to ``frame``. A JSON payload keeps float64 values as float64 and sends other
    types as float32.
    """

    kind: ClassVar[str] = "trajectory"
    summary: ClassVar[str] = "Sampled future poses: positions [S, T, 3] (+ rotations [S, T, 3, 3]) at a fixed dt"

    positions: Any = None
    dt: float = 0.0
    frame: str = ""
    unit: str = "m"
    rotations: Any = None

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions)
        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError(f"Trajectory positions must have shape [S, T, 3], got {positions.shape}")
        if self.rotations is not None and np.asarray(self.rotations).shape != positions.shape + (3,):
            raise ValueError(
                f"Trajectory rotations must have shape {positions.shape + (3,)}, got {np.asarray(self.rotations).shape}"
            )
        if self.dt <= 0:
            raise ValueError("Trajectory dt must be positive")

    def _fields(self) -> dict:
        fields = {
            "kind": self.kind,
            "dt": self.dt,
            "frame": self.frame,
            "unit": self.unit,
        }
        return fields

    def save(self, directory: Path, stem: str) -> List[Path]:
        path = directory / f"{stem}_{self.name}.json"
        payload = self._fields()
        payload["positions"] = np.asarray(self.positions, dtype=np.float64).tolist()
        if self.rotations is not None:
            payload["rotations"] = np.asarray(self.rotations, dtype=np.float64).tolist()
        _write_json(path, payload)
        return [path]

    def to_payload(self) -> dict:
        payload = self._fields()
        payload["positions"] = _encode_floats(self.positions)
        if self.rotations is not None:
            payload["rotations"] = _encode_floats(self.rotations)
        return payload


@dataclasses.dataclass
class ActionChunkOutput(OutputItem):
    """Control actions ``[T, D]`` (or ``[S, T, D]`` for S samples) at a fixed ``dt``.

    ``dims`` names each of the D action dimensions and ``units`` gives their units. A JSON
    payload keeps float64 values as float64 and sends other types as float32.
    """

    kind: ClassVar[str] = "action_chunk"
    summary: ClassVar[str] = "Control actions [(S,) T, D] at a fixed dt, with named dimensions and units"

    actions: Any = None
    dt: float = 0.0
    dims: Sequence[str] = ()
    units: Sequence[str] = ()

    def __post_init__(self) -> None:
        actions = np.asarray(self.actions)
        if actions.ndim not in (2, 3):
            raise ValueError(f"Actions must have shape [T, D] or [S, T, D], got {actions.shape}")
        if len(self.dims) != actions.shape[-1] or len(self.units) != actions.shape[-1]:
            raise ValueError(f"Actions have {actions.shape[-1]} dimensions; dims and units must name each one")
        if self.dt <= 0:
            raise ValueError("Action dt must be positive")

    def _fields(self) -> dict:
        return {"kind": self.kind, "dt": self.dt, "dims": list(self.dims), "units": list(self.units)}

    def save(self, directory: Path, stem: str) -> List[Path]:
        path = directory / f"{stem}_{self.name}.json"
        payload = self._fields()
        payload["actions"] = np.asarray(self.actions, dtype=np.float64).tolist()
        _write_json(path, payload)
        return [path]

    def to_payload(self) -> dict:
        payload = self._fields()
        payload["actions"] = _encode_floats(self.actions)
        return payload


@dataclasses.dataclass
class TextOutput(OutputItem):
    kind: ClassVar[str] = "text"
    summary: ClassVar[str] = "Text, or one text per sample, saved as .txt"

    text: Union[str, List[str]] = ""

    def save(self, directory: Path, stem: str) -> List[Path]:
        path = directory / f"{stem}_{self.name}.txt"
        texts = [self.text] if isinstance(self.text, str) else list(self.text)
        path.write_text("\n\n".join(texts) + "\n")
        return [path]

    def to_payload(self) -> dict:
        return {"kind": self.kind, "text": self.text}


OUTPUT_TYPES = (ImageOutput, VideoOutput, AudioOutput, TrajectoryOutput, ActionChunkOutput, TextOutput)


@dataclasses.dataclass
class ModelOutput:
    """The outputs of one model call.

    ``metadata`` holds JSON-safe facts about the call that are not outputs, for example
    the status of a session step that has not collected enough history yet.
    """

    items: List[OutputItem] = dataclasses.field(default_factory=list)
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        names = [item.name for item in self.items]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"Output names must be unique, repeated: {duplicates}")

    def __iter__(self) -> Iterator[OutputItem]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def get(self, name: str) -> Optional[OutputItem]:
        for item in self.items:
            if item.name == name:
                return item
        return None

    def save(self, directory: Union[str, Path], stem: str) -> List[Path]:
        """Write every item, plus ``<stem>.json`` with the metadata and the file list."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        files: Dict[str, List[str]] = {}
        for item in self.items:
            files[item.name] = [path.name for path in item.save(directory, stem)]
        index = directory / f"{stem}.json"
        _write_json(index, {"metadata": self.metadata, "files": files})
        return [directory / name for names in files.values() for name in names] + [index]

    def to_payload(self) -> dict:
        return {
            "outputs": {item.name: item.to_payload() for item in self.items},
            "metadata": self.metadata,
        }
