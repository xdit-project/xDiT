"""HLS output of a video stream: MPEG-TS segments and a growing playlist.

A session whose steps return video gets a playlist of type EVENT: it keeps every segment
from the start, grows while the session generates, and ends (``#EXT-X-ENDLIST``) when
the last chunk is written. Players such as VLC, Safari and hls.js read it while it grows
and wait when generation is slower than playback.

Each chunk becomes one or more segments of at most ``TARGET_DURATION_S`` seconds, so the
target duration of the playlist never changes. A segment goes to a temporary file first
and gets its name when it is complete, so a player never reads part of a segment. The
audio of all chunks goes through one AAC encoder, so the audio has no gaps and no repeated
samples where segments meet.
"""

import math
import os
import re
import shutil
import tempfile
import threading
from fractions import Fraction
from pathlib import Path
from typing import List, Optional

import numpy as np

PLAYLIST = "stream.m3u8"
_SEGMENT_NAME = re.compile(r"segment_[0-9]{5,}\.ts")
# Segments are at most this long. A segment holds at least one frame, so a frame rate
# below 1 / TARGET_DURATION_S gives longer segments.
TARGET_DURATION_S = 2


class StreamFull(RuntimeError):
    """The segments of the stream use all the disk space that the stream may use."""


def segment_name(index: int) -> str:
    return f"segment_{index:05d}.ts"


def _to_uint8(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames)
    if frames.dtype != np.uint8:
        frames = (np.clip(frames, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return frames


def _segment_lengths(count: int, fps: float) -> List[int]:
    """Frame counts of the segments of a chunk: equal parts of at most ``TARGET_DURATION_S`` seconds."""
    per_segment = max(1, math.floor(TARGET_DURATION_S * fps + 1e-9))
    parts = math.ceil(count / per_segment)
    size, extra = divmod(count, parts)
    return [size + 1] * extra + [size] * (parts - extra)


def _seconds(packet) -> Fraction:
    timestamp = packet.dts if packet.dts is not None else packet.pts
    return timestamp * packet.time_base


class _AudioTrack:
    """The AAC encoder of a stream; samples that do not fill an encoder frame wait for the next chunk."""

    def __init__(self, sample_rate: int, channels: int, start: int) -> None:
        import av

        self.sample_rate = sample_rate
        self.layout = "stereo" if channels == 2 else "mono"
        self.codec = av.CodecContext.create("aac", "w")
        self.codec.sample_rate = sample_rate
        self.codec.layout = self.layout
        self.codec.format = "fltp"
        self.codec.time_base = Fraction(1, sample_rate)
        self.codec.open()
        self.frame_size = self.codec.frame_size or 1024
        self._pending = np.zeros((channels, 0), dtype=np.float32)
        self._pts = start
        self._first = True

    def encode(self, samples: np.ndarray, last: bool) -> list:
        """The packets for ``samples [channels, N]``; with ``last``, also the rest of the encoder."""
        import av

        samples = np.concatenate([self._pending, samples], axis=1)
        usable = samples.shape[1] if last else samples.shape[1] - samples.shape[1] % self.frame_size
        packets = []
        for start in range(0, usable, self.frame_size):
            piece = np.ascontiguousarray(samples[:, start : start + self.frame_size])
            frame = av.AudioFrame.from_ndarray(piece, format="fltp", layout=self.layout)
            frame.sample_rate = self.sample_rate
            frame.pts = self._pts
            frame.time_base = self.codec.time_base
            self._pts += piece.shape[1]
            packets += self.codec.encode(frame)
        self._pending = np.ascontiguousarray(samples[:, usable:])
        if last:
            packets += self.codec.encode(None)
        if self._first and packets:
            # The first packet holds the encoder's priming samples, before the first input
            # sample. MPEG-TS cannot carry its negative time; without it, only the first
            # milliseconds of the stream decode less exactly.
            packets = packets[1:]
            self._first = False
        return packets

    def flush(self) -> list:
        """The packets of the samples that the encoder still holds."""
        return self.encode(np.zeros((self._pending.shape[0], 0), dtype=np.float32), last=True)


class HlsStream:
    """The segments and playlist of one session, in a temporary directory.

    ``max_bytes`` limits the disk space of the segments: the chunk that reaches it ends
    the stream, and later chunks raise ``StreamFull``.
    """

    def __init__(self, max_bytes: Optional[int] = None) -> None:
        self.directory = Path(tempfile.mkdtemp(prefix="xdit-hls-"))
        self._max_bytes = max_bytes
        self._bytes = 0
        self._durations: List[float] = []
        self._frames_written = 0
        self._seconds_written = 0.0
        self._audio: Optional[_AudioTrack] = None
        self._ended = False
        self._full = False
        self._lock = threading.Lock()
        self._write_playlist()

    @property
    def segments(self) -> int:
        return len(self._durations)

    @property
    def ended(self) -> bool:
        return self._ended

    @property
    def full(self) -> bool:
        """Whether the stream ended because its segments reached ``max_bytes``."""
        return self._full

    def append(
        self,
        frames: np.ndarray,
        fps: float,
        last: bool = False,
        audio: Optional[np.ndarray] = None,
        sample_rate: Optional[int] = None,
    ) -> List[Path]:
        """Encode ``frames [T, H, W, 3]`` (and ``audio [channels, samples]``) as the next segments."""
        frames = _to_uint8(frames)
        if frames.ndim != 4 or frames.shape[0] == 0 or frames.shape[-1] != 3:
            raise ValueError(f"A chunk has frames [T, H, W, 3] with T >= 1, got {frames.shape}")
        if not fps > 0:
            raise ValueError(f"A chunk needs a positive frame rate, got {fps}")
        if audio is not None and not sample_rate:
            raise ValueError("Audio needs its sample rate")
        if self._ended:
            raise StreamFull("The stream has ended")
        count, height, width, _ = frames.shape
        # yuv420p needs even sizes.
        frames = frames[:, : height - height % 2, : width - width % 2]

        audio_packets = []
        if audio is not None:
            samples = np.atleast_2d(np.asarray(audio, dtype=np.float32))[:2]
            samples = np.ascontiguousarray(np.clip(samples, -1.0, 1.0))
            if self._audio is None:
                # The audio starts with the video of this chunk.
                start = round(self._seconds_written * int(sample_rate))
                self._audio = _AudioTrack(int(sample_rate), samples.shape[0], start)
            audio_packets = self._audio.encode(samples, last)
        elif last and self._audio is not None:
            audio_packets = self._audio.flush()

        paths = []
        first_frame = 0
        lengths = _segment_lengths(count, fps)
        for number, length in enumerate(lengths):
            end_s = self._seconds_written + length / fps
            if number == len(lengths) - 1:
                here, audio_packets = audio_packets, []
            else:
                here = [packet for packet in audio_packets if _seconds(packet) < end_s]
                audio_packets = audio_packets[len(here) :]
            paths.append(self._write_segment(frames[first_frame : first_frame + length], fps, here))
            first_frame += length
            with self._lock:
                self._frames_written += length
                self._seconds_written = end_s
                self._durations.append(length / fps)
                self._write_playlist()
        with self._lock:
            self._full = not last and self._max_bytes is not None and self._bytes >= self._max_bytes
            self._ended = last or self._full
            self._write_playlist()
        return paths

    def _write_segment(self, frames: np.ndarray, fps: float, audio_packets: list) -> Path:
        import av

        from xfuser.core.utils.video_utils import _select_video_codec

        rate = Fraction(fps).limit_denominator(1001)
        path = self.directory / segment_name(len(self._durations))
        partial = path.with_name(f".{path.name}.part")
        try:
            self._encode_segment(av, _select_video_codec(av), partial, frames, rate, audio_packets)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        os.replace(partial, path)
        self._bytes += path.stat().st_size
        return path

    def _encode_segment(self, av, codec: str, path: Path, frames: np.ndarray, rate: Fraction, audio_packets: list):
        with av.open(str(path), mode="w", format="mpegts") as container:
            # Every stream is added before the first packet: the muxer writes its header then.
            # Without B-frames, no frame is decoded before it is shown, so no time is negative.
            stream = container.add_stream(codec, rate=rate, options={"bf": "0"})
            stream.width, stream.height = frames.shape[2], frames.shape[1]
            stream.pix_fmt = "yuv420p"
            stream.time_base = 1 / rate
            audio_stream = None
            if audio_packets:
                track = self._audio
                audio_stream = container.add_stream("aac", rate=track.sample_rate, layout=track.layout)
                audio_stream.time_base = Fraction(1, track.sample_rate)
            packets = []
            for offset, frame in enumerate(frames):
                video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
                # Timestamps continue across segments, so players see one continuous stream.
                video_frame.pts = self._frames_written + offset
                video_frame.time_base = 1 / rate
                packets += stream.encode(video_frame)
            packets += stream.encode()
            for packet in audio_packets:
                packet.stream = audio_stream
            # Video and audio go into the segment in time order.
            for packet in sorted(packets + audio_packets, key=_seconds):
                container.mux(packet)

    def end(self) -> None:
        with self._lock:
            self._ended = True
            self._write_playlist()

    def _write_playlist(self) -> None:
        lines = [
            "#EXTM3U",
            "#EXT-X-VERSION:3",
            "#EXT-X-PLAYLIST-TYPE:EVENT",
            f"#EXT-X-TARGETDURATION:{TARGET_DURATION_S}",
            "#EXT-X-MEDIA-SEQUENCE:0",
        ]
        for index, duration in enumerate(self._durations):
            lines += [f"#EXTINF:{duration:.3f},", segment_name(index)]
        if self._ended:
            lines.append("#EXT-X-ENDLIST")
        temporary = self.directory / f".{PLAYLIST}"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(self.directory / PLAYLIST)

    def file(self, name: str) -> Optional[Path]:
        """The path of the playlist or of a segment of this stream; None for any other name."""
        if name != PLAYLIST and not _SEGMENT_NAME.fullmatch(name):
            return None
        path = self.directory / name
        if path.resolve().parent != self.directory.resolve():
            return None
        return path

    def remove(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)
