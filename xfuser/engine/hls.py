"""HLS output of a video stream: one MPEG-TS segment per chunk and a growing playlist.

A session whose steps return video gets a playlist of type EVENT: it keeps every segment
from the start, grows while the session generates, and ends (``#EXT-X-ENDLIST``) when
the last chunk is written. Players such as VLC, Safari and hls.js read it while it grows
and wait when generation is slower than playback.
"""

import math
import shutil
import tempfile
import threading
from fractions import Fraction
from pathlib import Path
from typing import List, Optional

import numpy as np

PLAYLIST = "stream.m3u8"


def _to_uint8(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames)
    if frames.dtype != np.uint8:
        frames = (np.clip(frames, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return frames


class HlsStream:
    """The segments and playlist of one session, in a temporary directory."""

    def __init__(self) -> None:
        self.directory = Path(tempfile.mkdtemp(prefix="xdit-hls-"))
        self._durations: List[float] = []
        self._frames_written = 0
        self._samples_written = 0
        self._ended = False
        self._lock = threading.Lock()
        self._write_playlist()

    @property
    def segments(self) -> int:
        return len(self._durations)

    def append(
        self,
        frames: np.ndarray,
        fps: float,
        last: bool = False,
        audio: Optional[np.ndarray] = None,
        sample_rate: Optional[int] = None,
    ) -> Path:
        """Encode ``frames [T, H, W, 3]`` (and ``audio [channels, samples]``) as the next segment."""
        import av

        from xfuser.core.utils.video_utils import _select_video_codec

        frames = _to_uint8(frames)
        count, height, width, _ = frames.shape
        # yuv420p needs even sizes.
        frames = frames[:, : height - height % 2, : width - width % 2]
        index = len(self._durations)
        path = self.directory / f"segment_{index:05d}.ts"
        rate = Fraction(fps).limit_denominator(1001)
        with av.open(str(path), mode="w", format="mpegts") as container:
            # Every stream is added before the first packet: the muxer writes its header then.
            stream = container.add_stream(_select_video_codec(av), rate=rate)
            stream.width, stream.height = frames.shape[2], frames.shape[1]
            stream.pix_fmt = "yuv420p"
            stream.time_base = 1 / rate
            audio_stream = None
            if audio is not None:
                samples = np.atleast_2d(np.asarray(audio, dtype=np.float32))[:2]
                samples = np.ascontiguousarray(np.clip(samples, -1.0, 1.0))
                layout = "stereo" if samples.shape[0] == 2 else "mono"
                audio_stream = container.add_stream("aac", rate=int(sample_rate), layout=layout)
                audio_stream.time_base = Fraction(1, int(sample_rate))
            for offset, frame in enumerate(frames):
                video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
                # Timestamps continue across segments, so players see one continuous stream.
                video_frame.pts = self._frames_written + offset
                video_frame.time_base = 1 / rate
                container.mux(stream.encode(video_frame))
            container.mux(stream.encode())
            if audio_stream is not None:
                self._mux_audio(container, audio_stream, samples, layout, int(sample_rate))
        with self._lock:
            self._frames_written += count
            self._durations.append(count / fps)
            self._ended = self._ended or last
            self._write_playlist()
        return path

    def _mux_audio(self, container, stream, samples: np.ndarray, layout: str, sample_rate: int) -> None:
        import av

        # The AAC encoder takes frames of exactly frame_size samples; only the last may be shorter.
        frame_size = stream.codec_context.frame_size or 1024
        for start in range(0, samples.shape[1], frame_size):
            piece = np.ascontiguousarray(samples[:, start : start + frame_size])
            frame = av.AudioFrame.from_ndarray(piece, format="fltp", layout=layout)
            frame.sample_rate = sample_rate
            # Sample timestamps continue across segments, like the video timestamps.
            frame.pts = self._samples_written + start
            frame.time_base = Fraction(1, sample_rate)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
        self._samples_written += samples.shape[1]

    def end(self) -> None:
        with self._lock:
            self._ended = True
            self._write_playlist()

    def _write_playlist(self) -> None:
        target = max([1, *(math.ceil(duration) for duration in self._durations)])
        lines = [
            "#EXTM3U",
            "#EXT-X-VERSION:3",
            "#EXT-X-PLAYLIST-TYPE:EVENT",
            f"#EXT-X-TARGETDURATION:{target}",
            "#EXT-X-MEDIA-SEQUENCE:0",
        ]
        for index, duration in enumerate(self._durations):
            lines += [f"#EXTINF:{duration:.3f},", f"segment_{index:05d}.ts"]
        if self._ended:
            lines.append("#EXT-X-ENDLIST")
        temporary = self.directory / f".{PLAYLIST}"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(self.directory / PLAYLIST)

    def remove(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)
