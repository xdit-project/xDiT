"""HLS output of session streams: segments, playlist, file names, and continuous audio."""

import numpy as np
import pytest

av = pytest.importorskip("av")

from xfuser.engine.hls import PLAYLIST, TARGET_DURATION_S, HlsStream, StreamFull  # noqa: E402

SAMPLE_RATE = 16000


def _frames(count, value=40):
    return np.full((count, 32, 48, 3), value, dtype=np.uint8)


def _tone(seconds):
    samples = int(seconds * SAMPLE_RATE)
    tone = (0.2 * np.sin(np.arange(samples) * 2 * np.pi * 440 / SAMPLE_RATE)).astype(np.float32)
    return np.stack([tone, tone])


@pytest.fixture
def stream():
    stream = HlsStream()
    yield stream
    stream.remove()


def _playlist(stream):
    return (stream.directory / PLAYLIST).read_text().splitlines()


def test_a_long_chunk_becomes_segments_within_the_fixed_target_duration(stream):
    stream.append(_frames(4), fps=8.0)
    stream.append(_frames(40), fps=8.0, last=True)  # 5 seconds

    lines = _playlist(stream)
    durations = [float(line.split(":")[1].rstrip(",")) for line in lines if line.startswith("#EXTINF")]
    assert lines.count(f"#EXT-X-TARGETDURATION:{TARGET_DURATION_S}") == 1
    assert durations[0] == 0.5 and len(durations) == 4
    assert max(durations) <= TARGET_DURATION_S and sum(durations) == pytest.approx(5.5)
    assert lines[-1] == "#EXT-X-ENDLIST"
    # Each segment is complete under its final name; no partial file stays.
    names = sorted(path.name for path in stream.directory.iterdir())
    assert names == sorted([PLAYLIST] + [f"segment_{index:05d}.ts" for index in range(4)])


def test_chunks_without_frames_or_audio_without_a_rate_are_refused(stream):
    with pytest.raises(ValueError, match="T >= 1"):
        stream.append(_frames(0), fps=8.0)
    with pytest.raises(ValueError, match="sample rate"):
        stream.append(_frames(4), fps=8.0, audio=_tone(0.5))
    assert stream.segments == 0


def test_only_the_playlist_and_segment_names_name_files(stream):
    assert stream.file(PLAYLIST) == stream.directory / PLAYLIST
    assert stream.file("segment_00000.ts") == stream.directory / "segment_00000.ts"
    assert stream.file("segment_123456.ts") is not None
    for name in (
        "../stream.m3u8",
        "segment_00000.ts/../../secret",
        "segment_..\\secret.ts",
        "segment_00000.ts\x00",
        "segment_0000.ts",
        "segment_０００００.ts",
        ".stream.m3u8",
        ".segment_00000.ts.part",
    ):
        assert stream.file(name) is None, name


def test_a_stream_ends_when_its_segments_reach_the_disk_limit():
    stream = HlsStream(max_bytes=1)
    try:
        stream.append(_frames(4), fps=8.0)
        assert stream.ended and stream.full and _playlist(stream)[-1] == "#EXT-X-ENDLIST"
        with pytest.raises(StreamFull):
            stream.append(_frames(4), fps=8.0)
        assert stream.segments == 1
    finally:
        stream.remove()


def _audio_frames(stream):
    """(start, samples) of each decoded audio frame of the stream, in seconds and samples, segment by segment."""
    decoded = []
    for index in range(stream.segments):
        with av.open(str(stream.directory / f"segment_{index:05d}.ts")) as container:
            assert sorted(s.type for s in container.streams) == ["audio", "video"]
            for frame in container.decode(audio=0):
                decoded.append((frame.time, frame.samples))
    return decoded


def test_audio_continues_across_segments_without_gaps_or_repeats(stream):
    chunks = 3
    for chunk in range(chunks):
        stream.append(_frames(4), fps=8.0, last=chunk == chunks - 1, audio=_tone(0.5), sample_rate=SAMPLE_RATE)

    decoded = _audio_frames(stream)

    for (start, samples), (next_start, _) in zip(decoded, decoded[1:]):
        assert next_start == pytest.approx(start + samples / SAMPLE_RATE, abs=1.5 / SAMPLE_RATE)
    # One encoder for the stream: no priming or padding at each segment boundary.
    total = sum(samples for _, samples in decoded)
    assert chunks * 0.5 * SAMPLE_RATE <= total < chunks * 0.5 * SAMPLE_RATE + 2 * 1024
