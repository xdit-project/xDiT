"""Streaming in xdit serve: HLS output of session steps, live stepping, queued prompts, viewer."""

import threading
import time
from typing import Optional

import numpy as np
import pytest
from pydantic import Field

pytest.importorskip("fastapi")
pytest.importorskip("av")
from fastapi.testclient import TestClient  # noqa: E402

from xfuser.config.v2.schema import load_config  # noqa: E402
from xfuser.engine.engine import CloseSession, Infer, OpenSession, Step  # noqa: E402
from xfuser.engine.server import Dispatcher, create_app  # noqa: E402
from xfuser.interface.contract import ModelInterface, OutputSpec  # noqa: E402
from xfuser.interface.fields import ArrayInput, array_field  # noqa: E402
from xfuser.interface.outputs import AudioOutput, ModelOutput, VideoOutput  # noqa: E402
from xfuser.interface.request import Request  # noqa: E402

CHUNKS = 3


class Generate(Request):
    """A clip."""

    prompt: str = Field(description="Prompt.")


class Next(Request):
    """The next chunk."""

    prompt: Optional[str] = Field(None, description="New prompt.")


class NeedsInput(Request):
    """A step that needs an observation."""

    state: ArrayInput = array_field("State.", shape=(2,), unit="1")


def _interface(step_type):
    return ModelInterface(
        summary="Fake video stream.",
        request_type=Generate,
        outputs=(OutputSpec("video", VideoOutput, "Chunk."),),
        session_type=Generate,
        step_type=step_type,
    )


class FakeVideoEngine:
    """Returns a 4-frame chunk per step and records the prompt of each step."""

    def __init__(self, step_type=Next, audio=False):
        self.audio = audio
        self.interface = _interface(step_type)
        self.model_cls = None
        self.sessions = {}
        self.prompts = []

    def submit(self, command):
        if isinstance(command, OpenSession):
            self.sessions[command.session_id] = 0
            return command.session_id
        if isinstance(command, Step):
            done = self.sessions[command.session_id] + 1
            self.sessions[command.session_id] = done
            self.prompts.append(getattr(command.request, "prompt", None))
            frames = np.full((4, 32, 48, 3), 40 * done, dtype=np.uint8)
            items = [VideoOutput("video", frames, fps=8.0)]
            if self.audio:
                tone = np.sin(np.linspace(0, 200 * np.pi, 8000, dtype=np.float32)) * 0.2
                items.append(AudioOutput("audio", np.stack([tone, tone]), 16000))
            output = ModelOutput(items=items, metadata={"chunk": done - 1, "last": done == CHUNKS})
            output.metadata["time_s"] = 0.0
            return output
        if isinstance(command, CloseSession):
            self.sessions.pop(command.session_id, None)
        if isinstance(command, Infer):
            raise NotImplementedError
        return None

    def idle_sessions(self, timeout_s):
        return []


def _client(engine):
    config = load_config({"model": "test/stream", "serve": {"heartbeat_s": 60}})
    dispatcher = Dispatcher(engine, config)
    dispatcher.status = "ready"
    thread = threading.Thread(target=dispatcher.run, daemon=True)
    thread.start()
    return TestClient(create_app(dispatcher, config)), dispatcher, thread


@pytest.fixture
def served():
    engine = FakeVideoEngine()
    client, dispatcher, thread = _client(engine)
    with client:
        yield client, engine
    dispatcher.stop()
    thread.join(timeout=5)


def _wait_done(client, session_id):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = client.get(f"/v1/sessions/{session_id}").json()
        if status["done"]:
            return status
        time.sleep(0.05)
    raise AssertionError(f"the stream did not finish: {status}")


def test_live_stream_writes_an_hls_playlist_that_ends(served):
    client, engine = served
    session_id = client.post("/v1/sessions", json={"prompt": "a fox"}).json()["session_id"]
    client.post(f"/v1/sessions/{session_id}/prompt", json={"prompt": "the fox sits"})

    assert client.post(f"/v1/sessions/{session_id}/live", json={"live": True}).status_code == 200
    status = _wait_done(client, session_id)

    assert status["segments"] == CHUNKS and status["live"] is False and status["prompt"] == "the fox sits"
    # The queued prompt goes with the next step only.
    assert engine.prompts == ["the fox sits", None, None]
    playlist = client.get(f"/v1/sessions/{session_id}/stream.m3u8")
    assert playlist.headers["content-type"].startswith("application/vnd.apple.mpegurl")
    lines = playlist.text.splitlines()
    assert lines.count("#EXTINF:0.500,") == CHUNKS and lines[-1] == "#EXT-X-ENDLIST"
    segment = client.get(f"/v1/sessions/{session_id}/segment_00002.ts")
    assert segment.status_code == 200 and segment.content[:1] == b"\x47"  # MPEG-TS sync byte
    assert client.post(f"/v1/sessions/{session_id}/live", json={"live": True}).status_code == 409


def test_manual_steps_also_feed_the_stream_and_closing_removes_it(served):
    client, _ = served
    session_id = client.post("/v1/sessions", json={"prompt": "a fox"}).json()["session_id"]
    client.post(f"/v1/sessions/{session_id}/step", json={})
    playlist = client.get(f"/v1/sessions/{session_id}/stream.m3u8").text
    assert "segment_00000.ts" in playlist and "#EXT-X-ENDLIST" not in playlist
    assert client.get(f"/v1/sessions/{session_id}/../secrets").status_code == 404
    client.delete(f"/v1/sessions/{session_id}")
    assert client.get(f"/v1/sessions/{session_id}/stream.m3u8").status_code == 404


def test_viewer_page_and_its_config(served):
    client, _ = served
    page = client.get("/")
    assert page.status_code == 200 and "xDiT stream viewer" in page.text
    config = client.get("/v1/viewer/config").json()
    assert config["steering"] is True and config["live"] is True


def test_steps_that_need_inputs_cannot_run_live():
    engine = FakeVideoEngine(step_type=NeedsInput)
    client, dispatcher, thread = _client(engine)
    with client:
        session_id = client.post("/v1/sessions", json={"prompt": "a fox"}).json()["session_id"]
        assert client.post(f"/v1/sessions/{session_id}/live", json={"live": True}).status_code == 400
        assert client.post(f"/v1/sessions/{session_id}/prompt", json={"prompt": "x"}).status_code == 400
    dispatcher.stop()
    thread.join(timeout=5)


def test_audio_goes_into_the_segments(tmp_path):
    import av

    engine = FakeVideoEngine(audio=True)
    client, dispatcher, thread = _client(engine)
    with client:
        session_id = client.post("/v1/sessions", json={"prompt": "a fox"}).json()["session_id"]
        client.post(f"/v1/sessions/{session_id}/live", json={"live": True})
        _wait_done(client, session_id)
        segment = tmp_path / "segment.ts"
        segment.write_bytes(client.get(f"/v1/sessions/{session_id}/segment_00001.ts").content)
    dispatcher.stop()
    thread.join(timeout=5)

    with av.open(str(segment)) as container:
        kinds = sorted(stream.type for stream in container.streams)
        audio_stream = container.streams.audio[0]
        assert kinds == ["audio", "video"]
        assert audio_stream.codec_context.sample_rate == 16000 and audio_stream.codec_context.channels == 2
