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
from xfuser.engine import hls  # noqa: E402
from xfuser.engine.engine import CloseSession, EngineError, Infer, OpenSession, Step  # noqa: E402
from xfuser.engine.server import POLL_S, Dispatcher, _example_session, create_app  # noqa: E402
from xfuser.interface.contract import ModelInterface, OutputSpec  # noqa: E402
from xfuser.interface.fields import ArrayInput, ImageInput, array_field  # noqa: E402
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
    """Returns a 4-frame chunk per step and records the prompt and the time of each step.

    With ``chunks`` None, the stream never ends. ``fail_next`` makes the next step fail.
    """

    def __init__(self, step_type=Next, audio=False, chunks=CHUNKS):
        self.audio = audio
        self.chunks = chunks
        self.interface = _interface(step_type)
        self.model_cls = None
        self.sessions = {}
        self.last_used = {}
        self.prompts = []
        self.step_times = []
        self.fail_next = False

    def submit(self, command):
        if isinstance(command, OpenSession):
            self.sessions[command.session_id] = 0
            self.last_used[command.session_id] = time.monotonic()
            return command.session_id
        if isinstance(command, Step):
            if self.fail_next:
                self.fail_next = False
                raise EngineError("rank 1: RuntimeError: the step failed")
            done = self.sessions[command.session_id] + 1
            self.sessions[command.session_id] = done
            self.last_used[command.session_id] = time.monotonic()
            self.prompts.append(getattr(command.request, "prompt", None))
            self.step_times.append(time.monotonic())
            frames = np.full((4, 32, 48, 3), 40 * (done % 6), dtype=np.uint8)
            items = [VideoOutput("video", frames, fps=8.0)]
            if self.audio:
                tone = np.sin(np.linspace(0, 200 * np.pi, 8000, dtype=np.float32)) * 0.2
                items.append(AudioOutput("audio", np.stack([tone, tone]), 16000))
            output = ModelOutput(items=items, metadata={"chunk": done - 1, "last": done == self.chunks})
            output.metadata["time_s"] = 0.0
            return output
        if isinstance(command, CloseSession):
            self.sessions.pop(command.session_id, None)
            self.last_used.pop(command.session_id, None)
        if isinstance(command, Infer):
            raise NotImplementedError
        return None

    def idle_sessions(self, timeout_s):
        now = time.monotonic()
        return [session_id for session_id, used in self.last_used.items() if now - used > timeout_s]


def _client(engine, raise_server_exceptions=True, **serve):
    config = load_config({"model": "test/stream", "serve": {"heartbeat_s": 60, **serve}})
    dispatcher = Dispatcher(engine, config)
    dispatcher.start()
    thread = threading.Thread(target=dispatcher.run, daemon=True)
    thread.start()
    client = TestClient(create_app(dispatcher, config), raise_server_exceptions=raise_server_exceptions)
    return client, dispatcher, thread


def _open(client, prompt="a fox"):
    response = client.post("/v1/sessions", json={"prompt": prompt})
    assert response.status_code == 200, response.text
    return response.json()["session_id"]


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

    assert status["chunks"] == status["segments"] == CHUNKS
    assert status["live"] is False and status["prompt"] == "the fox sits" and status["error"] is None
    # The queued prompt goes with the next step only.
    assert engine.prompts == ["the fox sits", None, None]
    playlist = client.get(f"/v1/sessions/{session_id}/stream.m3u8")
    assert playlist.headers["content-type"].startswith("application/vnd.apple.mpegurl")
    lines = playlist.text.splitlines()
    assert lines.count("#EXTINF:0.500,") == CHUNKS and lines[-1] == "#EXT-X-ENDLIST"
    assert f"#EXT-X-TARGETDURATION:{hls.TARGET_DURATION_S}" in lines
    segment = client.get(f"/v1/sessions/{session_id}/segment_00002.ts")
    assert segment.status_code == 200 and segment.content[:1] == b"\x47"  # MPEG-TS sync byte
    assert client.post(f"/v1/sessions/{session_id}/live", json={"live": True}).status_code == 409


def test_manual_steps_also_feed_the_stream_and_closing_removes_it(served):
    client, _ = served
    session_id = _open(client)
    assert client.get(f"/v1/sessions/{session_id}").json()["prompt"] == "a fox"
    client.post(f"/v1/sessions/{session_id}/step", json={})
    playlist = client.get(f"/v1/sessions/{session_id}/stream.m3u8").text
    assert "segment_00000.ts" in playlist and "#EXT-X-ENDLIST" not in playlist
    # Names that reach the handler but name no file of the stream.
    for name in ("segment_00000.ts%00", "segment_..%5Csecrets.ts", ".stream.m3u8", "segment_0.ts"):
        assert client.get(f"/v1/sessions/{session_id}/{name}").status_code == 404, name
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


def test_live_steps_follow_each_other_without_waiting():
    engine = FakeVideoEngine(chunks=6)
    client, dispatcher, thread = _client(engine)
    with client:
        session_id = _open(client)
        client.post(f"/v1/sessions/{session_id}/live", json={"live": True})
        _wait_done(client, session_id)
    dispatcher.stop()
    thread.join(timeout=5)

    assert max(np.diff(engine.step_times)) < POLL_S / 2


def test_a_queued_prompt_goes_with_one_step_and_comes_back_when_that_step_fails(served):
    client, engine = served
    session_id = _open(client)
    assert client.post(f"/v1/sessions/{session_id}/prompt", json={"prompt": "the fox sits"}).status_code == 200
    # A step that sets its own prompt leaves the queued prompt for the next step.
    client.post(f"/v1/sessions/{session_id}/step", json={"prompt": "the fox runs"})
    engine.fail_next = True
    assert client.post(f"/v1/sessions/{session_id}/step", json={}).status_code == 500
    assert client.get(f"/v1/sessions/{session_id}").json()["pending_prompt"] == "the fox sits"
    client.post(f"/v1/sessions/{session_id}/step", json={})
    client.post(f"/v1/sessions/{session_id}/step", json={})

    assert engine.prompts == ["the fox runs", "the fox sits", None]
    status = client.get(f"/v1/sessions/{session_id}").json()
    assert status["pending_prompt"] is None and status["prompt"] == "the fox sits"


@pytest.mark.parametrize(
    "path, body",
    [
        ("live", {"live": "maybe"}),
        ("live", {"live": True, "speed": 2}),
        ("prompt", {"prompt": "   "}),
        ("prompt", {"prompt": 3}),
        ("prompt", {}),
    ],
)
def test_live_and_prompt_bodies_are_validated(served, path, body):
    client, _ = served
    session_id = _open(client)
    assert client.post(f"/v1/sessions/{session_id}/{path}", json=body).status_code == 422


def test_live_false_as_text_pauses(served):
    client, _ = served
    session_id = _open(client)
    assert client.post(f"/v1/sessions/{session_id}/live", json={"live": "false"}).json()["live"] is False


def test_a_session_whose_stream_cannot_be_made_is_not_opened(monkeypatch):
    engine = FakeVideoEngine()
    client, dispatcher, thread = _client(engine, raise_server_exceptions=False, max_sessions=1)

    def no_directory(self, max_bytes=None):
        raise OSError("No space left on device")

    with client:
        with monkeypatch.context() as patch:
            patch.setattr(hls.HlsStream, "__init__", no_directory)
            assert client.post("/v1/sessions", json={"prompt": "a fox"}).status_code == 500
        assert engine.sessions == {} and dispatcher.views() == {}
        # The session slot is free again.
        _open(client)
    dispatcher.stop()
    thread.join(timeout=5)


def test_a_stream_that_reaches_its_disk_limit_ends_with_an_error():
    engine = FakeVideoEngine()
    client, dispatcher, thread = _client(engine, stream_max_mb=1e-6)
    with client:
        session_id = _open(client)
        client.post(f"/v1/sessions/{session_id}/live", json={"live": True})
        status = _wait_done(client, session_id)
        assert status["segments"] == 1 and "stream_max_mb" in status["error"] and status["live"] is False
        assert client.get(f"/v1/sessions/{session_id}/stream.m3u8").text.splitlines()[-1] == "#EXT-X-ENDLIST"
        assert client.post(f"/v1/sessions/{session_id}/live", json={"live": True}).status_code == 409
    dispatcher.stop()
    thread.join(timeout=5)


def test_idle_sessions_close_while_another_session_runs_live():
    engine = FakeVideoEngine(chunks=None)
    client, dispatcher, thread = _client(engine, session_idle_timeout_s=0.3)
    with client:
        live = _open(client, "a fox")
        idle = _open(client, "a bird")
        idle_directory = dispatcher.view(idle).hls.directory
        client.post(f"/v1/sessions/{live}/live", json={"live": True})
        deadline = time.monotonic() + 10
        while dispatcher.has_session(idle) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert idle not in engine.sessions and not idle_directory.exists()
        assert client.get(f"/v1/sessions/{idle}").status_code == 404
        client.post(f"/v1/sessions/{live}/live", json={"live": False})
        assert client.get(f"/v1/sessions/{live}").json()["chunks"] > 0
    dispatcher.stop()
    thread.join(timeout=5)


def test_stopping_the_server_removes_the_streams():
    engine = FakeVideoEngine()
    client, dispatcher, thread = _client(engine)
    with client:
        session_id = _open(client)
        client.post(f"/v1/sessions/{session_id}/step", json={})
        directory = dispatcher.view(session_id).hls.directory
        assert (directory / "segment_00000.ts").exists()
    dispatcher.stop()
    thread.join(timeout=5)

    assert not directory.exists() and dispatcher.views() == {}


class GenerateFromImage(Request):
    """A clip from a first frame."""

    prompt: str = Field(description="Prompt.")
    image: Optional[ImageInput] = Field(None, description="First frame.")


def test_example_session_options_are_offered_unless_they_name_files():
    episode = {"session": {"prompt": "a forest path at dawn"}, "steps": [{}]}
    assert _example_session([episode], GenerateFromImage) == {"prompt": "a forest path at dawn"}
    with_file = {"session": {"prompt": "a fox", "image": "frame.png"}, "steps": [{}]}
    assert _example_session([with_file], GenerateFromImage) is None
    assert _example_session([{"prompt": "no episode"}], GenerateFromImage) is None
