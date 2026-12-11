"""The HTTP server, with a fake engine in place of the model ranks."""

import json
import socket
import threading
import time

import numpy as np
import pytest
from pydantic import Field

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from xfuser.config.v2.schema import load_config  # noqa: E402
from xfuser.engine.engine import CloseSession, EngineError, Infer, OpenSession, Step  # noqa: E402
from xfuser.engine.server import Dispatcher, ServerUnavailable, _bind, create_app  # noqa: E402
from xfuser.interface.arrays import decode_array  # noqa: E402
from xfuser.interface.contract import ModelInterface, OutputSpec  # noqa: E402
from xfuser.interface.fields import ArrayInput, array_field  # noqa: E402
from xfuser.interface.outputs import ActionChunkOutput, ModelOutput  # noqa: E402
from xfuser.interface.request import Request  # noqa: E402


class Observe(Request):
    """One observation."""

    state: ArrayInput = array_field("Current state.", shape=(2,), unit="1")


class Options(Request):
    """Session options."""

    gain: float = Field(1.0, description="Gain applied to every action.")


INTERFACE = ModelInterface(
    summary="Echoes the state as an action.",
    request_type=Observe,
    outputs=(OutputSpec("actions", ActionChunkOutput, "The state times the gain."),),
    session_type=Options,
    step_type=Observe,
)


# A request with this state makes the fake model fail on one rank.
FAILING_STATE = [9.0, 9.0]


class FakeEngine:
    """Runs commands in this process, as the engine does on rank 0."""

    interface = INTERFACE

    def __init__(self):
        self.sessions = {}
        self.last_used = {}
        self.commands = []

    def submit(self, command):
        self.commands.append(type(command).__name__)
        if isinstance(command, (Infer, Step)) and command.request.state.numpy().tolist() == FAILING_STATE:
            raise EngineError("rank 1: RuntimeError: the model failed")
        if isinstance(command, Infer):
            return self._output(command.request, 1.0)
        if isinstance(command, OpenSession):
            self.sessions[command.session_id] = command.options.gain
            self.last_used[command.session_id] = time.monotonic()
            return command.session_id
        if isinstance(command, Step):
            self.last_used[command.session_id] = time.monotonic()
            return self._output(command.request, self.sessions[command.session_id])
        if isinstance(command, CloseSession):
            del self.sessions[command.session_id]
            self.last_used.pop(command.session_id, None)
        return None

    def idle_sessions(self, timeout_s):
        now = time.monotonic()
        return [session_id for session_id, used in self.last_used.items() if now - used > timeout_s]

    @staticmethod
    def _output(request, gain):
        actions = request.state.numpy()[None, :] * gain
        output = ModelOutput(items=[ActionChunkOutput("actions", actions, 0.1, ("a", "b"), ("1", "1"))])
        output.metadata["time_s"] = 0.0
        return output


def _serve(**serve):
    config = load_config({"model": "test/echo", "serve": {"max_sessions": 1, "heartbeat_s": 0.05, **serve}})
    engine = FakeEngine()
    dispatcher = Dispatcher(engine, config)
    dispatcher.start()
    thread = threading.Thread(target=dispatcher.run, daemon=True)
    thread.start()
    test_client = TestClient(create_app(dispatcher, config))
    test_client.engine = engine
    return test_client, dispatcher, thread


@pytest.fixture
def client():
    test_client, dispatcher, thread = _serve()
    with test_client:
        yield test_client
    dispatcher.stop()
    thread.join(timeout=5)


def _state(values):
    return INTERFACE.request_type.parse({"state": values})


def _calls(engine):
    """The commands that the engine ran, without the heartbeats of the idle dispatcher."""
    return [command for command in engine.commands if command != "Heartbeat"]


def _wait_queued(dispatcher, count):
    deadline = time.monotonic() + 5
    while dispatcher._queue.qsize() < count and time.monotonic() < deadline:
        time.sleep(0.01)
    assert dispatcher._queue.qsize() == count


def _actions(response):
    assert response.status_code == 200, response.text
    return decode_array(response.json()["outputs"]["actions"]["actions"])


def test_infer_returns_typed_outputs(client):
    np.testing.assert_array_equal(_actions(client.post("/v1/infer", json={"state": [1.0, 2.0]})), [[1.0, 2.0]])


def test_invalid_request_is_a_422_with_the_field(client):
    response = client.post("/v1/infer", json={"state": [1.0, 2.0, 3.0]})
    assert response.status_code == 422
    assert "state: expected shape (2,)" in response.text


def test_paths_are_refused_by_default(client, tmp_path):
    np.save(tmp_path / "state.npy", np.zeros(2))
    response = client.post("/v1/infer", json={"state": str(tmp_path / "state.npy")})
    assert response.status_code == 422
    assert "File paths are not allowed" in response.text


def test_session_lifecycle_and_limit(client):
    session_id = client.post("/v1/sessions", json={"gain": 3.0}).json()["session_id"]
    np.testing.assert_array_equal(
        _actions(client.post(f"/v1/sessions/{session_id}/step", json={"state": [1.0, 1.0]})), [[3.0, 3.0]]
    )
    assert client.post("/v1/sessions", json={}).status_code == 429
    assert client.delete(f"/v1/sessions/{session_id}").status_code == 200
    assert client.post(f"/v1/sessions/{session_id}/step", json={"state": [1.0, 1.0]}).status_code == 404
    assert client.post("/v1/sessions", json={}).status_code == 200


def test_engine_errors_are_a_500_with_the_rank_message(client):
    response = client.post("/v1/infer", json={"state": FAILING_STATE})
    assert response.status_code == 500
    assert "rank 1: RuntimeError: the model failed" in response.text
    # The server keeps working.
    assert client.post("/v1/infer", json={"state": [1.0, 2.0]}).status_code == 200


def test_a_session_that_is_not_open_is_a_404_and_never_reaches_the_ranks(client):
    session_id = client.post("/v1/sessions", json={}).json()["session_id"]
    client.engine.sessions.clear()  # closed on the ranks, for example after its idle timeout
    assert client.post(f"/v1/sessions/{session_id}/step", json={"state": [0.0, 0.0]}).status_code == 404
    assert client.delete(f"/v1/sessions/{session_id}").status_code == 404
    assert _calls(client.engine) == ["OpenSession"]
    # The slot is free again.
    session_id = client.post("/v1/sessions", json={}).json()["session_id"]
    assert client.delete(f"/v1/sessions/{session_id}").status_code == 200
    assert client.delete(f"/v1/sessions/{session_id}").status_code == 404


def test_schema_and_health(client):
    assert client.get("/health").json() == {"status": "ready"}
    schema = client.get("/v1/models/test/echo/schema").json()
    assert set(schema["requests"]) == {"request", "session", "step"}
    assert schema["outputs"][0]["kind"] == "action_chunk"


def test_idle_dispatcher_sends_heartbeats(client):
    import time

    deadline = time.monotonic() + 5
    while "Heartbeat" not in client.engine.commands and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "Heartbeat" in client.engine.commands


def test_calls_get_a_503_before_the_server_is_ready_and_while_it_stops():
    config = load_config({"model": "test/echo"})
    dispatcher = Dispatcher(FakeEngine(), config)
    with TestClient(create_app(dispatcher, config)) as client:
        assert client.get("/health").json() == {"status": "loading"}
        response = client.post("/v1/infer", json={"state": [1.0, 2.0]})
        assert response.status_code == 503 and "loading" in response.text
        assert client.post("/v1/sessions", json={}).status_code == 503
        dispatcher.stop()
        dispatcher.start()  # a stop wins over a later start
        health = client.get("/health")
        assert health.status_code == 503 and health.json() == {"status": "stopping"}
        assert client.post("/v1/infer", json={"state": [1.0, 2.0]}).status_code == 503


def test_a_stop_fails_the_calls_that_still_wait():
    engine = FakeEngine()
    dispatcher = Dispatcher(engine, load_config({"model": "test/echo"}))
    dispatcher.start()
    errors = []

    def call():
        try:
            dispatcher.call(Infer(_state([1.0, 2.0])))
        except ServerUnavailable as e:
            errors.append(str(e))

    callers = [threading.Thread(target=call) for _ in range(3)]
    for caller in callers:
        caller.start()
    _wait_queued(dispatcher, 3)

    dispatcher.stop()
    dispatcher.run()

    for caller in callers:
        caller.join(timeout=5)
    assert errors == ["The server is stopping"] * 3 and engine.commands == []


def test_an_interrupt_reaches_the_waiting_call_and_ends_the_dispatcher():
    class InterruptedEngine(FakeEngine):
        def submit(self, command):
            raise KeyboardInterrupt

    dispatcher = Dispatcher(InterruptedEngine(), load_config({"model": "test/echo"}))
    dispatcher.start()
    raised = []

    def call():
        try:
            dispatcher.call(Infer(_state([1.0, 2.0])))
        except BaseException as e:
            raised.append(type(e).__name__)

    caller = threading.Thread(target=call)
    caller.start()
    _wait_queued(dispatcher, 1)

    with pytest.raises(KeyboardInterrupt):
        dispatcher.run()

    caller.join(timeout=5)
    assert raised == ["KeyboardInterrupt"]


def test_idle_sessions_close_while_other_calls_keep_coming():
    client, dispatcher, thread = _serve(session_idle_timeout_s=0.3)
    with client:
        session_id = client.post("/v1/sessions", json={}).json()["session_id"]
        deadline = time.monotonic() + 5
        while session_id in client.engine.sessions and time.monotonic() < deadline:
            assert client.post("/v1/infer", json={"state": [1.0, 2.0]}).status_code == 200
        assert session_id not in client.engine.sessions
        assert client.post(f"/v1/sessions/{session_id}/step", json={"state": [0.0, 0.0]}).status_code == 404
        assert client.post("/v1/sessions", json={}).status_code == 200
    dispatcher.stop()
    thread.join(timeout=5)


def test_a_stop_during_warmup_ends_it_after_the_current_call():
    class Model:
        @classmethod
        def example_request(cls, directory):
            return [{"state": [1.0, 2.0]}] * 3

    engine = FakeEngine()
    engine.model_cls = Model
    dispatcher = Dispatcher(engine, load_config({"model": "test/echo"}))
    submit = engine.submit

    def submit_and_stop(command):
        dispatcher.stop()  # as SIGTERM does during the first warmup call
        return submit(command)

    engine.submit = submit_and_stop
    dispatcher.warmup()

    assert engine.commands == ["Infer"]
    dispatcher.start()
    assert dispatcher.status == "stopping"


def test_an_address_in_use_is_an_error_before_the_model_loads():
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(OSError, match=f"cannot listen on 127.0.0.1:{port}"):
            _bind("127.0.0.1", port)


def test_the_client_closes_the_session_of_an_episode_that_fails(client, tmp_path, monkeypatch):
    from xfuser.engine import client as replay
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    model = type("Echo", (), {"config_versions": frozenset({2}), "interface": INTERFACE})
    monkeypatch.setitem(MODEL_REGISTRY, "test/echo", model)

    def post(url, body, method="POST"):
        response = client.request(method, url.removeprefix("http://server"), json=body)
        if response.status_code >= 400:
            raise RuntimeError(f"{method} {url}: {response.status_code} {response.text}")
        return response.json()

    monkeypatch.setattr(replay, "_post", post)
    request = tmp_path / "episode.json"
    request.write_text(json.dumps({"session": {}, "steps": [{"state": [1.0, 1.0]}, {"state": FAILING_STATE}]}))

    with pytest.raises(RuntimeError, match="500"):
        replay.main(["--url", "http://server", "--model", "test/echo", "--request", str(request)])

    assert client.engine.sessions == {}
    assert _calls(client.engine) == ["OpenSession", "Step", "Step", "CloseSession"]
