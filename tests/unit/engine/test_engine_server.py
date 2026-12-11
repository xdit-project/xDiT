"""The HTTP server, with a fake engine in place of the model ranks."""

import threading
import numpy as np
import pytest
from pydantic import Field

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from xfuser.config.v2.schema import load_config  # noqa: E402
from xfuser.engine.engine import CloseSession, EngineError, Infer, OpenSession, Step  # noqa: E402
from xfuser.engine.server import Dispatcher, create_app  # noqa: E402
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


class FakeEngine:
    """Runs commands in this process, as the engine does on rank 0."""

    interface = INTERFACE

    def __init__(self):
        self.sessions = {}
        self.commands = []

    def submit(self, command):
        self.commands.append(type(command).__name__)
        if isinstance(command, Infer):
            return self._output(command.request, 1.0)
        if isinstance(command, OpenSession):
            self.sessions[command.session_id] = command.options.gain
            return command.session_id
        if isinstance(command, Step):
            if command.session_id not in self.sessions:
                raise EngineError(f"rank 1: KeyError: No open session {command.session_id}")
            return self._output(command.request, self.sessions[command.session_id])
        if isinstance(command, CloseSession):
            del self.sessions[command.session_id]
        return None

    def idle_sessions(self, timeout_s):
        return []

    @staticmethod
    def _output(request, gain):
        actions = request.state.numpy()[None, :] * gain
        output = ModelOutput(items=[ActionChunkOutput("actions", actions, 0.1, ("a", "b"), ("1", "1"))])
        output.metadata["time_s"] = 0.0
        return output


@pytest.fixture
def client():
    config = load_config({"model": "test/echo", "serve": {"max_sessions": 1, "heartbeat_s": 0.05}})
    engine = FakeEngine()
    dispatcher = Dispatcher(engine, config)
    dispatcher.status = "ready"
    thread = threading.Thread(target=dispatcher.run, daemon=True)
    thread.start()
    with TestClient(create_app(dispatcher, config)) as test_client:
        test_client.engine = engine
        yield test_client
    dispatcher.stop()
    thread.join(timeout=5)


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
    session_id = client.post("/v1/sessions", json={}).json()["session_id"]
    client.engine.sessions.clear()  # the ranks lost the session
    response = client.post(f"/v1/sessions/{session_id}/step", json={"state": [0.0, 0.0]})
    assert response.status_code == 500
    assert "rank 1: KeyError" in response.text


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
