"""`xdit serve`: an HTTP server in front of a v2 deployment.

Rank 0 runs the HTTP server in a background thread. Its main thread is the dispatcher:
it takes one command at a time from a queue, sends it to all ranks through the engine
and hands the result back to the waiting request. While idle it sends heartbeats and
closes sessions that have been idle too long. The other ranks run the engine's worker
loop.

Endpoints:

- ``GET /health``: ``{"status": "loading" | "warming" | "ready"}``; 503 until ready.
- ``GET /v1/models``: the served model, its summary and whether it has sessions.
- ``GET /v1/models/{name}/schema``: JSON Schema of the request types, and the outputs.
- ``POST /v1/infer``: one request; returns the outputs.
- ``POST /v1/sessions``: open a session with options; returns ``{"session_id": ...}``.
- ``POST /v1/sessions/{id}/step``: one call within a session; returns the outputs.
- ``DELETE /v1/sessions/{id}``: close a session.
"""

import concurrent.futures
import json
import os
import queue
import signal
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from xfuser.config.v2.schema import DeploymentConfig
from xfuser.core.utils.runner_utils import log
from xfuser.engine.engine import (
    CloseSession,
    EngineError,
    Heartbeat,
    InferenceEngine,
    Infer,
    OpenSession,
    Step,
)
from xfuser.engine.plan import build_plan

# The dispatcher checks this often for a stop request while idle.
POLL_S = 0.5
# Kept in step with xfuser.engine.cli, which sets it for the processes it starts.
SERVE_PIDFILE_ENV = "XDIT_SERVE_PIDFILE"


class Dispatcher:
    """Serializes commands from HTTP threads onto rank 0's main thread."""

    def __init__(self, engine: InferenceEngine, config: DeploymentConfig) -> None:
        self.engine = engine
        self.serve = config.serve
        self._queue: "queue.Queue" = queue.Queue()
        self._stopping = threading.Event()
        self.status = "loading"
        # Session ids that are open or being opened, as seen from the HTTP side.
        self._session_ids: set = set()
        self._session_lock = threading.Lock()

    # Called from HTTP threads.

    def call(self, command: Any) -> Any:
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._queue.put((command, future))
        return future.result()

    def reserve_session(self) -> str:
        with self._session_lock:
            if len(self._session_ids) >= self.serve.max_sessions:
                raise OverflowError(f"{self.serve.max_sessions} sessions are open; close one first")
            session_id = uuid.uuid4().hex
            self._session_ids.add(session_id)
            return session_id

    def release_session(self, session_id: str) -> None:
        with self._session_lock:
            self._session_ids.discard(session_id)

    def stop(self) -> None:
        self._stopping.set()

    # Runs on rank 0's main thread.

    def run(self) -> None:
        last_command = time.monotonic()
        while not self._stopping.is_set():
            try:
                command, future = self._queue.get(timeout=POLL_S)
            except queue.Empty:
                if time.monotonic() - last_command >= self.serve.heartbeat_s:
                    self._idle()
                    last_command = time.monotonic()
                continue
            last_command = time.monotonic()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(self.engine.submit(command))
            except BaseException as e:
                future.set_exception(e)

    def _idle(self) -> None:
        expired = self.engine.idle_sessions(self.serve.session_idle_timeout_s)
        for session_id in expired:
            log(f"Closing session {session_id}: idle for more than {self.serve.session_idle_timeout_s}s")
            try:
                self.engine.submit(CloseSession(session_id))
            except EngineError as e:
                log(f"Closing session {session_id} failed: {e}")
            self.release_session(session_id)
        if not expired:
            self.engine.submit(Heartbeat())

    def warmup(self) -> None:
        """Run the model's example request (and example episode) once."""
        self.status = "warming"
        with tempfile.TemporaryDirectory() as directory:
            data = self.engine.model_cls.example_request(Path(directory))
            plan = build_plan(data, self.engine.interface, base_dir=directory)
            for entry in plan.entries:
                for command in entry if isinstance(entry, list) else [entry]:
                    result = self.engine.submit(command)
                    if hasattr(result, "metadata"):
                        log(f"Warmup call took {result.metadata['time_s']:.4f}s")


def create_app(dispatcher: Dispatcher, config: DeploymentConfig):
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    from pydantic import ValidationError

    engine = dispatcher.engine
    interface = engine.interface
    allow_paths = config.serve.allow_local_paths
    app = FastAPI(title=f"xDiT: {config.model}", summary=interface.summary)

    def parse(request_type, body: Any):
        try:
            if request_type is None:
                return interface.parse_request(body, base_dir=".", allow_paths=allow_paths)
            return request_type.parse(body, base_dir=".", allow_paths=allow_paths)
        except ValidationError as e:
            raise HTTPException(status_code=422, detail=json.loads(e.json(include_url=False))) from None
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from None

    def run(command: Any):
        try:
            return dispatcher.call(command)
        except EngineError as e:
            raise HTTPException(status_code=500, detail=str(e)) from None

    def require_sessions() -> None:
        if not interface.supports_sessions:
            raise HTTPException(status_code=404, detail=f"{config.model} has no sessions")

    @app.get("/health")
    def health():
        code = 200 if dispatcher.status == "ready" else 503
        return JSONResponse({"status": dispatcher.status}, status_code=code)

    @app.get("/v1/models")
    def models():
        return {
            "models": [{"name": config.model, "summary": interface.summary, "sessions": interface.supports_sessions}]
        }

    @app.get("/v1/models/{name:path}/schema")
    def schema(name: str):
        if name != config.model:
            raise HTTPException(status_code=404, detail=f"This server runs {config.model}, not {name}")
        return {
            "requests": interface.json_schemas(),
            "outputs": [
                {"name": o.name, "kind": o.type.kind, "description": o.description, "optional": o.optional}
                for o in interface.outputs
            ],
        }

    @app.post("/v1/infer")
    def infer(body: dict = Body(...)):
        return run(Infer(parse(None, body))).to_payload()

    @app.post("/v1/sessions")
    def open_session(body: Optional[dict] = Body(None)):
        require_sessions()
        options = parse(interface.session_type, body or {})
        try:
            session_id = dispatcher.reserve_session()
        except OverflowError as e:
            raise HTTPException(status_code=429, detail=str(e)) from None
        try:
            run(OpenSession(session_id, options))
        except BaseException:
            dispatcher.release_session(session_id)
            raise
        return {"session_id": session_id}

    @app.post("/v1/sessions/{session_id}/step")
    def step(session_id: str, body: dict = Body(...)):
        require_sessions()
        request = parse(interface.step_type, body)
        if session_id not in dispatcher._session_ids:
            raise HTTPException(status_code=404, detail=f"No open session {session_id}")
        return run(Step(session_id, request)).to_payload()

    @app.delete("/v1/sessions/{session_id}")
    def close_session(session_id: str):
        require_sessions()
        if session_id not in dispatcher._session_ids:
            raise HTTPException(status_code=404, detail=f"No open session {session_id}")
        try:
            run(CloseSession(session_id))
        finally:
            dispatcher.release_session(session_id)
        return {"closed": session_id}

    return app


def serve_main(config: DeploymentConfig) -> None:
    import torch.distributed as dist

    import uvicorn

    engine = InferenceEngine(config)
    is_rank_zero = int(os.environ.get("RANK", "0")) == 0
    if not is_rank_zero:
        engine.initialize()
        engine.worker_loop()
        return

    # The HTTP server starts before the model loads, so /health reports progress.
    dispatcher = Dispatcher(engine, config)
    app = create_app(dispatcher, config)

    # SIGTERM to rank 0 stops the deployment cleanly: rank 0 sends Shutdown to the other
    # ranks, and all processes exit with code 0.
    def stop(signum, frame):
        # While serving, finish the current call first; while loading, stop at once.
        if dispatcher.status == "ready":
            dispatcher.stop()
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    pidfile = os.environ.get(SERVE_PIDFILE_ENV)
    if pidfile:
        Path(pidfile).write_text(str(os.getpid()))

    server = uvicorn.Server(uvicorn.Config(app, host=config.serve.host, port=config.serve.port, log_level="info"))
    thread = threading.Thread(target=server.run, name="xdit-http", daemon=True)
    thread.start()
    try:
        engine.initialize()
        if config.serve.warmup:
            dispatcher.warmup()
        dispatcher.status = "ready"
        log(f"Serving {config.model} on http://{config.serve.host}:{config.serve.port}")
        dispatcher.run()
        log("Stopping the server")
    except KeyboardInterrupt:
        log("Stopping the server")
    finally:
        server.should_exit = True
        if dist.is_initialized():
            engine.shutdown()
        thread.join(timeout=10)
        log("Server stopped")
