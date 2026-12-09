"""`xdit serve`: an HTTP server in front of a v2 deployment.

Rank 0 runs the HTTP server in a background thread. Its main thread is the dispatcher:
it takes one command at a time from a queue, sends it to all ranks through the engine
and hands the result back to the waiting request. It closes sessions that have been
idle too long, and while no command comes it sends heartbeats. The other ranks run the
engine's worker loop.

Endpoints:

- ``GET /health``: ``{"status": "loading" | "warming" | "ready" | "stopping"}``; 503 unless ready.
- ``GET /v1/models``: the served model, its summary and whether it has sessions.
- ``GET /v1/models/{name}/schema``: JSON Schema of the request types, and the outputs.
- ``POST /v1/infer``: one request; returns the outputs.
- ``POST /v1/sessions``: open a session with options; returns ``{"session_id": ...}``.
- ``POST /v1/sessions/{id}/step``: one call within a session; returns the outputs.
- ``DELETE /v1/sessions/{id}``: close a session.

Calls that need the model get status 503 until the server is ready and after it starts
to stop.
"""

import concurrent.futures
import json
import os
import queue
import signal
import socket
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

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
from xfuser.engine.hls import PLAYLIST, HlsStream
from xfuser.engine.plan import build_plan
from xfuser.interface.outputs import AudioOutput, VideoOutput

# The dispatcher checks this often for a stop request while idle.
POLL_S = 0.5
# Kept in step with xfuser.engine.cli, which sets it for the processes it starts.
SERVE_PIDFILE_ENV = "XDIT_SERVE_PIDFILE"


class ServerUnavailable(RuntimeError):
    """The server does not take calls now: it is loading, warming up or stopping."""


class SessionNotFound(LookupError):
    """The session is not open (any more)."""


class SessionView:
    """What the server shows of one session: its HLS stream and its progress."""

    def __init__(self) -> None:
        self.hls = HlsStream()
        self.live = False
        self.pending_prompt: Optional[str] = None
        self.prompt: Optional[str] = None
        self.steps = 0
        self.done = False
        self.error: Optional[str] = None
        self.metadata: dict = {}

    def record(self, request: Any, output: Any) -> None:
        self.steps += 1
        sent_prompt = getattr(request, "prompt", None)
        if sent_prompt is not None:
            self.prompt = sent_prompt
            if sent_prompt == self.pending_prompt:
                self.pending_prompt = None
        self.metadata = dict(getattr(output, "metadata", {}) or {})
        last = bool(self.metadata.get("last", False))
        items = list(getattr(output, "items", []))
        video = next((item for item in items if isinstance(item, VideoOutput)), None)
        audio = next((item for item in items if isinstance(item, AudioOutput)), None)
        if video is not None:
            self.hls.append(
                video.frames,
                video.fps or 24.0,
                last=last,
                audio=audio.samples if audio is not None else None,
                sample_rate=audio.sample_rate if audio is not None else None,
            )
        if last:
            self.done = True
            self.live = False
            self.hls.end()

    def status(self) -> dict:
        return {
            "live": self.live,
            "done": self.done,
            "steps": self.steps,
            "segments": self.hls.segments,
            "prompt": self.prompt,
            "pending_prompt": self.pending_prompt,
            "error": self.error,
            "metadata": self.metadata,
        }


class Dispatcher:
    """Serializes commands from HTTP threads onto rank 0's main thread."""

    def __init__(self, engine: InferenceEngine, config: DeploymentConfig) -> None:
        self.engine = engine
        self.serve = config.serve
        self._queue: "queue.Queue" = queue.Queue()
        self._stopping = threading.Event()
        self.status = "loading"
        # The dispatcher takes commands from start() until stop(); the lock keeps a
        # command from entering the queue after the queue was emptied for the stop.
        self._accepting = False
        self._queue_lock = threading.Lock()
        # Session ids that are open or being opened, as seen from the HTTP side, and the
        # ones that a DELETE is closing.
        self._session_ids: set = set()
        self._closing: set = set()
        self._session_lock = threading.Lock()
        # Stream state of each open session: HLS output, live flag, queued prompt.
        self.views: Dict[str, SessionView] = {}
        self._live_turn = 0
        # Session options of the model's example, offered by the viewer page.
        self.example_session: Optional[dict] = None

    @property
    def stopping(self) -> bool:
        return self._stopping.is_set()

    # Called from HTTP threads.

    def check_available(self) -> None:
        """Raise ``ServerUnavailable`` unless the dispatcher takes commands."""
        if not self._accepting:
            raise ServerUnavailable(f"The server is {self.status}; it does not take calls now")

    def call(self, command: Any) -> Any:
        future: concurrent.futures.Future = concurrent.futures.Future()
        with self._queue_lock:
            self.check_available()
            self._queue.put((command, future))
        return future.result()

    def reserve_session(self) -> str:
        with self._session_lock:
            if len(self._session_ids) >= self.serve.max_sessions:
                raise OverflowError(f"{self.serve.max_sessions} sessions are open; close one first")
            session_id = uuid.uuid4().hex
            self._session_ids.add(session_id)
            return session_id

    def has_session(self, session_id: str) -> bool:
        """Whether the session is open and no DELETE is closing it."""
        with self._session_lock:
            return session_id in self._session_ids and session_id not in self._closing

    def begin_close(self, session_id: str) -> bool:
        """Mark the session as closing; False when it is not open or another call closes it."""
        with self._session_lock:
            if session_id not in self._session_ids or session_id in self._closing:
                return False
            self._closing.add(session_id)
            return True

    def release_session(self, session_id: str) -> None:
        with self._session_lock:
            self._session_ids.discard(session_id)
            self._closing.discard(session_id)

    def stop(self) -> None:
        """Stop taking commands; ``run`` returns after the current command."""
        with self._queue_lock:
            self._accepting = False
            self.status = "stopping"
            self._stopping.set()

    # Runs on rank 0's main thread.

    def start(self) -> None:
        """Take commands from now on; the model is loaded (and warm)."""
        with self._queue_lock:
            if self.stopping:
                return
            self.status = "ready"
            self._accepting = True

    def run(self) -> None:
        """Run the queued commands until ``stop``; then fail the commands that are still queued."""
        last_command = time.monotonic()
        # A heartbeat interval shorter than the poll interval needs a shorter wait.
        wait_s = min(POLL_S, self.serve.heartbeat_s)
        try:
            while not self.stopping:
                self._close_idle_sessions()
                try:
                    command, future = self._queue.get(timeout=wait_s)
                except queue.Empty:
                    if self._live_step():
                        last_command = time.monotonic()
                        continue
                    if time.monotonic() - last_command >= self.serve.heartbeat_s:
                        self.engine.submit(Heartbeat())
                        last_command = time.monotonic()
                    continue
                last_command = time.monotonic()
                self._run_command(command, future)
        finally:
            self._fail_queued()

    def _run_command(self, command: Any, future: concurrent.futures.Future) -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            self._check_session(command)
            result = self.engine.submit(command)
            self._after(command, result)
        except Exception as e:
            future.set_exception(e)
        except BaseException as e:
            future.set_exception(e)
            raise
        else:
            future.set_result(result)

    def _check_session(self, command: Any) -> None:
        """Refuse a step or a close of a session that is not open, before the ranks see it.

        The engine keeps the same sessions on all ranks, so rank 0's sessions are those of
        every rank.
        """
        if isinstance(command, (Step, CloseSession)) and command.session_id not in self.engine.sessions:
            raise SessionNotFound(f"No open session {command.session_id}")

    # Streams

    def steering_supported(self) -> bool:
        step_type = self.engine.interface.step_type
        return step_type is not None and "prompt" in step_type.model_fields

    def live_supported(self) -> bool:
        step_type = self.engine.interface.step_type
        return step_type is not None and not any(f.is_required() for f in step_type.model_fields.values())

    def step_request(self, session_id: str, body: Optional[dict] = None):
        """The step request for ``session_id``, with a queued prompt when the body sets none."""
        body = dict(body or {})
        view = self.views.get(session_id)
        if view is not None and view.pending_prompt is not None and "prompt" not in body:
            body["prompt"] = view.pending_prompt
        return self.engine.interface.step_type.parse(body, allow_paths=self.serve.allow_local_paths)

    def _after(self, command: Any, result: Any) -> None:
        """Keep the stream state of sessions in step with the commands that ran."""
        if isinstance(command, OpenSession):
            self.views[command.session_id] = SessionView()
        elif isinstance(command, CloseSession):
            view = self.views.pop(command.session_id, None)
            if view is not None:
                view.hls.remove()
        elif isinstance(command, Step):
            view = self.views.get(command.session_id)
            if view is not None:
                view.record(command.request, result)

    def _live_step(self) -> bool:
        """Advance one live session by one step; False when no session is live."""
        live = [session_id for session_id, view in self.views.items() if view.live and not view.done]
        if not live:
            return False
        session_id = live[self._live_turn % len(live)]
        self._live_turn += 1
        view = self.views[session_id]
        try:
            command = Step(session_id, self.step_request(session_id))
            result = self.engine.submit(command)
            self._after(command, result)
        except Exception as e:
            view.live = False
            view.error = str(e)
            log(f"Live session {session_id} stopped: {e}")
        return True

    def _close_idle_sessions(self) -> None:
        """Close the sessions that have had no call for ``session_idle_timeout_s`` seconds."""
        for session_id in self.engine.idle_sessions(self.serve.session_idle_timeout_s):
            log(f"Closing session {session_id}: idle for more than {self.serve.session_idle_timeout_s}s")
            try:
                self.engine.submit(CloseSession(session_id))
            except EngineError as e:
                log(f"Closing session {session_id} failed: {e}")
            self._after(CloseSession(session_id), None)
            self.release_session(session_id)

    def _fail_queued(self) -> None:
        with self._queue_lock:
            self._accepting = False
        while True:
            try:
                _, future = self._queue.get_nowait()
            except queue.Empty:
                return
            if future.set_running_or_notify_cancel():
                future.set_exception(ServerUnavailable("The server is stopping"))

    def warmup(self) -> None:
        """Run the model's example request (and example episode) once, unless a stop comes first."""
        if self.stopping:
            return
        self.status = "warming"
        with tempfile.TemporaryDirectory() as directory:
            data = self.engine.model_cls.example_request(Path(directory))
            self.example_session = _example_session(data)
            plan = build_plan(data, self.engine.interface, base_dir=directory)
            for entry in plan.entries:
                for command in entry if isinstance(entry, list) else [entry]:
                    if self.stopping:
                        return
                    result = self.engine.submit(command)
                    if hasattr(result, "metadata"):
                        log(f"Warmup call took {result.metadata['time_s']:.4f}s")


def _example_session(data: Any) -> Optional[dict]:
    """The session options of the first episode of an example, when they name no files."""
    items = data if isinstance(data, list) else [data]
    for item in items:
        if isinstance(item, dict) and "steps" in item:
            options = item.get("session") or {}
            text = json.dumps(options)
            return options if len(text) < 10_000 and "path" not in text else None
    return None


def create_app(dispatcher: Dispatcher, config: DeploymentConfig):
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
    from pydantic import ValidationError

    engine = dispatcher.engine
    interface = engine.interface
    allow_paths = config.serve.allow_local_paths
    app = FastAPI(title=f"xDiT: {config.model}", summary=interface.summary)
    schema_response = {
        "requests": interface.json_schemas(),
        "outputs": [
            {"name": o.name, "kind": o.type.kind, "description": o.description, "optional": o.optional}
            for o in interface.outputs
        ],
    }

    def parse(request_type, body: Any):
        try:
            if request_type is None:
                return interface.parse_request(body, base_dir=".", allow_paths=allow_paths)
            return request_type.parse(body, base_dir=".", allow_paths=allow_paths)
        except ValidationError as e:
            raise HTTPException(status_code=422, detail=json.loads(e.json(include_url=False))) from None
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from None

    def available() -> None:
        try:
            dispatcher.check_available()
        except ServerUnavailable as e:
            raise HTTPException(status_code=503, detail=str(e)) from None

    def run(command: Any):
        try:
            return dispatcher.call(command)
        except ServerUnavailable as e:
            raise HTTPException(status_code=503, detail=str(e)) from None
        except SessionNotFound as e:
            raise HTTPException(status_code=404, detail=str(e)) from None
        except EngineError as e:
            raise HTTPException(status_code=500, detail=str(e)) from None

    def require_sessions() -> None:
        if not interface.supports_sessions:
            raise HTTPException(status_code=404, detail=f"{config.model} has no sessions")

    def no_session(session_id: str):
        return HTTPException(status_code=404, detail=f"No open session {session_id}")

    # The read-only endpoints run on the event loop, so calls that wait for the model in
    # the worker threads cannot delay them.

    @app.get("/health")
    async def health():
        code = 200 if dispatcher.status == "ready" else 503
        return JSONResponse({"status": dispatcher.status}, status_code=code)

    @app.get("/v1/models")
    async def models():
        return {
            "models": [{"name": config.model, "summary": interface.summary, "sessions": interface.supports_sessions}]
        }

    @app.get("/v1/models/{name:path}/schema")
    async def schema(name: str):
        if name != config.model:
            raise HTTPException(status_code=404, detail=f"This server runs {config.model}, not {name}")
        return schema_response

    @app.post("/v1/infer")
    def infer(body: dict = Body(...)):
        available()
        return run(Infer(parse(None, body))).to_payload()

    @app.post("/v1/sessions")
    def open_session(body: Optional[dict] = Body(None)):
        require_sessions()
        available()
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

    def require_session(session_id: str):
        require_sessions()
        view = dispatcher.views.get(session_id)
        if session_id not in dispatcher._session_ids or view is None:
            raise HTTPException(status_code=404, detail=f"No open session {session_id}")
        return view

    @app.post("/v1/sessions/{session_id}/step")
    def step(session_id: str, body: dict = Body(...)):
        require_session(session_id)
        available()
        try:
            request = dispatcher.step_request(session_id, body)
        except ValidationError as e:
            raise HTTPException(status_code=422, detail=json.loads(e.json(include_url=False))) from None
        return run(Step(session_id, request)).to_payload()

    @app.get("/v1/sessions")
    def sessions():
        return {"sessions": {session_id: view.status() for session_id, view in dispatcher.views.items()}}

    @app.get("/v1/sessions/{session_id}")
    def session_status(session_id: str):
        return require_session(session_id).status()

    @app.post("/v1/sessions/{session_id}/live")
    def set_live(session_id: str, body: dict = Body(...)):
        view = require_session(session_id)
        live = bool(body.get("live", True))
        if live and not dispatcher.live_supported():
            raise HTTPException(status_code=400, detail=f"{config.model} steps need inputs, so they cannot run live")
        if live and view.done:
            raise HTTPException(status_code=409, detail="The stream has ended")
        view.live = live
        view.error = None if live else view.error
        return view.status()

    @app.post("/v1/sessions/{session_id}/prompt")
    def set_prompt(session_id: str, body: dict = Body(...)):
        view = require_session(session_id)
        if not dispatcher.steering_supported():
            raise HTTPException(status_code=400, detail=f"{config.model} steps take no prompt")
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise HTTPException(status_code=422, detail="prompt: a non-empty string is required")
        view.pending_prompt = prompt
        return view.status()

    @app.get("/v1/sessions/{session_id}/{filename}")
    def stream_file(session_id: str, filename: str):
        view = require_session(session_id)
        if filename != PLAYLIST and not (filename.startswith("segment_") and filename.endswith(".ts")):
            raise HTTPException(status_code=404, detail=f"No file {filename}")
        path = view.hls.directory / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"No file {filename} yet")
        media_type = "application/vnd.apple.mpegurl" if filename == PLAYLIST else "video/mp2t"
        return FileResponse(path, media_type=media_type, headers={"Cache-Control": "no-cache"})

    @app.get("/v1/viewer/config")
    def viewer_config():
        return {
            "model": config.model,
            "summary": interface.summary,
            "sessions": interface.supports_sessions,
            "steering": dispatcher.steering_supported(),
            "live": dispatcher.live_supported(),
            "example_session": dispatcher.example_session,
        }

    @app.get("/", response_class=HTMLResponse)
    def viewer():
        from xfuser.engine.viewer import VIEWER_HTML

        return VIEWER_HTML

    @app.delete("/v1/sessions/{session_id}")
    def close_session(session_id: str):
        require_sessions()
        if not dispatcher.begin_close(session_id):
            raise no_session(session_id)
        try:
            run(CloseSession(session_id))
        finally:
            dispatcher.release_session(session_id)
        return {"closed": session_id}

    return app


def _bind(host: str, port: int) -> socket.socket:
    """A socket bound to ``host:port``; raise ``OSError`` that names the address when it is not free."""
    sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
    except OSError as e:
        sock.close()
        raise OSError(e.errno, f"xdit serve cannot listen on {host}:{port}: {e.strerror}") from None
    return sock


def serve_main(config: DeploymentConfig) -> None:
    import uvicorn

    engine = InferenceEngine(config)
    is_rank_zero = int(os.environ.get("RANK", "0")) == 0
    if not is_rank_zero:
        engine.initialize()
        engine.worker_loop()
        engine.destroy()
        return

    dispatcher = Dispatcher(engine, config)
    app = create_app(dispatcher, config)
    # Bind before the model loads, so an address in use stops the deployment at once.
    sock = _bind(config.serve.host, config.serve.port)

    # SIGTERM to rank 0 stops the deployment. While the model loads, the other ranks can
    # wait in a collective with rank 0, so rank 0 exits at once with code 1 and torchrun
    # stops the other ranks. After loading, rank 0 finishes the current call, sends
    # Shutdown to the other ranks, and all processes exit with code 0.
    loaded = threading.Event()

    def stop(signum, frame):
        if not loaded.is_set():
            raise KeyboardInterrupt
        dispatcher.stop()

    signal.signal(signal.SIGTERM, stop)
    pidfile = os.environ.get(SERVE_PIDFILE_ENV)
    if pidfile:
        Path(pidfile).write_text(str(os.getpid()))

    server = uvicorn.Server(uvicorn.Config(app, host=config.serve.host, port=config.serve.port, log_level="info"))
    http_failed = threading.Event()

    def serve_http() -> None:
        try:
            server.run(sockets=[sock])
        finally:
            if not server.should_exit:
                log("The HTTP server stopped; stopping the deployment")
                http_failed.set()
                dispatcher.stop()

    thread = threading.Thread(target=serve_http, name="xdit-http", daemon=True)
    thread.start()
    exit_code = 0
    try:
        engine.initialize()
        # The other ranks run the worker loop once their own initialize returns.
        loaded.set()
        if config.serve.warmup:
            dispatcher.warmup()
        dispatcher.start()
        if not dispatcher.stopping:
            log(f"Serving {config.model} on http://{config.serve.host}:{config.serve.port}")
            dispatcher.run()
        log("Stopping the server")
    except KeyboardInterrupt:
        log("Stopping the server after an interrupt")
        exit_code = 1
    finally:
        server.should_exit = True
        dispatcher.stop()
        if loaded.is_set():
            engine.shutdown()
            engine.destroy()
        thread.join(timeout=10)
        log("Server stopped")
    if exit_code or http_failed.is_set():
        sys.exit(1)
