"""`xdit serve`: an HTTP server in front of a v2 deployment.

Rank 0 runs the HTTP server in a background thread. Its main thread is the dispatcher:
it takes one command at a time from a queue, sends it to all ranks through the engine
and hands the result back to the waiting request. When no request waits, it advances
the live sessions by one step at a time. It closes sessions that have been idle too
long, and while nothing runs it sends heartbeats. The other ranks run the engine's
worker loop.

Endpoints:

- ``GET /health``: ``{"status": "loading" | "warming" | "ready" | "stopping"}``; 503 unless ready.
- ``GET /v1/models``: the served model, its summary and whether it has sessions.
- ``GET /v1/models/{name}/schema``: JSON Schema of the request types, and the outputs.
- ``POST /v1/infer``: one request; returns the outputs.
- ``POST /v1/sessions``: open a session with options; returns ``{"session_id": ...}``.
- ``POST /v1/sessions/{id}/step``: one call within a session; returns the outputs.
- ``DELETE /v1/sessions/{id}``: close a session.
- ``GET /v1/sessions``, ``GET /v1/sessions/{id}``: the open sessions and their stream status.
- ``GET /v1/sessions/{id}/stream.m3u8`` and its segments: the HLS stream of the session.
- ``POST /v1/sessions/{id}/live``: ``{"live": true}`` makes the server run the steps.
- ``POST /v1/sessions/{id}/prompt``: ``{"prompt": ...}`` for the next step.
- ``GET /``: a viewer page that starts, plays and steers a stream.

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
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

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


class StreamEnded(RuntimeError):
    """The stream of the session has ended, so it cannot run live again."""


class SessionView:
    """What the server shows of one session: its HLS stream and its progress.

    The dispatcher thread changes it and HTTP threads read it, so its fields are read and
    written under its lock. The video of a step is encoded outside the lock.
    """

    def __init__(self, prompt: Any, max_bytes: int) -> None:
        self.hls = HlsStream(max_bytes=max_bytes)
        self._lock = threading.Lock()
        self._live = False
        self._pending_prompt: Optional[str] = None
        self._prompt = prompt
        self._steps = 0
        self._chunks = 0
        self._done = False
        self._error: Optional[str] = None
        self._metadata: dict = {}

    @property
    def runs_live(self) -> bool:
        with self._lock:
            return self._live and not self._done

    def set_live(self, live: bool) -> dict:
        """Start or pause the live steps; raise ``StreamEnded`` to start a stream that has ended."""
        with self._lock:
            if live and self._done:
                raise StreamEnded("The stream has ended")
            self._live = live
            if live:
                self._error = None
        return self.status()

    def queue_prompt(self, prompt: str) -> dict:
        with self._lock:
            self._pending_prompt = prompt
        return self.status()

    def take_prompt(self, request: Any) -> Tuple[Any, Optional[str]]:
        """``request`` with the queued prompt when the request sets no prompt itself, and the prompt it took."""
        with self._lock:
            prompt = self._pending_prompt
            if prompt is None or "prompt" in request.model_fields_set:
                return request, None
            self._pending_prompt = None
        return request.model_copy(update={"prompt": prompt}), prompt

    def return_prompt(self, prompt: str) -> None:
        """Queue a taken prompt again after its step failed, unless a newer prompt came meanwhile."""
        with self._lock:
            if self._pending_prompt is None:
                self._pending_prompt = prompt

    def stop_live(self, error: str) -> None:
        with self._lock:
            self._live = False
            self._error = error

    def record(self, request: Any, output: Any) -> None:
        """Add the video of a step to the stream and update the progress."""
        metadata = dict(getattr(output, "metadata", {}) or {})
        last = bool(metadata.get("last", False))
        items = list(getattr(output, "items", []))
        video = next((item for item in items if isinstance(item, VideoOutput)), None)
        audio = next((item for item in items if isinstance(item, AudioOutput)), None)
        error = None
        if video is not None and not self.hls.ended:
            try:
                self.hls.append(
                    video.frames,
                    video.fps,
                    last=last,
                    audio=audio.samples if audio is not None else None,
                    sample_rate=audio.sample_rate if audio is not None else None,
                )
            except Exception as e:
                error = f"The stream stopped: {e}"
        if self.hls.full and error is None:
            error = "The stream reached its disk limit (serve.stream_max_mb)"
        if last or error:
            self.hls.end()
        with self._lock:
            self._steps += 1
            self._chunks += video is not None
            sent_prompt = getattr(request, "prompt", None)
            if sent_prompt is not None:
                self._prompt = sent_prompt
            self._metadata = metadata
            if self.hls.ended:
                self._done = True
                self._live = False
            if error is not None and self._error is None:
                self._error = error

    def status(self) -> dict:
        with self._lock:
            return {
                "live": self._live,
                "done": self._done,
                "steps": self._steps,
                "chunks": self._chunks,
                "segments": self.hls.segments,
                "prompt": self._prompt,
                "pending_prompt": self._pending_prompt,
                "error": self._error,
                "metadata": dict(self._metadata),
            }


class LiveBody(BaseModel):
    """Body of ``POST /v1/sessions/{id}/live``."""

    model_config = ConfigDict(extra="forbid")

    live: bool = Field(True, description="True runs the steps on the server; False pauses them.")


class PromptBody(BaseModel):
    """Body of ``POST /v1/sessions/{id}/prompt``."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(description="Prompt for the next step of the session.")

    @field_validator("prompt")
    @classmethod
    def _not_blank(cls, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("a non-empty prompt is required")
        return prompt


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
        # Stream state of each open session. The dispatcher adds and removes views; HTTP
        # threads read them.
        self._views: Dict[str, SessionView] = {}
        self._views_lock = threading.Lock()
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

    def view(self, session_id: str) -> Optional[SessionView]:
        with self._views_lock:
            return self._views.get(session_id)

    def views(self) -> Dict[str, SessionView]:
        """A copy of the views of the open sessions."""
        with self._views_lock:
            return dict(self._views)

    def steering_supported(self) -> bool:
        step_type = self.engine.interface.step_type
        return step_type is not None and "prompt" in step_type.model_fields

    def live_supported(self) -> bool:
        step_type = self.engine.interface.step_type
        return step_type is not None and not any(f.is_required() for f in step_type.model_fields.values())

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
        """Run the queued commands until ``stop``; then fail the commands that are still queued.

        Queued commands go first. When none waits, a live session takes its next step at
        once; with no live session, the dispatcher waits for the next command.
        """
        last_command = time.monotonic()
        # A heartbeat interval shorter than the poll interval needs a shorter wait.
        wait_s = min(POLL_S, self.serve.heartbeat_s)
        try:
            while not self.stopping:
                self._close_idle_sessions()
                try:
                    if self._has_live():
                        command, future = self._queue.get_nowait()
                    else:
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
            self._remove_views()

    def _run_command(self, command: Any, future: concurrent.futures.Future) -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            self._check_session(command)
            result = self._submit(command)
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

    def _submit(self, command: Any) -> Any:
        """Run ``command`` on the ranks and keep the stream of its session in step with it."""
        view, taken = None, None
        if isinstance(command, OpenSession):
            # The view exists before the ranks open the session, so a failure to make it
            # leaves no session open.
            view = SessionView(getattr(command.options, "prompt", None), int(self.serve.stream_max_mb * 1e6))
            with self._views_lock:
                self._views[command.session_id] = view
        elif isinstance(command, Step):
            view = self.view(command.session_id)
            if view is not None:
                # The queued prompt goes with the first step that runs after it, and with no other.
                request, taken = view.take_prompt(command.request)
                command = Step(command.session_id, request)
        try:
            result = self.engine.submit(command)
        except BaseException:
            if isinstance(command, OpenSession):
                self._remove_view(command.session_id)
            elif taken is not None:
                view.return_prompt(taken)
            raise
        finally:
            if isinstance(command, CloseSession):
                # The ranks drop the session also when closing it fails.
                self._remove_view(command.session_id)
        if isinstance(command, Step) and view is not None:
            view.record(command.request, result)
        return result

    def _remove_view(self, session_id: str) -> None:
        with self._views_lock:
            view = self._views.pop(session_id, None)
        if view is not None:
            view.hls.remove()

    def _remove_views(self) -> None:
        for session_id in self.views():
            self._remove_view(session_id)

    def _has_live(self) -> bool:
        return any(view.runs_live for view in self.views().values())

    def _live_step(self) -> bool:
        """Advance one live session by one step; False when no session is live."""
        live = [session_id for session_id, view in self.views().items() if view.runs_live]
        if not live:
            return False
        session_id = live[self._live_turn % len(live)]
        self._live_turn += 1
        view = self.view(session_id)
        try:
            command = Step(session_id, self.engine.interface.step_type.parse({}))
            self._check_session(command)
            self._submit(command)
        except Exception as e:
            view.stop_live(str(e))
            log(f"Live session {session_id} stopped: {e}")
        return True

    def _close_idle_sessions(self) -> None:
        """Close the sessions that have had no call for ``session_idle_timeout_s`` seconds."""
        for session_id in self.engine.idle_sessions(self.serve.session_idle_timeout_s):
            log(f"Closing session {session_id}: idle for more than {self.serve.session_idle_timeout_s}s")
            try:
                self._submit(CloseSession(session_id))
            except EngineError as e:
                log(f"Closing session {session_id} failed: {e}")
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
            self.example_session = _example_session(data, self.engine.interface.session_type)
            plan = build_plan(data, self.engine.interface, base_dir=directory)
            for entry in plan.entries:
                for command in entry if isinstance(entry, list) else [entry]:
                    if self.stopping:
                        return
                    result = self.engine.submit(command)
                    if hasattr(result, "metadata"):
                        log(f"Warmup call took {result.metadata['time_s']:.4f}s")


def _example_session(data: Any, session_type: Any) -> Optional[dict]:
    """The session options of the first episode of an example, when a browser can send them as they are.

    Options that name files are left out: the server refuses paths unless
    ``serve.allow_local_paths`` is set.
    """
    if session_type is None:
        return None
    items = data if isinstance(data, list) else [data]
    for item in items:
        if isinstance(item, dict) and "steps" in item:
            options = item.get("session") or {}
            try:
                session_type.parse(options)
                text = json.dumps(options)
            except (TypeError, ValueError):
                return None
            return options if len(text) < 10_000 else None
    return None


def create_app(dispatcher: Dispatcher, config: DeploymentConfig):
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse, Response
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

    def require_view(session_id: str) -> SessionView:
        require_sessions()
        view = dispatcher.view(session_id)
        if view is None or not dispatcher.has_session(session_id):
            raise no_session(session_id)
        return view

    # The endpoints that do not run the model run on the event loop, so calls that wait
    # for the model in the worker threads cannot delay them.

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

    @app.post("/v1/sessions/{session_id}/step")
    def step(session_id: str, body: dict = Body(...)):
        require_sessions()
        if not dispatcher.has_session(session_id):
            raise no_session(session_id)
        available()
        return run(Step(session_id, parse(interface.step_type, body))).to_payload()

    @app.get("/v1/sessions")
    async def sessions():
        return {"sessions": {session_id: view.status() for session_id, view in dispatcher.views().items()}}

    @app.get("/v1/sessions/{session_id}")
    async def session_status(session_id: str):
        return require_view(session_id).status()

    @app.post("/v1/sessions/{session_id}/live")
    async def set_live(session_id: str, body: LiveBody):
        view = require_view(session_id)
        if body.live and not dispatcher.live_supported():
            raise HTTPException(status_code=400, detail=f"{config.model} steps need inputs, so they cannot run live")
        try:
            return view.set_live(body.live)
        except StreamEnded as e:
            raise HTTPException(status_code=409, detail=str(e)) from None

    @app.post("/v1/sessions/{session_id}/prompt")
    async def set_prompt(session_id: str, body: PromptBody):
        view = require_view(session_id)
        if not dispatcher.steering_supported():
            raise HTTPException(status_code=400, detail=f"{config.model} steps take no prompt")
        return view.queue_prompt(body.prompt)

    @app.get("/v1/sessions/{session_id}/{filename}")
    async def stream_file(session_id: str, filename: str):
        path = require_view(session_id).hls.file(filename)
        if path is None:
            raise HTTPException(status_code=404, detail=f"No file {filename}")
        try:
            # The whole file is read here: a closed session removes its files at any time.
            data = path.read_bytes()
        except OSError:
            raise HTTPException(status_code=404, detail=f"No file {filename} yet") from None
        media_type = "application/vnd.apple.mpegurl" if filename == PLAYLIST else "video/mp2t"
        return Response(content=data, media_type=media_type, headers={"Cache-Control": "no-cache"})

    @app.get("/v1/viewer/config")
    async def viewer_config():
        return {
            "model": config.model,
            "summary": interface.summary,
            "sessions": interface.supports_sessions,
            "steering": dispatcher.steering_supported(),
            "live": dispatcher.live_supported(),
            "example_session": dispatcher.example_session,
        }

    @app.get("/", response_class=HTMLResponse)
    async def viewer():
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
