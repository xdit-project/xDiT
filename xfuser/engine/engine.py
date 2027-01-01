"""The inference engine that every process of a v2 deployment runs."""

import dataclasses
import datetime
import gc
import os
import pickle
import time
import traceback
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist

from xfuser.config.args import xFuserArgs
from xfuser.config.v2.lowering import to_runner_args
from xfuser.config.v2.schema import DeploymentConfig
from xfuser.interface.outputs import ModelOutput
from xfuser.interface.request import Request
from xfuser.logger import init_logger

logger = init_logger(__name__)

# The control group waits this long for the next command. Rank 0 sends a heartbeat
# while idle (serve.heartbeat_s), so this only ends a deployment whose rank 0 is gone.
CONTROL_TIMEOUT = datetime.timedelta(hours=6)


@dataclasses.dataclass
class Infer:
    request: Request


@dataclasses.dataclass
class OpenSession:
    session_id: str
    options: Request


@dataclasses.dataclass
class Step:
    session_id: str
    request: Request


@dataclasses.dataclass
class CloseSession:
    session_id: str


@dataclasses.dataclass
class StartProfiler:
    """Start the profiler of each rank (see ``attach_profiler``); each later timed model call steps it."""


@dataclasses.dataclass
class Heartbeat:
    pass


@dataclasses.dataclass
class Shutdown:
    pass


Command = Any  # One of the dataclasses above.


class EngineError(RuntimeError):
    """A command failed on one or more ranks; the message has the error of each."""


@dataclasses.dataclass
class Session:
    state: Any
    opened: float
    last_used: float
    steps: int = 0


def _model_registry() -> dict:
    from xfuser.model_executor.models.runner_models.base_model import platform_model_registry

    return platform_model_registry()


def resolve_model_class(name: str):
    """The registered model class for ``name``; refuse a model that has no v2 interface."""
    registry = _model_registry()
    model_cls = registry.get(name)
    if model_cls is None:
        raise ValueError(f"Model {name!r} is not registered. `xdit models` lists the models with a v2 interface.")
    if 2 not in getattr(model_cls, "config_versions", frozenset()):
        raise ValueError(f"Model {name!r} runs with the runner flags (xdit --model ...), not with a v2 config.")
    return model_cls


def runner_args(config: DeploymentConfig) -> xFuserArgs:
    """The runner arguments of ``config``; refuse the options that a v2 deployment does not support."""
    args = xFuserArgs.from_runner_args(to_runner_args(config))
    if args.data_parallel_degree > 1:
        raise ValueError("data_parallel_degree > 1 is not supported with a v2 config; run one deployment per replica.")
    return args


def _init_process_group() -> None:
    if dist.is_initialized():
        return
    for key, default in (("RANK", "0"), ("WORLD_SIZE", "1"), ("MASTER_ADDR", "localhost"), ("MASTER_PORT", "29500")):
        os.environ.setdefault(key, default)
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        backend = "nccl"
    else:
        backend = "gloo"
    dist.init_process_group(backend=backend)


class InferenceEngine:
    """Runs one model with a typed interface on every process of the deployment.

    Rank 0 calls ``submit``; the other ranks call ``worker_loop``. A command runs on all
    ranks; ``submit`` returns rank 0's result, or raises ``EngineError`` if any rank failed.
    """

    def __init__(self, config: DeploymentConfig) -> None:
        self.config = config
        self.model_cls = resolve_model_class(config.model)
        self.args = runner_args(config)
        self.interface = self.model_cls.interface
        self.sessions: Dict[str, Session] = {}
        self.model = None
        self._control_group = None
        self._profiler = None
        # True after StartProfiler: each timed model call (non-empty output) then steps the profiler.
        self.profiling = False

    # Set up

    @property
    def rank(self) -> int:
        return dist.get_rank() if dist.is_initialized() else 0

    @property
    def world_size(self) -> int:
        return dist.get_world_size() if dist.is_initialized() else 1

    def initialize(self) -> None:
        """Start the process group, build and load the model, and open the control channel."""
        _init_process_group()
        if self.config.num_processes() != self.world_size:
            raise ValueError(
                f"The parallel degrees need {self.config.num_processes()} processes, but {self.world_size} are running"
            )
        if self.world_size > 1:
            self._control_group = dist.new_group(backend="gloo", timeout=CONTROL_TIMEOUT)
        self.model = self.model_cls(self.args, self.config.model_options)
        self.model.initialize()

    def attach_profiler(self, profiler) -> None:
        """Give this rank a profiler. It starts when rank 0 submits ``StartProfiler``."""
        self._profiler = profiler

    def destroy(self) -> None:
        """Release open sessions, the model and process groups of this rank, after ``shutdown`` or ``worker_loop`` has returned."""
        from xfuser.core.distributed import get_runtime_state, runtime_state_is_initialized

        # Sessions and CUDA graphs can hold collectives, and destroying a communicator they still use hangs.
        for session_id in list(self.sessions):
            self._discard_session(session_id)
        torch.compiler.reset()
        self.model = None
        gc.collect()
        if self._control_group is not None:
            dist.destroy_process_group(self._control_group)
            self._control_group = None
        if runtime_state_is_initialized():
            get_runtime_state().destroy_distributed_env()
        elif dist.is_initialized():
            dist.destroy_process_group()

    # Commands

    def _broadcast(self, command: Optional[Command]) -> Command:
        if self._control_group is None:
            return command
        if self.rank == 0:
            # A command that cannot be pickled fails here, before the other ranks wait for it.
            pickle.dumps(command)
        box = [command]
        dist.broadcast_object_list(box, src=0, group=self._control_group)
        return box[0]

    def _gather_errors(self, error: Optional[str]) -> List[Optional[str]]:
        if self._control_group is None:
            return [error]
        errors: List[Optional[str]] = [None] * self.world_size
        dist.all_gather_object(errors, error, group=self._control_group)
        return errors

    def submit(self, command: Command) -> Any:
        """Run ``command`` on every rank (call on rank 0 only) and return rank 0's result."""
        if self.rank != 0:
            raise RuntimeError("Only rank 0 submits commands; the other ranks run worker_loop()")
        self._broadcast(command)
        return self._run_everywhere(command)

    def worker_loop(self) -> None:
        """Run the commands that rank 0 sends until it sends ``Shutdown`` (ranks other than 0)."""
        while True:
            command = self._broadcast(None)
            try:
                self._run_everywhere(command)
            except EngineError:
                pass  # Rank 0 reports the error; this rank waits for the next command.
            if isinstance(command, Shutdown):
                return

    def shutdown(self) -> None:
        """Stop the worker loops (call on rank 0 only)."""
        if self.rank == 0:
            self.submit(Shutdown())

    def _run_everywhere(self, command: Command) -> Any:
        """Run ``command`` on this rank, then collect the error of each rank.

        The errors reach rank 0 only from ranks that get to this collection. A rank that
        fails before a collective of the model call, while the other ranks wait in that
        collective, stops them all until the collective times out. To find where each
        rank waits, set XDIT_DUMP_STACKS_AFTER (see ``xfuser.engine.main``).
        """
        result, error = None, None
        try:
            result = self._execute(command)
        except Exception as e:  # reported to rank 0 below
            error = f"rank {self.rank}: {type(e).__name__}: {e}"
            logger.error(f"Command {type(command).__name__} failed on rank {self.rank}:\n{traceback.format_exc()}")
        errors = [e for e in self._gather_errors(error) if e]
        if errors:
            suffix = ""
            if error is None and isinstance(command, OpenSession):
                # Keep the sessions the same on all ranks: no rank keeps a session that another rank could not open.
                self._discard_session(command.session_id)
            elif isinstance(command, Step) and self._discard_session(command.session_id):
                # A failed step may have updated session state on some ranks only, so every rank closes it.
                suffix = f"; session {command.session_id} was closed and must be reopened"
            raise EngineError("; ".join(errors) + suffix)
        return result

    def _discard_session(self, session_id: str) -> bool:
        session = self.sessions.pop(session_id, None)
        if session is None:
            return False
        if self.model is not None:
            try:
                self.model.close_session(session.state)
            except Exception:
                logger.error(f"Closing session {session_id} failed on rank {self.rank}:\n{traceback.format_exc()}")
        return True

    @torch.inference_mode()
    def _execute(self, command: Command) -> Any:
        if isinstance(command, (Heartbeat, Shutdown)):
            return None
        if isinstance(command, StartProfiler):
            if self._profiler is None:
                raise RuntimeError("No profiler is attached to this rank")
            self._profiler.start()
            self.profiling = True
            return None
        if isinstance(command, Infer):
            result = self._timed(lambda: self.model.infer(command.request))
        elif isinstance(command, OpenSession):
            if command.session_id in self.sessions:
                raise ValueError(f"Session {command.session_id} is already open")
            now = time.monotonic()
            state = self.model.open_session(command.options)
            self.sessions[command.session_id] = Session(state=state, opened=now, last_used=now)
            result = command.session_id
        elif isinstance(command, Step):
            session = self.sessions.get(command.session_id)
            if session is None:
                raise KeyError(f"No open session {command.session_id}")
            result = self._timed(lambda: self.model.step(session.state, command.request))
            session.last_used = time.monotonic()
            session.steps += 1
            result.metadata.setdefault("session_step", session.steps)
        elif isinstance(command, CloseSession):
            session = self.sessions.pop(command.session_id, None)
            if session is None:
                raise KeyError(f"No open session {command.session_id}")
            self.model.close_session(session.state)
            result = None
        else:
            raise TypeError(f"Unknown command {type(command).__name__}")
        return result

    def _timed(self, call) -> ModelOutput:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if self._control_group is not None:
            # All ranks start the call together, so the time on rank 0 is the time of the call.
            dist.barrier(group=self._control_group)
        start = time.perf_counter()
        output = call()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not isinstance(output, ModelOutput):
            raise TypeError(f"{type(self.model).__name__} returned {type(output).__name__}, not a ModelOutput")
        output.metadata["time_s"] = elapsed
        if self.profiling and len(output):
            self._profiler.step()
        return output

    def idle_sessions(self, timeout_s: float) -> List[str]:
        """Sessions not used for ``timeout_s`` seconds (rank 0's view)."""
        now = time.monotonic()
        return [session_id for session_id, session in self.sessions.items() if now - session.last_used > timeout_s]
