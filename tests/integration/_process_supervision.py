"""Shared process supervision for CPU and accelerator integration tests.

This module uses only the Python standard library so CPU tests do not import
accelerator dependencies. Adapters keep their worker signatures, result
contracts, device checks, distributed setup, and stack-dump policies.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import multiprocessing
import queue
import threading
import time
import traceback
from typing import Any

# After the first worker failure, wait this long for peer diagnostics before stopping them.
PEER_GRACE_SECONDS = 5
# Longest sleep between polling worker status and the local result queue.
POLL_INTERVAL_SECONDS = 0.1
# Shared budget for each stop stage (SIGTERM join, SIGKILL join, and reader thread join).
STOP_STEP_TIMEOUT_SECONDS = 5

_READER_ERROR = object()


@dataclass(frozen=True)
class SupervisionOutcome:
    """Collected messages and exit status from one supervised process group."""

    messages: list[Any]
    hung_ranks: list[int]
    pre_stop_exitcodes: list[int | None]
    exitcodes: list[int | None]
    pids: list[int | None]
    failure_seen: bool
    survivors: list[int]
    reader_hung: bool
    reader_error: str | None


def _read_results(result_queue: Any, received: queue.Queue[Any]) -> None:
    """Keep a partial pipe read out of the thread that enforces the deadline."""
    try:
        while True:
            received.put(result_queue.get())
    except EOFError:
        # All writers have closed. Missing results and nonzero exits are checked
        # by the supervisor, including a worker that sent only a message header.
        pass
    except Exception:
        received.put((_READER_ERROR, f"result queue read failed:\n{traceback.format_exc()}"))
    finally:
        result_queue._reader.close()


def _stop_processes(processes: list[Any]) -> list[int]:
    """Reap all started workers, including workers that ignore SIGTERM."""
    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + STOP_STEP_TIMEOUT_SECONDS
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            process.kill()
    deadline = time.monotonic() + STOP_STEP_TIMEOUT_SECONDS
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    return [process.pid for process in processes if process.is_alive() and process.pid is not None]


def supervise_processes(
    *,
    world_size: int,
    timeout: float,
    target: Callable[..., Any],
    build_args: Callable[[int, Any], tuple[Any, ...]],
    is_error_message: Callable[[Any], bool],
    context: Any = None,
    peer_grace: float = PEER_GRACE_SECONDS,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    before_terminate: Callable[[list[Any], list[int], list[Any]], None] | None = None,
) -> SupervisionOutcome:
    """Spawn ``world_size`` processes, collect IPC messages, and enforce bounded cleanup."""
    if world_size < 1 or timeout <= 0:
        raise ValueError("world_size and timeout must be positive")
    if context is None:
        context = multiprocessing.get_context("spawn")

    result_queue = context.Queue()
    received: queue.Queue[Any] = queue.Queue()
    reader: threading.Thread | None = None
    processes: list[Any] = []
    messages: list[Any] = []
    reader_errors: list[str] = []
    hung_ranks: list[int] = []
    pids: list[int | None] = []
    pre_stop_exitcodes: list[int | None] = []
    exitcodes: list[int | None] = []
    survivors: list[int] = []
    reader_hung = False
    deadline = time.monotonic() + timeout
    failure_seen = False
    loop_completed = False

    def record_item(item: Any) -> None:
        if isinstance(item, tuple) and len(item) == 2 and item[0] is _READER_ERROR:
            reader_errors.append(str(item[1]))
        else:
            messages.append(item)

    def drain_local() -> None:
        # Read only the parent-local queue; a dead writer can leave the IPC queue incomplete.
        while True:
            try:
                record_item(received.get_nowait())
            except queue.Empty:
                break

    def has_failed() -> bool:
        return (
            bool(reader_errors)
            or any(is_error_message(message) for message in messages)
            or any(process.exitcode not in (None, 0) for process in processes)
        )

    try:
        for rank in range(world_size):
            process = context.Process(target=target, args=build_args(rank, result_queue))
            process.start()
            processes.append(process)

        # The parent never writes. Closing its copy lets the reader reach EOF
        # after workers exit or are stopped, even with an incomplete message.
        result_queue._writer.close()
        candidate_reader = threading.Thread(target=_read_results, args=(result_queue, received), daemon=True)
        candidate_reader.start()
        reader = candidate_reader

        while any(process.is_alive() for process in processes):
            if has_failed() and not failure_seen:
                failure_seen = True
                deadline = min(deadline, time.monotonic() + peer_grace)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # This queue is local to the parent. Its timeout covers the whole
            # read; multiprocessing.Queue only times out before a header arrives.
            try:
                record_item(received.get(timeout=min(poll_interval, remaining)))
            except queue.Empty:
                pass

        drain_local()
        pids = [process.pid for process in processes]
        pre_stop_exitcodes = [process.exitcode for process in processes]
        if not failure_seen and (
            bool(reader_errors)
            or any(is_error_message(message) for message in messages)
            or any(code not in (None, 0) for code in pre_stop_exitcodes)
        ):
            failure_seen = True
        hung_ranks = [rank for rank, code in enumerate(pre_stop_exitcodes) if code is None]
        loop_completed = True
    finally:
        # Also close on partial startup failure, before any reader was started.
        result_queue._writer.close()
        try:
            if loop_completed and before_terminate is not None:
                before_terminate(processes, hung_ranks, list(messages))
        finally:
            survivors = _stop_processes(processes)
            if reader is not None:
                reader.join(STOP_STEP_TIMEOUT_SECONDS)
                reader_hung = reader.is_alive()
            else:
                result_queue._reader.close()
            result_queue.close()
            result_queue.join_thread()
            exitcodes = [process.exitcode for process in processes]
            for process in processes:
                if not process.is_alive():
                    process.close()

    # The IPC reader has finished or exhausted its cleanup budget.
    drain_local()
    return SupervisionOutcome(
        messages=messages,
        hung_ranks=hung_ranks,
        pre_stop_exitcodes=pre_stop_exitcodes,
        exitcodes=exitcodes,
        pids=pids,
        failure_seen=failure_seen,
        survivors=survivors,
        reader_hung=reader_hung,
        reader_error="\n".join(reader_errors) if reader_errors else None,
    )
