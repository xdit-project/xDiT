"""Run isolated CPU ranks and require both their results and clean process exits.

The CPU tests use this harness when they need fresh ranks. Otherwise they use the
shared rank pool through ``tests/integration/cpu/_ranks.py``.
"""

import faulthandler
import multiprocessing
import queue
import signal
import sys
import threading
import time
import traceback

import pytest

from tests.integration._rank_pool import dump_stacks, hide_accelerators, reset_rank_state


def _install_stack_handler(handler_ready):
    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    except (AttributeError, OSError, RuntimeError, ValueError):
        # Platforms without SIGUSR1 or faulthandler support skip the diagnostic
        # signal instead of killing a worker that has no handler.
        return
    handler_ready.set()


def _remove_stack_handler(handler_ready):
    if not handler_ready.is_set():
        return
    try:
        faulthandler.unregister(signal.SIGUSR1)
    except (AttributeError, OSError, RuntimeError, ValueError):
        pass
    finally:
        handler_ready.clear()


def _worker_entry(worker, rank, world_size, init_method, result_queue, args, handler_ready):
    _install_stack_handler(handler_ready)
    # Give fresh ranks the same view of the devices and the same reset as the CPU pool ranks.
    hide_accelerators()
    try:
        worker(rank, world_size, init_method, result_queue, *args)
        reset_rank_state()
    except BaseException:
        # Include failures in worker cleanup, after it has already sent a result.
        result_queue.put(("error", rank, traceback.format_exc()))
        raise
    finally:
        _remove_stack_handler(handler_ready)


def _stack_dump_candidates(handler_ready, hung):
    """Do not signal a worker before its handler exists or after interpreter cleanup."""
    return [rank for rank in hung if handler_ready[rank].is_set()]


def _dump_worker_stacks(processes, ranks):
    if not ranks:
        return
    for rank in ranks:
        print(f"----- CPU rank {rank} (pid {processes[rank].pid}) stack dump -----", file=sys.stderr, flush=True)
    dump_stacks(processes, ranks)


def _read_results(result_queue, received):
    """Keep a partial pipe read out of the thread that enforces the deadline."""
    try:
        while True:
            received.put(result_queue.get())
    except EOFError:
        # All writers have closed. Missing results and nonzero exits are checked
        # by the supervisor, including a worker that sent only a message header.
        pass
    except Exception:
        received.put(("error", -1, f"result queue read failed:\n{traceback.format_exc()}"))
    finally:
        result_queue._reader.close()


def _stop(processes):
    """Reap all started workers, including workers that ignore SIGTERM."""
    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + 5
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            process.kill()
    deadline = time.monotonic() + 5
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    return [process.pid for process in processes if process.is_alive()]


def run_spawned(worker, init_method, *, world_size, timeout=600, args=()):
    """Return one result per rank only after every worker exits successfully.

    Workers accept ``(rank, world_size, init_method, result_queue, *args)`` and
    send one ``(status, rank, *payload)`` tuple. The status ``error`` reports an
    unexpected failure; other statuses belong to the caller's assertions.

    The shared timeout includes startup, imports, and cleanup. Cold imports took
    388 seconds on a slow filesystem (#817). After a failure, allow five seconds
    for peer diagnostics before stopping the remaining workers.
    """
    if world_size < 1 or timeout <= 0:
        raise ValueError("world_size and timeout must be positive")
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    received = queue.Queue()
    reader = None
    processes = []
    handler_ready = []
    results = []
    hung = []
    rank_pids = {}
    stack_ranks = []
    unavailable_stack_ranks = []
    deadline = time.monotonic() + timeout
    failure_seen = False
    try:
        for rank in range(world_size):
            ready = context.Event()
            process = context.Process(
                target=_worker_entry,
                args=(worker, rank, world_size, init_method, result_queue, args, ready),
            )
            process.start()
            processes.append(process)
            handler_ready.append(ready)

        # The parent never writes. Closing its copy lets the reader reach EOF
        # after workers exit or are stopped, even with an incomplete message.
        result_queue._writer.close()
        reader = threading.Thread(target=_read_results, args=(result_queue, received), daemon=True)
        reader.start()

        while any(process.is_alive() for process in processes):
            failed = any(result[0] == "error" for result in results) or any(
                process.exitcode not in (None, 0) for process in processes
            )
            if failed and not failure_seen:
                failure_seen = True
                deadline = min(deadline, time.monotonic() + 5)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # This queue is local to the parent. Its timeout covers the whole
            # read; multiprocessing.Queue only times out before a header arrives.
            try:
                results.append(received.get(timeout=min(0.1, remaining)))
            except queue.Empty:
                pass

        hung = [rank for rank, process in enumerate(processes) if process.is_alive()]
        rank_pids = {rank: processes[rank].pid for rank in hung}
        stack_ranks = _stack_dump_candidates(handler_ready, hung)
        unavailable_stack_ranks = [rank for rank in hung if rank not in stack_ranks]
        exitcodes = [process.exitcode for process in processes]
    finally:
        # Also close on partial startup failure, before any reader was started.
        result_queue._writer.close()
        _dump_worker_stacks(processes, stack_ranks)
        survivors = _stop(processes)
        reader_hung = False
        if reader is not None:
            reader.join(5)
            reader_hung = reader.is_alive()
        else:
            result_queue._reader.close()
        result_queue.close()
        result_queue.join_thread()
        for process in processes:
            if not process.is_alive():
                process.close()

    # The IPC reader has finished or exhausted its cleanup budget. Only read
    # the local queue here; a dead writer can leave the IPC queue incomplete.
    while True:
        try:
            results.append(received.get_nowait())
        except queue.Empty:
            break

    errors = [str(result[2]) for result in results if result[0] == "error"]
    ranks = [result[1] for result in results]
    problems = []
    if hung:
        reason = "after a worker failure" if failure_seen else "at the timeout"
        pid_details = ", ".join(f"{rank}:{rank_pids[rank]}" for rank in hung)
        problems.append(f"workers still running {reason}: ranks {hung} (rank:pid {pid_details})")
    if stack_ranks:
        problems.append(f"stack dump requested for ranks {stack_ranks}; output is in stderr")
    if unavailable_stack_ranks:
        problems.append(f"stack handler unavailable for ranks {unavailable_stack_ranks}; no dump requested")
    if reader_hung:
        problems.append("result reader did not stop after worker cleanup")
    if survivors:
        problems.append(f"workers survived SIGKILL: pids {survivors}")
    if exitcodes != [0] * world_size:
        problems.append(f"worker exit codes: {exitcodes}")
    if sorted(ranks) != list(range(world_size)):
        problems.append(f"expected one result per rank, received ranks {ranks}")
    problems.extend(errors)
    if problems:
        pytest.fail("\n".join(problems), pytrace=False)
    return results
