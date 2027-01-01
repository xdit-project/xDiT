"""Run isolated CPU ranks and require both their results and clean process exits.

The CPU tests use this harness when they need fresh ranks. Otherwise they use the
shared rank pool through ``tests/integration/cpu/_ranks.py``.
"""

import faulthandler
import multiprocessing
import signal
import sys
import traceback

import pytest

from tests.integration._process_supervision import supervise_processes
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
    handler_ready = []
    stack_ranks = []
    unavailable_stack_ranks = []

    def build_args(rank, result_queue):
        ready = context.Event()
        handler_ready.append(ready)
        return (worker, rank, world_size, init_method, result_queue, args, ready)

    def before_terminate(processes, hung, _messages):
        nonlocal stack_ranks, unavailable_stack_ranks
        stack_ranks = _stack_dump_candidates(handler_ready, hung)
        unavailable_stack_ranks = [rank for rank in hung if rank not in stack_ranks]
        _dump_worker_stacks(processes, stack_ranks)

    outcome = supervise_processes(
        world_size=world_size,
        timeout=timeout,
        target=_worker_entry,
        build_args=build_args,
        is_error_message=lambda result: result[0] == "error",
        context=context,
        before_terminate=before_terminate,
    )

    results = outcome.messages
    errors = [str(result[2]) for result in results if result[0] == "error"]
    if outcome.reader_error is not None:
        errors.append(outcome.reader_error)
    ranks = [result[1] for result in results]
    problems = []
    if outcome.hung_ranks:
        reason = "after a worker failure" if outcome.failure_seen else "at the timeout"
        pid_details = ", ".join(f"{rank}:{outcome.pids[rank]}" for rank in outcome.hung_ranks)
        problems.append(f"workers still running {reason}: ranks {outcome.hung_ranks} (rank:pid {pid_details})")
    if stack_ranks:
        problems.append(f"stack dump requested for ranks {stack_ranks}; output is in stderr")
    if unavailable_stack_ranks:
        problems.append(f"stack handler unavailable for ranks {unavailable_stack_ranks}; no dump requested")
    if outcome.reader_hung:
        problems.append("result reader did not stop after worker cleanup")
    if outcome.survivors:
        problems.append(f"workers survived SIGKILL: pids {outcome.survivors}")
    if outcome.pre_stop_exitcodes != [0] * world_size:
        problems.append(f"worker exit codes: {outcome.pre_stop_exitcodes}")
    if sorted(ranks) != list(range(world_size)):
        problems.append(f"expected one result per rank, received ranks {ranks}")
    problems.extend(errors)
    if problems:
        pytest.fail("\n".join(problems), pytrace=False)
    return results
