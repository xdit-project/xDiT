"""Run a multi-GPU test body from pytest without torchrun.

Each rank is a spawned interpreter so CUDA and HIP can initialize. The parent
surfaces the child traceback; a non-zero exit alone hides the failure.
The total timeout includes interpreter startup, imports, and the worker body.
Allow ten minutes by default: cold imports on a slow filesystem took 388 s (#817).

By default, the test bodies run on the shared rank pool of
``tests/integration/_rank_pool.py``, with one rank for each visible device. With
``fresh_ranks=True`` or ``XFUSER_TEST_FRESH_RANKS=1``, each test spawns new ranks,
and they exit after the test body.

A new rank sets up the SIGUSR1 handler only when _guard starts, and the handler
goes away when the interpreter shuts down. Outside that time, SIGUSR1 stops the
rank (exit code -10) and the rank writes no stacks. The failure message names
these ranks. A new rank that has a result but did not exit is only stopped.
"""

import faulthandler
import queue
import signal
import time
import traceback

import pytest

from tests.integration._rank_pool import (
    PEER_GRACE,
    POLL_INTERVAL,
    SharedRankPool,
    dump_stacks,
    failure_details,
    fresh_ranks_requested,
    set_rank_environment,
)

_POOL = SharedRankPool()


def _require_devices(world_size):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} accelerator devices")
    if not torch.distributed.is_nccl_available():
        pytest.skip("NCCL/RCCL is unavailable")
    return torch


def spawn_accelerator_ranks(
    worker, tmp_path, *, world_size, timeout=600, init_filename="dist-init", args=(), fresh_ranks=False
):
    """Run ``worker(rank, world_size, init_method, *args)`` on ``world_size`` ranks. Fail the test if a rank fails.

    The ranks come from the rank pool. ``fresh_ranks=True`` spawns new ranks for this
    call, and they exit after the worker. A test needs new ranks when it checks what
    the harness does with a rank process that exits, or that stops while it starts:
    a pool rank does not exit after a test body, and it is ready before it gets one.
    test_spawn_harness.py has these tests. Set ``XFUSER_TEST_FRESH_RANKS=1`` to spawn
    new ranks for each test, for example to find if a failure comes from the state
    that an earlier test left in a pool rank.
    """
    torch = _require_devices(world_size)
    init_method = f"file://{tmp_path / init_filename}"
    if not fresh_ranks_requested(fresh_ranks):
        _POOL.run(
            worker,
            init_method,
            world_size=world_size,
            size=torch.cuda.device_count(),
            timeout=timeout,
            args=args,
            output_dir=tmp_path / f"{init_filename}-output",
        )
        return

    context = torch.multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=_guard,
            args=(rank, world_size, init_method, worker, result_queue, args),
        )
        for rank in range(world_size)
    ]
    deadline = time.monotonic() + timeout
    for process in processes:
        process.start()
    results = _wait_for_ranks(processes, result_queue, deadline)

    alive = [rank for rank, process in enumerate(processes) if process.is_alive()]
    stopped = [rank for rank in alive if rank not in results]
    # Decide the reason before _stop: a stopped rank has a non-zero exit code.
    reason = "after a rank failed" if _failed(results, processes) else "at the timeout"
    _stop(processes, alive, stack_ranks=stopped)
    # A rank that exited has written its result. Read the results that the loop did not get.
    while len(results) < world_size:
        try:
            rank, error = result_queue.get(timeout=1)
        except queue.Empty:
            break
        results[rank] = error

    exitcodes = [process.exitcode for process in processes]
    errors = [results[rank] for rank in sorted(results) if results[rank] is not None]
    if stopped or errors or exitcodes != [0] * world_size:
        pids = [processes[rank].pid for rank in stopped]
        # SIGUSR1 stopped these ranks before or after the stack handler was set up.
        no_stacks = [rank for rank in stopped if processes[rank].exitcode == -signal.SIGUSR1]
        bad_exitcodes = exitcodes if exitcodes != [0] * world_size else None
        pytest.fail("\n".join(failure_details(errors, stopped, pids, reason, no_stacks, bad_exitcodes)))


def _wait_for_ranks(processes, result_queue, deadline):
    """Collect the results until all ranks exit, the deadline passes, or the grace after a failure ends."""
    results = {}
    grace_started = False
    while any(process.is_alive() for process in processes):
        if not grace_started and _failed(results, processes):
            grace_started = True
            deadline = min(deadline, time.monotonic() + PEER_GRACE)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            rank, error = result_queue.get(timeout=min(remaining, POLL_INTERVAL))
        except queue.Empty:
            continue
        results[rank] = error
    return results


def _failed(results, processes):
    """Return True when a rank reported an error or exited with a non-zero code."""
    if any(error is not None for error in results.values()):
        return True
    return any(process.exitcode not in (None, 0) for process in processes)


def _stop(processes, ranks, stack_ranks):
    """Stop the ranks. First get the stacks of the ranks in ``stack_ranks``."""
    if not ranks:
        return
    if stack_ranks:
        dump_stacks(processes, stack_ranks)
    for rank in ranks:
        processes[rank].terminate()
    for rank in ranks:
        processes[rank].join(5)
        if processes[rank].is_alive():
            processes[rank].kill()
            processes[rank].join(5)


def _guard(rank, world_size, init_method, worker, result_queue, args):
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    set_rank_environment(rank, world_size)
    try:
        worker(rank, world_size, init_method, *args)
    except Exception:
        result_queue.put((rank, f"rank {rank}:\n{traceback.format_exc()}"))
        raise
    result_queue.put((rank, None))


def close_pool(timeout=10):
    _POOL.close(timeout)


def pool_starts():
    return _POOL.starts
