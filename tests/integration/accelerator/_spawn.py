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
import signal
import traceback

import pytest

from tests.integration._process_supervision import supervise_processes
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
_SIGUSR1 = getattr(signal, "SIGUSR1", None)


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

    run_fresh_accelerator_ranks(
        worker,
        init_method,
        world_size=world_size,
        timeout=timeout,
        args=args,
        context=torch.multiprocessing.get_context("spawn"),
    )


def run_fresh_accelerator_ranks(worker, init_method, *, world_size, timeout=600, args=(), context=None):
    """Run ``worker(rank, world_size, init_method, *args)`` on newly spawned supervised ranks."""
    stopped = []

    def before_terminate(processes, hung_ranks, messages):
        nonlocal stopped
        reported = {rank for rank, _ in messages}
        stopped = [rank for rank in hung_ranks if rank not in reported]
        if stopped and _SIGUSR1 is not None:
            dump_stacks(processes, stopped)

    outcome = supervise_processes(
        world_size=world_size,
        timeout=timeout,
        target=_guard,
        build_args=lambda rank, result_queue: (rank, world_size, init_method, worker, result_queue, args),
        is_error_message=lambda message: message[1] is not None,
        context=context,
        peer_grace=PEER_GRACE,
        poll_interval=POLL_INTERVAL,
        before_terminate=before_terminate,
    )
    results = {}
    reported_ranks = []
    for rank, error in outcome.messages:
        results[rank] = error
        reported_ranks.append(rank)

    reason = "after a rank failed" if outcome.failure_seen else "at the timeout"
    errors = [results[rank] for rank in sorted(results) if results[rank] is not None]
    if outcome.reader_error is not None:
        errors.append(outcome.reader_error)
    extra_problems = []
    hung_after_report = [rank for rank in outcome.hung_ranks if rank not in stopped]
    if hung_after_report:
        hung_pids = [outcome.pids[rank] for rank in hung_after_report]
        extra_problems.append(f"ranks {hung_after_report} (pids {hung_pids}) did not exit {reason}")
    if outcome.reader_hung:
        extra_problems.append("result reader did not stop after worker cleanup")
    if outcome.survivors:
        extra_problems.append(f"workers survived SIGKILL: pids {outcome.survivors}")
    if not stopped and sorted(reported_ranks) != list(range(world_size)):
        extra_problems.append(f"expected one result per rank, received ranks {reported_ranks}")

    if outcome.hung_ranks or errors or outcome.exitcodes != [0] * world_size or extra_problems:
        pids = [outcome.pids[rank] for rank in stopped]
        # SIGUSR1 stopped these ranks before or after the stack handler was set up.
        no_stacks = [rank for rank in stopped if _SIGUSR1 is not None and outcome.exitcodes[rank] == -_SIGUSR1]
        bad_exitcodes = outcome.exitcodes if outcome.exitcodes != [0] * world_size else None
        details = failure_details(errors, stopped, pids, reason, no_stacks, bad_exitcodes)
        details.extend(extra_problems)
        pytest.fail("\n".join(details))


def _guard(rank, world_size, init_method, worker, result_queue, args):
    if _SIGUSR1 is not None:
        faulthandler.register(_SIGUSR1, all_threads=True)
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
