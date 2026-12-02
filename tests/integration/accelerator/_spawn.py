"""Run a multi-GPU test body from pytest without torchrun.

Each rank is a spawned interpreter so CUDA and HIP can initialize. The parent
surfaces the child traceback; a non-zero exit alone hides the failure.
The total timeout includes interpreter startup, imports, and the worker body.
Allow ten minutes by default: cold imports on a slow filesystem took 388 s (#817).

When one rank fails, the other ranks often wait in a collective that never
completes. Thus the parent stops waiting _PEER_GRACE seconds after the first
failure. Before it stops a rank that has no result, it sends SIGUSR1, and the
rank writes the stacks of all its threads to stderr. A rank that has a result
but did not exit is only stopped.

A rank sets up the SIGUSR1 handler only when _guard starts, and the handler goes
away when the interpreter shuts down. Outside that time, SIGUSR1 stops the rank
(exit code -10) and the rank writes no stacks. The failure message names these
ranks.
"""

import faulthandler
import os
import queue
import signal
import time
import traceback

import pytest

# After the first rank fails, wait this long for the tracebacks of the other ranks.
_PEER_GRACE = 5
# The longest time between two checks of the ranks.
_POLL_INTERVAL = 0.2
# After SIGUSR1, give a rank this long to write its stacks.
_STACK_DUMP_WAIT = 2


def _require_devices(world_size):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} accelerator devices")
    if not torch.distributed.is_nccl_available():
        pytest.skip("NCCL/RCCL is unavailable")
    return torch


def spawn_accelerator_ranks(worker, tmp_path, *, world_size, timeout=600, init_filename="dist-init", args=()):
    torch = _require_devices(world_size)
    init_method = f"file://{tmp_path / init_filename}"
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
    _stop(processes, alive, dump_stacks=stopped)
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
        details = []
        if stopped:
            pids = [processes[rank].pid for rank in stopped]
            details.append(f"stopped ranks {stopped} (pids {pids}) {reason}")
            # SIGUSR1 stopped these ranks before or after the stack handler was set up.
            no_stacks = [rank for rank in stopped if processes[rank].exitcode == -signal.SIGUSR1]
            stacks = [rank for rank in stopped if rank not in no_stacks]
            if stacks:
                details.append(f"stacks of ranks {stacks} are in stderr")
            if no_stacks:
                details.append(f"ranks {no_stacks} were starting or shutting down and wrote no stacks")
        if exitcodes != [0] * world_size:
            details.append(f"exit codes: {exitcodes}")
        details.extend(errors)
        pytest.fail("\n".join(details))


def _wait_for_ranks(processes, result_queue, deadline):
    """Collect the results until all ranks exit, the deadline passes, or the grace after a failure ends."""
    results = {}
    grace_started = False
    while any(process.is_alive() for process in processes):
        if not grace_started and _failed(results, processes):
            grace_started = True
            deadline = min(deadline, time.monotonic() + _PEER_GRACE)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            rank, error = result_queue.get(timeout=min(remaining, _POLL_INTERVAL))
        except queue.Empty:
            continue
        results[rank] = error
    return results


def _failed(results, processes):
    """Return True when a rank reported an error or exited with a non-zero code."""
    if any(error is not None for error in results.values()):
        return True
    return any(process.exitcode not in (None, 0) for process in processes)


def _stop(processes, ranks, dump_stacks):
    """Stop the ranks. First get the stacks of the ranks in ``dump_stacks``."""
    if not ranks:
        return
    if dump_stacks:
        for rank in dump_stacks:
            try:
                os.kill(processes[rank].pid, signal.SIGUSR1)
            except ProcessLookupError:
                pass
        time.sleep(_STACK_DUMP_WAIT)
    for rank in ranks:
        processes[rank].terminate()
    for rank in ranks:
        processes[rank].join(5)
        if processes[rank].is_alive():
            processes[rank].kill()
            processes[rank].join(5)


def _guard(rank, world_size, init_method, worker, result_queue, args):
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    _set_rank_environment(rank, world_size)
    try:
        worker(rank, world_size, init_method, *args)
    except Exception:
        result_queue.put((rank, f"rank {rank}:\n{traceback.format_exc()}"))
        raise
    result_queue.put((rank, None))


def _set_rank_environment(rank, world_size):
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
