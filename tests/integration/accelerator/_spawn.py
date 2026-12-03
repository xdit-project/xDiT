"""Run a multi-GPU test body from pytest without torchrun.

Each rank is a spawned interpreter so CUDA and HIP can initialize. The parent
surfaces the child traceback; a non-zero exit alone hides the failure.
The total timeout includes interpreter startup, imports, and the worker body.
Allow ten minutes by default: cold imports on a slow filesystem took 388 s (#817).

By default, one ``RankPool`` with a rank for each visible device runs the test
bodies of the session. Each rank imports once, then runs each test body that the
parent sends. A test with world size N runs on ranks 0 to N-1. After each test
body that passes, a rank resets the distributed and compile state. After each
test body, a rank restores its environment and working directory. The parent
replaces the pool after a failure or timeout. With ``fresh_ranks=True`` or
``XFUSER_TEST_FRESH_RANKS=1``, each test spawns new ranks, and they exit after
the test body.

When one rank fails, the other ranks often wait in a collective that never
completes. Thus the parent stops waiting _PEER_GRACE seconds after the first
failure. Before it stops a rank that has no result, it sends SIGUSR1, and the
rank writes the stacks of all its threads to stderr. A new rank that has a result
but did not exit is only stopped.

A new rank sets up the SIGUSR1 handler only when _guard starts, and the handler
goes away when the interpreter shuts down. Outside that time, SIGUSR1 stops the
rank (exit code -10) and the rank writes no stacks. The failure message names
these ranks. A pool rank sets up the handler before it gets its first test body.

A pool rank writes its output for a test body to a file below the ``tmp_path`` of
the test, and the parent writes the file to its stderr after the test body. Thus
pytest shows the output with the test that caused it. A pool rank exits when the
pytest process exits, also when a test body hangs.
"""

import ctypes
import faulthandler
import os
import pickle
import queue
import signal
import sys
import time
import traceback
import warnings

import pytest

# After the first rank fails, wait this long for the tracebacks of the other ranks.
_PEER_GRACE = 5
# The longest time between two checks of the ranks.
_POLL_INTERVAL = 0.2
# After SIGUSR1, give a rank this long to write its stacks.
_STACK_DUMP_WAIT = 2
# The longest time between two checks of a waiting pool rank for its parent.
_PARENT_CHECK_INTERVAL = 5
# The prctl option that sends a signal to the process when its parent exits (Linux).
_PR_SET_PDEATHSIG = 1

_pool = None
_pool_starts = 0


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
    if not fresh_ranks and os.environ.get("XFUSER_TEST_FRESH_RANKS") != "1":
        _run_in_pool(torch, worker, init_method, world_size, timeout, args, tmp_path / f"{init_filename}-output")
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
        pids = [processes[rank].pid for rank in stopped]
        # SIGUSR1 stopped these ranks before or after the stack handler was set up.
        no_stacks = [rank for rank in stopped if processes[rank].exitcode == -signal.SIGUSR1]
        bad_exitcodes = exitcodes if exitcodes != [0] * world_size else None
        pytest.fail("\n".join(_failure_details(errors, stopped, pids, reason, no_stacks, bad_exitcodes)))


def _failure_details(errors, stopped, pids, reason, no_stacks=(), exitcodes=None):
    """Return the lines of a failure message: the stopped ranks, the exit codes, then the rank errors."""
    details = []
    if stopped:
        details.append(f"stopped ranks {stopped} (pids {pids}) {reason}")
        stacks = [rank for rank in stopped if rank not in no_stacks]
        if stacks:
            details.append(f"stacks of ranks {stacks} are in stderr")
        if no_stacks:
            details.append(f"ranks {no_stacks} were starting or shutting down and wrote no stacks")
    if exitcodes:
        details.append(f"exit codes: {exitcodes}")
    details.extend(errors)
    return details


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
        _dump_stacks(processes, dump_stacks)
    for rank in ranks:
        processes[rank].terminate()
    for rank in ranks:
        processes[rank].join(5)
        if processes[rank].is_alive():
            processes[rank].kill()
            processes[rank].join(5)


def _dump_stacks(processes, ranks):
    """Send SIGUSR1 to the ranks, and give them the time to write their stacks to stderr."""
    for rank in ranks:
        try:
            os.kill(processes[rank].pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass
    time.sleep(_STACK_DUMP_WAIT)


def _guard(rank, world_size, init_method, worker, result_queue, args):
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    _set_rank_environment(rank, world_size)
    try:
        worker(rank, world_size, init_method, *args)
    except Exception:
        result_queue.put((rank, f"rank {rank}:\n{traceback.format_exc()}"))
        raise
    result_queue.put((rank, None))


# The variables that _set_rank_environment sets for one test.
_RANK_ENVIRONMENT = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR")


def _set_rank_environment(rank, world_size):
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"


def _run_in_pool(torch, worker, init_method, world_size, timeout, args, output_dir):
    global _pool, _pool_starts
    if _pool is not None:
        exited = _pool.exitcodes(range(_pool.size))
        if exited:
            # For example, a watchdog thread of the previous test body aborted its rank.
            warnings.warn(f"rank pool: ranks exited after the previous test (exit codes {exited}); starting a new pool")
            close_pool(timeout=0)
    if _pool is None:
        _pool = RankPool(torch, torch.cuda.device_count())
        _pool_starts += 1
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        details = _pool.run(worker, init_method, world_size, args, timeout, output_dir)
    except BaseException:
        close_pool(timeout=0)
        raise
    if details:
        # The ranks can hold broken communicators or a hung collective. Start a new pool for the next test.
        close_pool(timeout=0)
        pytest.fail("\n".join(details))


def close_pool(timeout=10):
    global _pool
    if _pool is not None:
        _pool.close(timeout)
        _pool = None


def pool_starts():
    return _pool_starts


class RankPool:
    """One rank process for each device. The processes run test bodies one after another."""

    def __init__(self, torch, size):
        self.size = size
        context = torch.multiprocessing.get_context("spawn")
        self._tasks = [context.Queue() for _ in range(size)]
        self._results = context.Queue()
        self._processes = [
            context.Process(target=_serve, args=(rank, os.getpid(), self._tasks[rank], self._results))
            for rank in range(size)
        ]
        for process in self._processes:
            process.start()

    def run(self, worker, init_method, world_size, args, timeout, output_dir):
        """Run ``worker`` on ranks 0 to ``world_size - 1``. Return the failure message lines; none means success."""
        payload = pickle.dumps((worker, init_method, args))
        outputs = [output_dir / f"rank-{rank}.log" for rank in range(world_size)]
        for rank in range(world_size):
            self._tasks[rank].put((world_size, list(sys.path), str(outputs[rank]), payload))
        results = self._wait(world_size, time.monotonic() + timeout)
        missing = [rank for rank in range(world_size) if rank not in results]
        stopped = [rank for rank in missing if self._processes[rank].is_alive()]
        failed = len(stopped) < len(missing) or any(error is not None for error in results.values())
        reason = "after a rank failed" if failed else "at the timeout"
        if stopped:
            _dump_stacks(self._processes, stopped)
        _write_output(outputs)
        errors = [results[rank] for rank in sorted(results) if results[rank] is not None]
        pids = [self._processes[rank].pid for rank in stopped]
        return _failure_details(errors, stopped, pids, reason, exitcodes=self.exitcodes(range(world_size)))

    def _wait(self, world_size, deadline):
        """Collect the results until each rank has one or exited, the deadline passes, or the grace after a failure ends."""
        results = {}
        grace_started = False
        while True:
            waiting = [rank for rank in range(world_size) if rank not in results and self._processes[rank].is_alive()]
            if not waiting:
                break
            exited = len(results) + len(waiting) < world_size
            if not grace_started and (exited or any(error is not None for error in results.values())):
                grace_started = True
                deadline = min(deadline, time.monotonic() + _PEER_GRACE)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                rank, error = self._results.get(timeout=min(remaining, _POLL_INTERVAL))
            except queue.Empty:
                continue
            results[rank] = error
        # A rank can put its result and then exit. Read the results that the loop did not get.
        while len(results) < world_size:
            try:
                rank, error = self._results.get(timeout=0.1)
            except queue.Empty:
                break
            results[rank] = error
        return results

    def pids(self):
        return [process.pid for process in self._processes]

    def exitcodes(self, ranks):
        """Return the exit codes of the ranks in ``ranks`` that exited."""
        return {rank: self._processes[rank].exitcode for rank in ranks if not self._processes[rank].is_alive()}

    def close(self, timeout=10):
        for process, task_queue in zip(self._processes, self._tasks):
            if process.is_alive():
                task_queue.put(None)
        deadline = time.monotonic() + timeout
        for process in self._processes:
            process.join(max(0.0, deadline - time.monotonic()))
        for process in self._processes:
            if process.is_alive():
                process.kill()
                process.join(5)


def _write_output(paths):
    """Write the output of the pool ranks for one test body to stderr, where pytest captures it for the test."""
    for rank, path in enumerate(paths):
        try:
            output = path.read_text(errors="replace")
        except FileNotFoundError:
            continue
        if output:
            sys.stderr.write(f"----- output of rank {rank} -----\n{output}")
            if not output.endswith("\n"):
                sys.stderr.write("\n")
    sys.stderr.flush()


def _serve(rank, parent_pid, task_queue, result_queue):
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    _exit_with_parent(parent_pid)
    while True:
        try:
            task = task_queue.get(timeout=_PARENT_CHECK_INTERVAL)
        except queue.Empty:
            if os.getppid() != parent_pid:
                return
            continue
        if task is None:
            return
        world_size, parent_path, output_path, payload = task
        _redirect_output(output_path)
        sys.path.extend(entry for entry in parent_path if entry not in sys.path)
        saved_environment = dict(os.environ)
        saved_cwd = os.getcwd()
        _set_rank_environment(rank, world_size)
        error = None
        try:
            worker, init_method, args = pickle.loads(payload)
            worker(rank, world_size, init_method, *args)
        except BaseException:
            error = f"rank {rank}:\n{traceback.format_exc()}"
        if error is None:
            # After a failure, the parent replaces the pool, so the rank reports at once. A reset
            # would wait for the peers that still wait in a collective of the failed test body.
            try:
                _reset_rank_state()
            except BaseException:
                error = f"rank {rank}:\nstate reset failed:\n{traceback.format_exc()}"
        _restore_environment(saved_environment)
        os.chdir(saved_cwd)
        _flush_output()
        result_queue.put((rank, error))


def _exit_with_parent(parent_pid):
    """Kill this rank when the pytest process exits, also when a test body hangs.

    A pool rank waits for its next test without a time limit. Without this, the ranks
    of a pytest process that was killed keep their device memory until somebody stops
    them. A rank cannot be a daemon process, because Inductor starts compile workers.
    """
    try:
        ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    except (OSError, AttributeError):
        pass  # Not Linux: _serve checks its parent while it waits for a test body.
    if os.getppid() != parent_pid:
        os._exit(1)


def _redirect_output(path):
    """Send the output of this rank to ``path``: Python, C and C++ output, and stack dumps."""
    _flush_output()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)


def _flush_output():
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        ctypes.CDLL(None).fflush(None)
    except (OSError, AttributeError):
        pass


def _restore_environment(saved):
    """Restore the variables that existed before the test, and keep most new ones.

    Libraries set variables when the test imports them and read them again later:
    AITER sets AITER_ASM_DIR, and its C++ kernels abort without it. Thus a new
    variable can stay. Only a test sets an ``XDIT_`` variable, for example
    XDIT_SDMA_WAIT_S, and xDiT reads it at each use. Thus remove the new ones.
    """
    new_xdit = [name for name in os.environ if name.startswith("XDIT_") and name not in saved]
    for name in (*_RANK_ENVIRONMENT, *new_xdit, *saved):
        if name not in saved:
            os.environ.pop(name, None)
        elif os.environ.get(name) != saved[name]:
            os.environ[name] = saved[name]


def _reset_rank_state():
    """Remove the state that one test body can leave for the next."""
    import gc

    import torch

    from xfuser.core.distributed import parallel_state, runtime_state

    # Release the compiled graphs before the communicators: CUDA graphs can contain RCCL kernels.
    if "torch._dynamo" in sys.modules:
        torch._dynamo.reset()
    gc.collect()
    parallel_state.destroy_model_parallel()
    # This also destroys the process groups of a test body that used torch.distributed
    # directly. Then it evicts the L2 caches (ROCm), also when the test body destroyed its
    # communicators itself: RCCL frees buffers whose stale lines can stay in the L2.
    parallel_state.destroy_distributed_environment()
    runtime_state._RUNTIME = None
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
