"""Run the test bodies of distributed tests on persistent rank processes.

The CPU and the accelerator integration tests share this pool. A ``SharedRankPool``
starts its ranks when a test needs them for the first time. Each rank imports once,
then runs each test body that the parent sends. A test with world size N runs on
ranks 0 to N-1. After each test body that passes, a rank resets the distributed,
compile, and xDiT state. After each test body, a rank restores its environment and
working directory. The parent replaces the pool after a failure or timeout. Use
``fresh_ranks_requested`` to let ``XFUSER_TEST_FRESH_RANKS=1`` select new ranks.

A pool with ``hide_accelerators=True`` makes the devices invisible to its ranks
before they query a device. Thus the CPU tests and the import-time device checks
of xDiT get the same result on hosts with and without accelerators.

When one rank fails, the other ranks often wait in a collective that never
completes. Thus the parent stops waiting PEER_GRACE seconds after the first
failure. Before it stops a rank that has no result, it sends SIGUSR1, and the
rank writes the stacks of all its threads to stderr.

A pool rank writes its output for a test body to a file below the output
directory of the call, and the parent writes the file to its stderr after the
test body. Thus pytest shows the output with the test that caused it. The return
value of the test body goes through a file, so its size has no limit. A pool rank
exits when the pytest process exits, also when a test body hangs.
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
PEER_GRACE = 5
# The longest time between two checks of the ranks.
POLL_INTERVAL = 0.2
# After SIGUSR1, give a rank this long to write its stacks.
_STACK_DUMP_WAIT = 2
# The longest time between two checks of a waiting pool rank for its parent.
_PARENT_CHECK_INTERVAL = 5
# The prctl option that sends a signal to the process when its parent exits (Linux).
_PR_SET_PDEATHSIG = 1
# An empty value of these variables makes CUDA and HIP show no devices.
_DEVICE_VISIBILITY = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")
# The variables that set_rank_environment sets for one test.
_RANK_ENVIRONMENT = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR")
# New variables with these prefixes or names belong to a test or runtime option and
# must not persist across pooled rank bodies. Library-init variables such as
# AITER_ASM_DIR and TRITON_CACHE_DIR stay intact.
_CONTROLLED_ENV_PREFIXES = (
    "XDIT_",
    "XFUSER_",
    "TORCH",
    "TRITON",
    "CUDA_",
    "HIP_",
    "ROCR_",
    "NCCL_",
    "RCCL_",
    "CUBLAS_",
    "MASTER_",
)
_LAZY_LIBRARY_ENV_NAMES = frozenset({"TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"})


def fresh_ranks_requested(fresh_ranks):
    """Return True when the call or ``XFUSER_TEST_FRESH_RANKS=1`` selects new ranks."""
    return fresh_ranks or os.environ.get("XFUSER_TEST_FRESH_RANKS") == "1"


def hide_accelerators():
    """Make the accelerators invisible to this CPU rank process.

    Call this before the first device query: PyTorch keeps the device count that
    it finds first. Only CPU rank processes call this; it removes access and does
    not select a device.
    """
    for name in _DEVICE_VISIBILITY:
        os.environ[name] = ""


def set_rank_environment(rank, world_size):
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"


def failure_details(errors, stopped, pids, reason, no_stacks=(), exitcodes=None):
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


def dump_stacks(processes, ranks):
    """Send SIGUSR1 to the ranks, and give them the time to write their stacks to stderr."""
    for rank in ranks:
        try:
            os.kill(processes[rank].pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass
    time.sleep(_STACK_DUMP_WAIT)


def reset_rank_state():
    """Remove the state that one test body can leave for the next.

    The harness calls this after each test body that passes, on pool ranks and on
    fresh CPU ranks. Thus a test body does not need its own distributed teardown.
    """
    if "torch" not in sys.modules:
        return
    import gc

    import torch

    from xfuser.core.cache_manager.cache_manager import get_cache_manager
    from xfuser.core.distributed import parallel_state, runtime_state

    # Release the compiled graphs before the communicators: CUDA graphs can contain RCCL kernels.
    if "torch._dynamo" in sys.modules:
        torch._dynamo.reset()
    # The registrations keep the model layers of the test body.
    get_cache_manager().cache.clear()
    gc.collect()
    if "xfuser.core.distributed.attention_a2a" in sys.modules:
        sys.modules["xfuser.core.distributed.attention_a2a"].shutdown_attention_a2a()
    parallel_state.destroy_model_parallel()
    # This also destroys the process groups of a test body that used torch.distributed
    # directly. Then it evicts the L2 caches (ROCm), also when the test body destroyed its
    # communicators itself: RCCL frees buffers whose stale lines can stay in the L2.
    parallel_state.destroy_distributed_environment()
    runtime_state._RUNTIME = None
    if "yunchang.globals" in sys.modules and hasattr(sys.modules["yunchang.globals"], "PROCESS_GROUP"):
        pg = sys.modules["yunchang.globals"].PROCESS_GROUP
        pg.ULYSSES_PG = None
        pg.RING_PG = None
    # xfuser.envs.bind_group_norm can replace the class for the modules built later.
    torch.nn.GroupNorm = torch.nn.modules.normalization.GroupNorm
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class RankPool:
    """Rank processes that run test bodies one after another."""

    def __init__(self, torch, size, *, hide_accelerators=False):
        self.size = size
        context = torch.multiprocessing.get_context("spawn")
        self._tasks = [context.Queue() for _ in range(size)]
        self._results = context.Queue()
        self._processes = [
            context.Process(
                target=_serve,
                args=(rank, os.getpid(), self._tasks[rank], self._results, hide_accelerators),
            )
            for rank in range(size)
        ]
        for process in self._processes:
            process.start()

    def run(self, worker, init_method, world_size, args, timeout, output_dir):
        """Run ``worker`` on ranks 0 to ``world_size - 1``. Return the failure message lines; none means success.

        After a success, ``read_results`` gives the values that the worker returned.
        """
        payload = pickle.dumps((worker, init_method, args))
        for rank in range(world_size):
            log, result = _log_path(output_dir, rank), _result_path(output_dir, rank)
            self._tasks[rank].put((world_size, list(sys.path), str(log), str(result), payload))
        results = self._wait(world_size, time.monotonic() + timeout)
        missing = [rank for rank in range(world_size) if rank not in results]
        stopped = [rank for rank in missing if self._processes[rank].is_alive()]
        failed = len(stopped) < len(missing) or any(error is not None for error in results.values())
        reason = "after a rank failed" if failed else "at the timeout"
        if stopped:
            dump_stacks(self._processes, stopped)
        _write_output([_log_path(output_dir, rank) for rank in range(world_size)])
        errors = [results[rank] for rank in sorted(results) if results[rank] is not None]
        pids = [self._processes[rank].pid for rank in stopped]
        return failure_details(errors, stopped, pids, reason, exitcodes=self.exitcodes(range(world_size)))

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
                deadline = min(deadline, time.monotonic() + PEER_GRACE)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                rank, error = self._results.get(timeout=min(remaining, POLL_INTERVAL))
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


def read_results(output_dir, world_size):
    """Return the values that the worker returned on ranks 0 to ``world_size - 1`` in a ``RankPool.run`` that passed."""
    return [pickle.loads(_result_path(output_dir, rank).read_bytes()) for rank in range(world_size)]


class SharedRankPool:
    """Start a ``RankPool`` when a test needs it, and replace it after a failure.

    A call with a larger world size than the pool replaces the pool with a larger one.
    """

    def __init__(self, *, hide_accelerators=False):
        self._hide_accelerators = hide_accelerators
        self._pool = None
        self.starts = 0

    def run(self, worker, init_method, *, world_size, size, timeout, args, output_dir):
        """Run ``worker(rank, world_size, init_method, *args)`` on the pool. Return the values of ranks 0 to N-1.

        ``size`` is the number of ranks of a new pool. Fail the test if a rank fails.
        """
        if self._pool is not None:
            exited = self._pool.exitcodes(range(self._pool.size))
            if exited:
                # For example, a watchdog thread of the previous test body aborted its rank.
                warnings.warn(
                    f"rank pool: ranks exited after the previous test (exit codes {exited}); starting a new pool"
                )
                self.close(timeout=0)
            elif world_size > self._pool.size:
                self.close()
        if self._pool is None:
            torch = pytest.importorskip("torch")
            self._pool = RankPool(torch, max(size, world_size), hide_accelerators=self._hide_accelerators)
            self.starts += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            details = self._pool.run(worker, init_method, world_size, args, timeout, output_dir)
            if not details:
                return read_results(output_dir, world_size)
        except BaseException:
            self.close(timeout=0)
            raise
        # The ranks can hold broken communicators or a hung collective. Start a new pool for the next test.
        self.close(timeout=0)
        pytest.fail("\n".join(details), pytrace=False)

    def close(self, timeout=10):
        if self._pool is not None:
            self._pool.close(timeout)
            self._pool = None


def _log_path(output_dir, rank):
    return output_dir / f"rank-{rank}.log"


def _result_path(output_dir, rank):
    return output_dir / f"rank-{rank}.result"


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


def _serve(rank, parent_pid, task_queue, result_queue, hide):
    if hide:
        hide_accelerators()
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
        world_size, parent_path, output_path, result_path, payload = task
        _redirect_output(output_path)
        sys.path.extend(entry for entry in parent_path if entry not in sys.path)
        saved_environment = dict(os.environ)
        saved_cwd = os.getcwd()
        set_rank_environment(rank, world_size)
        error = None
        value = None
        try:
            worker, init_method, args = pickle.loads(payload)
            value = worker(rank, world_size, init_method, *args)
        except BaseException:
            error = f"rank {rank}:\n{traceback.format_exc()}"
        if error is None:
            # After a failure, the parent replaces the pool, so the rank reports at once. A reset
            # would wait for the peers that still wait in a collective of the failed test body.
            try:
                reset_rank_state()
            except BaseException:
                error = f"rank {rank}:\nstate reset failed:\n{traceback.format_exc()}"
        _restore_environment(saved_environment)
        os.chdir(saved_cwd)
        if error is None:
            # The parent reads the value only after all ranks passed their body and reset.
            try:
                with open(result_path, "wb") as output:
                    pickle.dump(value, output, protocol=pickle.HIGHEST_PROTOCOL)
            except BaseException:
                error = f"rank {rank}:\nthe return value cannot be written:\n{traceback.format_exc()}"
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
    AITER sets AITER_ASM_DIR, and its C++ kernels abort without it; TorchInductor
    sets TRITON_CACHE_DIR on first compile. Thus those new variables stay. Remove
    new test and runtime variables such as ``XDIT_*`` and ``XFUSER_*``.
    """
    new_controlled = [
        name
        for name in os.environ
        if name not in saved
        and name not in _LAZY_LIBRARY_ENV_NAMES
        and (name in _RANK_ENVIRONMENT or name.startswith(_CONTROLLED_ENV_PREFIXES))
    ]
    for name in (*_RANK_ENVIRONMENT, *new_controlled, *saved):
        if name not in saved:
            os.environ.pop(name, None)
        elif os.environ.get(name) != saved[name]:
            os.environ[name] = saved[name]
