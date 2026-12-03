"""Run CPU rank workers on the shared rank pool, or on fresh ranks.

CPU workers accept ``(rank, world_size, init_method, result_queue, *args)`` and
send one ``(status, rank, *payload)`` tuple. The status ``error`` reports an
unexpected failure; other statuses belong to the caller's assertions. The ranks
see no accelerator, on the pool and on fresh ranks. Tests that check process exit
or the first import of a module need fresh ranks.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from tests.integration._rank_pool import SharedRankPool, fresh_ranks_requested
from tests.integration.cpu._processes import run_spawned


class _Results:
    """Take the place of the result queue of a CPU worker on a pool rank."""

    def __init__(self, rank):
        self.rank = rank
        self.values = []
        self.error = None

    def put(self, value, block=True, timeout=None):
        if not isinstance(value, tuple) or len(value) < 2 or value[1] != self.rank:
            self.error = f"invalid result from rank {self.rank}: {value!r}"
            raise ValueError(self.error)
        if value[0] == "error":
            self.error = str(value[2]) if len(value) > 2 else "worker reported an error"
            raise RuntimeError(self.error)
        self.values.append(value)


def _run_worker(rank, world_size, init_method, worker, args):
    results = _Results(rank)
    worker(rank, world_size, init_method, results, *args)
    # A worker can catch the error that put raised. The error stays a failure.
    if results.error is not None:
        raise RuntimeError(results.error)
    if len(results.values) != 1:
        raise RuntimeError(f"expected one result per rank, rank {rank} sent {len(results.values)}")
    return results.values[0]


class CpuRanks:
    """Run CPU workers on up to ``size`` pool ranks. Eight is the largest world size of the CPU suite."""

    def __init__(self, size=8):
        if size < 1:
            raise ValueError("pool size must be positive")
        self.size = size
        self._pool = SharedRankPool(hide_accelerators=True)

    def run(self, worker, init_method, *, world_size, output_dir, timeout=600, args=(), fresh_ranks=False):
        """Return the results of ranks 0 to N-1 after all worker bodies and rank resets pass.

        ``fresh_ranks=True`` or ``XFUSER_TEST_FRESH_RANKS=1`` selects new ranks.
        """
        if world_size < 1 or timeout <= 0:
            raise ValueError("world_size and timeout must be positive")
        if fresh_ranks_requested(fresh_ranks):
            return run_spawned(worker, init_method, world_size=world_size, timeout=timeout, args=args)
        with TemporaryDirectory(prefix="cpu-ranks-", dir=output_dir) as directory:
            return self._pool.run(
                _run_worker,
                init_method,
                world_size=world_size,
                size=self.size,
                timeout=timeout,
                args=(worker, args),
                output_dir=Path(directory),
            )

    def close(self, timeout=10):
        self._pool.close(timeout)
