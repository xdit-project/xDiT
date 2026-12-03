"""Exercise result delivery and worker failures with real spawned processes."""

import multiprocessing
from pathlib import Path
import signal

import pytest

pytestmark = pytest.mark.slow


def _large_result(rank, world_size, init_method, result_queue, payload):
    result_queue.put(("returned", rank, payload))
    Path(init_method, f"finished-{rank}").touch()


def _cleanup_failure(rank, world_size, init_method, result_queue):
    result_queue.put(("returned", rank, "body passed"))
    raise RuntimeError("cleanup failed after the result")


def _cleanup_hang(rank, world_size, init_method, result_queue):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    result_queue.put(("returned", rank, "body passed"))
    Path(init_method, "cleanup-started").touch()
    multiprocessing.Event().wait()


def _missing_or_duplicate_result(rank, world_size, init_method, result_queue, count):
    for _ in range(count):
        result_queue.put(("returned", rank, "value"))


def _failed_rank_with_waiting_peer(rank, world_size, init_method, result_queue):
    if rank == 0:
        # Existing workers report caught failures through the queue and exit zero.
        result_queue.put(("error", rank, "rank zero failed"))
    else:
        multiprocessing.Event().wait()


@pytest.fixture(autouse=True)
def no_leaked_workers():
    original = {process.pid for process in multiprocessing.active_children()}
    yield
    assert {process.pid for process in multiprocessing.active_children()} <= original


def test_large_results_are_drained_before_workers_exit(tmp_path, run_spawned):
    payload = b"x" * (1024 * 1024)
    results = run_spawned(_large_result, str(tmp_path), world_size=2, timeout=30, args=(payload,))

    assert sorted(results) == [("returned", rank, payload) for rank in range(2)]
    assert all((tmp_path / f"finished-{rank}").exists() for rank in range(2))


def test_success_result_does_not_hide_cleanup_exception(tmp_path, run_spawned):
    with pytest.raises(pytest.fail.Exception, match="cleanup failed after the result") as failure:
        run_spawned(_cleanup_failure, str(tmp_path), world_size=1, timeout=30)
    assert "worker exit codes: [1]" in str(failure.value)


def test_success_result_does_not_hide_cleanup_hang(tmp_path, run_spawned):
    with pytest.raises(pytest.fail.Exception, match="workers still running at the timeout"):
        run_spawned(_cleanup_hang, str(tmp_path), world_size=1, timeout=10)
    assert (tmp_path / "cleanup-started").exists()


@pytest.mark.parametrize("count", [0, 2])
def test_every_rank_must_report_exactly_once(tmp_path, run_spawned, count):
    with pytest.raises(pytest.fail.Exception, match="expected one result per rank"):
        run_spawned(_missing_or_duplicate_result, str(tmp_path), world_size=1, timeout=30, args=(count,))


def test_reported_failure_stops_waiting_peers(tmp_path, run_spawned):
    with pytest.raises(pytest.fail.Exception, match="after a worker failure") as failure:
        run_spawned(_failed_rank_with_waiting_peer, str(tmp_path), world_size=2, timeout=60)
    assert "rank zero failed" in str(failure.value)
