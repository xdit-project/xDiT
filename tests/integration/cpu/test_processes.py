"""Exercise result delivery and worker failures with real spawned processes."""

import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

pytestmark = pytest.mark.slow


@pytest.fixture
def run_spawned():
    """These tests check process exits and partial IPC writes, so they need fresh ranks."""
    from tests.integration.cpu._processes import run_spawned

    return run_spawned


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


def _recognizable_blocked_function():
    multiprocessing.Event().wait()


def _blocked_worker(rank, world_size, init_method, result_queue):
    _recognizable_blocked_function()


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
    original_threads = set(threading.enumerate())
    yield
    assert {process.pid for process in multiprocessing.active_children()} <= original
    assert set(threading.enumerate()) <= original_threads


def test_large_results_are_drained_before_workers_exit(tmp_path, run_spawned):
    payload = b"x" * (1024 * 1024)
    results = run_spawned(_large_result, str(tmp_path), world_size=2, timeout=30, args=(payload,))

    assert sorted(results) == [("returned", rank, payload) for rank in range(2)]
    assert all((tmp_path / f"finished-{rank}").exists() for rank in range(2))


def test_success_result_does_not_hide_cleanup_exception(tmp_path, run_spawned):
    with pytest.raises(pytest.fail.Exception, match="cleanup failed after the result") as failure:
        run_spawned(_cleanup_failure, str(tmp_path), world_size=1, timeout=30)
    assert "worker exit codes: [1]" in str(failure.value)


def test_success_result_does_not_hide_cleanup_hang(tmp_path, run_spawned, capfd):
    with pytest.raises(pytest.fail.Exception, match="workers still running at the timeout") as failure:
        run_spawned(_cleanup_hang, str(tmp_path), world_size=1, timeout=10)
    assert (tmp_path / "cleanup-started").exists()
    assert "stack dump requested for ranks [0]" in str(failure.value)
    captured = capfd.readouterr()
    assert "CPU rank 0 (pid" in captured.err
    assert "_cleanup_hang" in captured.err


def test_timeout_dumps_stack_for_worker_without_result(tmp_path, run_spawned, capfd):
    with pytest.raises(pytest.fail.Exception, match="workers still running at the timeout"):
        run_spawned(_blocked_worker, str(tmp_path), world_size=1, timeout=3)
    captured = capfd.readouterr()
    assert "CPU rank 0 (pid" in captured.err
    assert "_recognizable_blocked_function" in captured.err


def test_stack_dump_candidates_skip_workers_without_handlers():
    from tests.integration.cpu._processes import _stack_dump_candidates

    ready = threading.Event()
    ready.set()
    assert _stack_dump_candidates([ready, threading.Event()], [0, 1]) == [0]


@pytest.mark.parametrize("count", [0, 2])
def test_every_rank_must_report_exactly_once(tmp_path, run_spawned, count):
    with pytest.raises(pytest.fail.Exception, match="expected one result per rank"):
        run_spawned(_missing_or_duplicate_result, str(tmp_path), world_size=1, timeout=30, args=(count,))


def test_reported_failure_stops_waiting_peers(tmp_path, run_spawned):
    with pytest.raises(pytest.fail.Exception, match="after a worker failure") as failure:
        run_spawned(_failed_rank_with_waiting_peer, str(tmp_path), world_size=2, timeout=60)
    assert "rank zero failed" in str(failure.value)


def _partial_queue_write(rank, world_size, init_method, result_queue, peer_ready):
    from multiprocessing.connection import Connection

    if rank != 0:
        print("waiting peer started", flush=True)
        peer_ready.set()
        multiprocessing.Event().wait()

    # Start the failure grace period only after the peer is ready. Otherwise a
    # slow peer import can exhaust that period before the fault is exercised.
    if world_size > 1:
        assert peer_ready.wait(60), "waiting peer did not start"

    send = Connection._send

    def exit_after_header(connection, buffer):
        send(connection, buffer)
        # Large messages send a four-byte header before the payload. Inject an
        # abrupt process exit at the IPC boundary, before Python can clean up.
        assert len(buffer) == 4
        print("partial message header sent", flush=True)
        os._exit(7)

    Connection._send = exit_after_header
    result_queue.put(("returned", rank, b"x" * (1024 * 1024)))
    result_queue.close()
    result_queue.join_thread()


def _accelerator_partial_queue_write(rank, world_size, init_method, peer_ready):
    from multiprocessing.connection import Connection

    if rank != 0:
        print("waiting peer started", flush=True)
        peer_ready.set()
        multiprocessing.Event().wait()

    if world_size > 1:
        assert peer_ready.wait(60), "waiting peer did not start"

    send = Connection._send

    def exit_after_header(connection, buffer):
        send(connection, buffer)
        # Large messages send a four-byte header before the payload. Inject an
        # abrupt process exit at the IPC boundary, before Python can clean up.
        assert len(buffer) == 4
        print("partial message header sent", flush=True)
        os._exit(7)

    Connection._send = exit_after_header
    raise RuntimeError("x" * (1024 * 1024))


def _check_partial_queue_write(harness, world_size):
    from tests.integration.accelerator._spawn import run_fresh_accelerator_ranks
    from tests.integration.cpu._processes import run_spawned

    original_threads = set(threading.enumerate())
    peer_ready = multiprocessing.get_context("spawn").Event()
    if harness == "cpu":
        with pytest.raises(pytest.fail.Exception, match=r"worker exit codes: \[7"):
            run_spawned(_partial_queue_write, "unused", world_size=world_size, timeout=60, args=(peer_ready,))
    else:
        with pytest.raises(pytest.fail.Exception, match=r"exit codes: \[7"):
            run_fresh_accelerator_ranks(
                _accelerator_partial_queue_write, "unused", world_size=world_size, timeout=60, args=(peer_ready,)
            )
    assert not multiprocessing.active_children()
    assert set(threading.enumerate()) <= original_threads
    print("worker failure reported", flush=True)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX pipe Connection._send and process groups")
@pytest.mark.parametrize("harness", ["cpu", "accelerator"])
@pytest.mark.parametrize("world_size", [1, 2], ids=["dead-writer", "dead-writer-with-live-peer"])
def test_partial_queue_write_cannot_block_the_supervisor(harness, world_size):
    # An independent process and watchdog keep this regression from hanging
    # pytest if the harness blocks inside Queue.get despite its timeout. Allow
    # time for subprocess startup and bounded cleanup beyond the inner deadline.
    command = [
        sys.executable,
        "-c",
        "from tests.integration.cpu.test_processes import _check_partial_queue_write; "
        f"_check_partial_queue_write({harness!r}, {world_size})",
    ]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            pytest.fail(
                f"{harness} supervisor exceeded the outer watchdog after a partial queue write\n{stdout}\n{stderr}"
            )
    assert process.returncode == 0, stderr
    assert "partial message header sent" in stdout
    assert "worker failure reported" in stdout
    if world_size > 1:
        assert "waiting peer started" in stdout


def _accelerator_large_error(rank, world_size, init_method):
    if rank == 1:
        raise RuntimeError("x" * (1024 * 1024))
    Path(init_method, f"finished-{rank}").touch()


def _accelerator_exit_without_result(rank, world_size, init_method):
    os._exit(0)


def _accelerator_fail_and_stay_alive(rank, world_size, init_method):
    # A non-daemon thread keeps the process alive after the worker raises.
    threading.Thread(target=time.sleep, args=(600,)).start()
    raise RuntimeError("the rank fails and does not exit")


def _accelerator_failed_rank_with_waiting_peer(rank, world_size, init_method):
    if rank == 1:
        raise RuntimeError("rank 1 failed")
    multiprocessing.Event().wait()


def _sleep_and_return_none():
    time.sleep(60)


class _SlowToUnpickle:
    """A rank unpickles its arguments before _guard runs."""

    def __reduce__(self):
        return _sleep_and_return_none, ()


def _accelerator_wait_with_argument(rank, world_size, init_method, argument):
    multiprocessing.Event().wait()


def test_shared_supervision_loads_without_accelerator_runtime():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys, tests.integration._process_supervision; "
            "print(json.dumps([name for name in ('torch', 'xfuser', 'pytest') if name in sys.modules]))",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == []


def test_accelerator_adapter_drains_large_error_payload(tmp_path):
    from tests.integration.accelerator._spawn import run_fresh_accelerator_ranks

    with pytest.raises(pytest.fail.Exception, match="rank 1:"):
        run_fresh_accelerator_ranks(_accelerator_large_error, str(tmp_path), world_size=2, timeout=30)
    assert (tmp_path / "finished-0").exists()


def test_accelerator_adapter_rejects_missing_result_on_clean_exit(tmp_path):
    from tests.integration.accelerator._spawn import run_fresh_accelerator_ranks

    with pytest.raises(pytest.fail.Exception, match="expected one result per rank"):
        run_fresh_accelerator_ranks(_accelerator_exit_without_result, str(tmp_path), world_size=1, timeout=30)


def test_accelerator_adapter_stops_failed_rank_that_stays_alive_without_stack_dump(tmp_path):
    from tests.integration.accelerator._spawn import run_fresh_accelerator_ranks

    with pytest.raises(pytest.fail.Exception) as failure:
        run_fresh_accelerator_ranks(_accelerator_fail_and_stay_alive, str(tmp_path), world_size=1, timeout=30)
    message = str(failure.value)
    assert "the rank fails and does not exit" in message
    assert "stopped ranks" not in message
    assert "exit codes:" in message


def test_accelerator_adapter_failed_rank_stops_waiting_peer(tmp_path):
    from tests.integration.accelerator._spawn import run_fresh_accelerator_ranks

    with pytest.raises(pytest.fail.Exception) as failure:
        run_fresh_accelerator_ranks(_accelerator_failed_rank_with_waiting_peer, str(tmp_path), world_size=2, timeout=60)
    message = str(failure.value)
    assert "rank 1 failed" in message
    assert "stopped ranks [0]" in message
    assert "after a rank failed" in message
    if hasattr(signal, "SIGUSR1"):
        assert "stacks of ranks [0] are in stderr" in message


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="requires SIGUSR1")
def test_accelerator_adapter_reports_rank_stopped_during_startup(tmp_path):
    from tests.integration.accelerator._spawn import run_fresh_accelerator_ranks

    with pytest.raises(pytest.fail.Exception) as failure:
        run_fresh_accelerator_ranks(
            _accelerator_wait_with_argument,
            str(tmp_path),
            world_size=1,
            timeout=3,
            args=(_SlowToUnpickle(),),
        )
    message = str(failure.value)
    assert "stopped ranks [0]" in message
    assert "ranks [0] were starting or shutting down and wrote no stacks" in message
    assert f"exit codes: [{-int(signal.SIGUSR1)}]" in message


def _accelerator_succeed_then_exit_zero_on_sigterm(rank, world_size, init_method):
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    # Keep the process alive after the worker returns normally so it hits the timeout.
    threading.Thread(target=time.sleep, args=(600,)).start()


@pytest.mark.skipif(not hasattr(signal, "SIGTERM"), reason="requires SIGTERM")
def test_accelerator_adapter_fails_reported_rank_that_exits_zero_on_sigterm(tmp_path):
    from tests.integration.accelerator._spawn import run_fresh_accelerator_ranks

    with pytest.raises(pytest.fail.Exception) as failure:
        run_fresh_accelerator_ranks(
            _accelerator_succeed_then_exit_zero_on_sigterm,
            str(tmp_path),
            world_size=1,
            timeout=2,
        )
    message = str(failure.value)
    assert "ranks [0]" in message
    assert "did not exit at the timeout" in message
    assert "stopped ranks" not in message


def test_supervise_processes_derives_hung_ranks_from_exitcode_snapshot():
    from tests.integration._process_supervision import supervise_processes

    class _FakePipe:
        def close(self):
            pass

    class _FakeQueue:
        def __init__(self):
            self._writer = _FakePipe()
            self._reader = _FakePipe()

        def get(self):
            raise EOFError

        def close(self):
            pass

        def join_thread(self):
            pass

    events = []

    class _FakeProcess:
        def __init__(self, *, exit_on_snapshot):
            self.pid = 424242
            self._exit_on_snapshot = exit_on_snapshot
            self.terminated = False
            self.closed = False
            self._snapshot_seen = False

        def start(self):
            pass

        def is_alive(self):
            events.append("is_alive")
            return not self.terminated

        @property
        def exitcode(self):
            events.append("exitcode")
            if self.terminated:
                return 0
            # Simulate a process exiting right before the post-loop snapshot.
            if self._exit_on_snapshot and events.count("exitcode") >= 2:
                self._snapshot_seen = True
                return 0
            return None

        def terminate(self):
            self.terminated = True

        def join(self, timeout=None):
            pass

        def kill(self):
            self.terminated = True

        def close(self):
            self.closed = True

    def run_case(*, exit_on_snapshot):
        events.clear()
        proc = _FakeProcess(exit_on_snapshot=exit_on_snapshot)

        class _FakeContext:
            def Queue(self):
                return _FakeQueue()

            def Process(self, target, args):
                return proc

        seen = {}

        def before_terminate(processes, hung_ranks, messages):
            events.append("before_terminate")
            seen["hung_ranks"] = list(hung_ranks)
            seen["events_before_hook"] = list(events)

        outcome = supervise_processes(
            world_size=1,
            timeout=0.05,
            target=lambda *args: None,
            build_args=lambda rank, result_queue: (rank, result_queue),
            is_error_message=lambda msg: False,
            context=_FakeContext(),
            poll_interval=0.05,
            before_terminate=before_terminate,
        )
        # Wait: ensure the last call before before_terminate is the single snapshot
        # exitcode read (no extra is_alive()/exitcode reap after building hung_ranks).
        assert proc.closed
        return outcome, seen

    live_outcome, live_seen = run_case(exit_on_snapshot=False)
    assert live_seen["hung_ranks"] == [0]
    assert live_outcome.hung_ranks == [0]
    assert live_outcome.pre_stop_exitcodes == [None]
    # After the final poll's is_alive(), no further is_alive() happens before before_terminate.
    last_alive = max(i for i, e in enumerate(live_seen["events_before_hook"]) if e == "is_alive")
    tail_after_last_alive = live_seen["events_before_hook"][last_alive + 1 :]
    assert tail_after_last_alive[-1] == "before_terminate"
    assert "is_alive" not in tail_after_last_alive

    # A worker that exits at the snapshot must not be reported as hung.
    exited_outcome, exited_seen = run_case(exit_on_snapshot=True)
    assert exited_seen["hung_ranks"] == []
    assert exited_outcome.hung_ranks == []
    assert exited_outcome.pre_stop_exitcodes == [0]


def test_supervise_processes_cleans_up_when_reader_start_raises(monkeypatch):
    from tests.integration import _process_supervision as mod

    class _FakePipe:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    fake_queue = None

    class _FakeQueue:
        def __init__(self):
            nonlocal fake_queue
            self._writer = _FakePipe()
            self._reader = _FakePipe()
            self.closed = False
            self.joined = False
            fake_queue = self

        def close(self):
            self.closed = True

        def join_thread(self):
            self.joined = True

    class _FakeProcess:
        def __init__(self):
            self.pid = 434343
            self.terminated = False
            self.closed = False

        def start(self):
            pass

        def is_alive(self):
            return not self.terminated

        @property
        def exitcode(self):
            return -15 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def join(self, timeout=None):
            pass

        def kill(self):
            self.terminated = True

        def close(self):
            self.closed = True

    proc = _FakeProcess()

    class _FakeContext:
        def Queue(self):
            return _FakeQueue()

        def Process(self, target, args):
            return proc

    def boom(self):
        raise RuntimeError("reader thread start boom")

    monkeypatch.setattr(mod.threading.Thread, "start", boom)
    with pytest.raises(RuntimeError, match="reader thread start boom"):
        mod.supervise_processes(
            world_size=1,
            timeout=1,
            target=lambda *args: None,
            build_args=lambda rank, result_queue: (rank, result_queue),
            is_error_message=lambda msg: False,
            context=_FakeContext(),
        )
    assert proc.terminated
    assert proc.closed
    assert fake_queue._writer.closed
    assert fake_queue._reader.closed
    assert fake_queue.closed
    assert fake_queue.joined
