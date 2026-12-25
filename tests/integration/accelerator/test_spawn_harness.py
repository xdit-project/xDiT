"""The spawn harness fails a test soon after a rank fails, and gives the stacks of stopped ranks.

Each test that is about a rank process that exits, or that stops while it starts,
uses new ranks (``fresh_ranks=True``). The other tests also run on the rank pool.
"""

import os
import time

import pytest

from _spawn import spawn_accelerator_ranks


def _fail_on_rank_1(rank, world_size, init_method):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", rank),
    )
    tensor = torch.ones(1, device="cuda")
    dist.all_reduce(tensor)
    torch.cuda.synchronize()
    if rank == 1:
        raise RuntimeError("rank 1 fails on purpose")
    # Rank 0 waits here for rank 1, which never comes.
    dist.all_reduce(tensor)
    torch.cuda.synchronize()


def _wait_forever(rank, world_size, init_method):
    while True:
        time.sleep(1)


def _fail_and_stay_alive(rank, world_size, init_method):
    import threading

    # A non-daemon thread keeps the process alive after the worker raises.
    threading.Thread(target=time.sleep, args=(600,)).start()
    raise RuntimeError("the rank fails and does not exit")


def _sleep_and_return_none():
    time.sleep(60)


class _SlowToUnpickle:
    """A rank unpickles its arguments before _guard runs. This argument keeps the rank there for 60 s."""

    def __reduce__(self):
        return _sleep_and_return_none, ()


def _wait_forever_with_an_argument(rank, world_size, init_method, argument):
    _wait_forever(rank, world_size, init_method)


_FRESH_AND_POOL = [
    pytest.param(True, id="fresh"),
    pytest.param(
        False,
        id="pool",
        marks=pytest.mark.skipif(
            os.environ.get("XFUSER_TEST_FRESH_RANKS") == "1", reason="XFUSER_TEST_FRESH_RANKS=1 turns the pool off"
        ),
    ),
]


@pytest.mark.multi_gpu
@pytest.mark.parametrize("fresh_ranks", _FRESH_AND_POOL)
def test_a_failed_rank_stops_the_peer_that_waits_in_a_collective(tmp_path, fresh_ranks):
    start = time.monotonic()
    with pytest.raises(pytest.fail.Exception) as failure:
        spawn_accelerator_ranks(_fail_on_rank_1, tmp_path, world_size=2, timeout=300, fresh_ranks=fresh_ranks)

    # Without the early stop, the test fails only at the timeout of 300 s.
    assert time.monotonic() - start < 120
    message = str(failure.value)
    assert "rank 1:" in message
    assert "rank 1 fails on purpose" in message
    assert "stopped ranks [0]" in message
    assert "after a rank failed" in message
    assert "stacks of ranks [0] are in stderr" in message


def test_a_failed_rank_that_does_not_exit_is_stopped_without_a_stack_dump(tmp_path):
    start = time.monotonic()
    with pytest.raises(pytest.fail.Exception) as failure:
        spawn_accelerator_ranks(_fail_and_stay_alive, tmp_path, world_size=1, timeout=300, fresh_ranks=True)

    assert time.monotonic() - start < 120
    message = str(failure.value)
    assert "the rank fails and does not exit" in message
    # The rank reported its error, so it is not a stopped rank, and SIGUSR1 (exit code -10) is not sent.
    assert "stopped ranks" not in message
    assert "exit codes: [-15]" in message


@pytest.mark.parametrize("fresh_ranks", _FRESH_AND_POOL)
def test_a_rank_stopped_at_the_timeout_writes_its_stacks(tmp_path, capfd, fresh_ranks):
    with pytest.raises(pytest.fail.Exception) as failure:
        spawn_accelerator_ranks(_wait_forever, tmp_path, world_size=1, timeout=20, fresh_ranks=fresh_ranks)

    assert "stopped ranks [0]" in str(failure.value)
    assert "at the timeout" in str(failure.value)
    assert "stacks of ranks [0] are in stderr" in str(failure.value)
    assert "in _wait_forever" in capfd.readouterr().err


def test_a_rank_stopped_while_it_starts_is_reported_without_stacks(tmp_path):
    with pytest.raises(pytest.fail.Exception) as failure:
        spawn_accelerator_ranks(
            _wait_forever_with_an_argument,
            tmp_path,
            world_size=1,
            timeout=5,
            args=(_SlowToUnpickle(),),
            fresh_ranks=True,
        )

    message = str(failure.value)
    assert "stopped ranks [0]" in message
    assert "ranks [0] were starting or shutting down and wrote no stacks" in message
    assert "stacks of ranks" not in message
    assert "exit codes: [-10]" in message


def _partial_queue_write_worker(rank, world_size, init_method, peer_ready=None):
    from multiprocessing.connection import Connection

    if rank != 0:
        peer_ready.set()
        while True:
            time.sleep(1)

    if peer_ready is not None:
        assert peer_ready.wait(60), "waiting peer did not start"

    send = Connection._send

    def exit_after_header(connection, buffer):
        send(connection, buffer)
        assert len(buffer) == 4
        os._exit(7)

    Connection._send = exit_after_header
    raise RuntimeError("x" * (1024 * 1024))


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX pipe Connection._send")
def test_partial_queue_write_does_not_block_spawn_harness(tmp_path):
    start = time.monotonic()
    with pytest.raises(pytest.fail.Exception) as failure:
        spawn_accelerator_ranks(_partial_queue_write_worker, tmp_path, world_size=1, timeout=60, fresh_ranks=True)

    assert time.monotonic() - start < 120
    assert "exit codes: [7" in str(failure.value)


@pytest.mark.multi_gpu
@pytest.mark.skipif(os.name != "posix", reason="requires POSIX pipe Connection._send")
def test_partial_queue_write_with_waiting_peer_does_not_block_spawn_harness(tmp_path):
    torch = pytest.importorskip("torch")
    peer_ready = torch.multiprocessing.get_context("spawn").Event()
    start = time.monotonic()
    with pytest.raises(pytest.fail.Exception) as failure:
        spawn_accelerator_ranks(
            _partial_queue_write_worker,
            tmp_path,
            world_size=2,
            timeout=60,
            args=(peer_ready,),
            fresh_ranks=True,
        )

    assert time.monotonic() - start < 120
    assert "exit codes: [7" in str(failure.value)
