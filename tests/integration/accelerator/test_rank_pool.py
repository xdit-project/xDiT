"""The accelerator ranks use the shared rank pool, and the pool removes the NCCL state of a test body.

tests/integration/cpu/test_cpu_ranks.py checks the parts of the shared pool that do
not need a device: output, environment, interruptions, and the exit with pytest.
"""

import os
from pathlib import Path

import pytest

from _spawn import pool_starts, spawn_accelerator_ranks

pytestmark = pytest.mark.skipif(
    os.environ.get("XFUSER_TEST_FRESH_RANKS") == "1", reason="XFUSER_TEST_FRESH_RANKS=1 turns the rank pool off"
)


def _write_pid(rank, world_size, init_method, path):
    Path(path).write_text(str(os.getpid()))


def _pid_of_rank_0(tmp_path, name):
    path = tmp_path / name
    spawn_accelerator_ranks(_write_pid, tmp_path, world_size=1, timeout=300, args=(str(path),))
    return int(path.read_text())


def _fail(rank, world_size, init_method):
    raise RuntimeError("the test body fails on purpose")


def test_the_pool_runs_the_next_test_body_on_the_same_rank(tmp_path):
    assert _pid_of_rank_0(tmp_path, "first") == _pid_of_rank_0(tmp_path, "second")


def test_the_pool_is_replaced_after_a_failure(tmp_path):
    before = _pid_of_rank_0(tmp_path, "before")
    starts = pool_starts()
    with pytest.raises(pytest.fail.Exception, match="the test body fails on purpose"):
        spawn_accelerator_ranks(_fail, tmp_path, world_size=1, timeout=300)

    assert _pid_of_rank_0(tmp_path, "after") != before
    assert pool_starts() == starts + 1


def _leave_a_process_group(rank, world_size, init_method):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=init_method, rank=rank, world_size=world_size, device_id=torch.device("cuda", rank)
    )
    dist.all_reduce(torch.ones(1, device="cuda"))
    torch.cuda.synchronize()


def _check_that_no_process_group_is_left(rank, world_size, init_method):
    import torch
    import torch.distributed as dist

    assert not dist.is_initialized()
    # Unlike the CPU pool, the accelerator pool keeps the devices visible.
    assert torch.cuda.device_count() > 0


def test_a_pool_rank_destroys_the_process_group_that_a_test_body_left(tmp_path):
    spawn_accelerator_ranks(_leave_a_process_group, tmp_path, world_size=1, timeout=300)
    spawn_accelerator_ranks(
        _check_that_no_process_group_is_left, tmp_path, world_size=1, timeout=300, init_filename="dist-init-2"
    )
