"""The rank pool runs the test bodies on the same ranks, and isolates each test body from the next."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from _spawn import close_pool, pool_starts, spawn_accelerator_ranks

pytestmark = pytest.mark.skipif(
    os.environ.get("XFUSER_TEST_FRESH_RANKS") == "1", reason="XFUSER_TEST_FRESH_RANKS=1 turns the rank pool off"
)

_ACCELERATOR_DIR = Path(__file__).resolve().parent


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


def _interrupt_parent(rank, world_size, init_method, parent_pid):
    os.kill(parent_pid, signal.SIGUSR2)
    while True:
        time.sleep(1)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses SIGUSR2 and reads /proc")
def test_the_pool_is_replaced_after_the_parent_wait_is_interrupted(tmp_path):
    before = _pid_of_rank_0(tmp_path, "before")

    def interrupt(signum, frame):
        pytest.fail("parent wait interrupted")

    previous_handler = signal.signal(signal.SIGUSR2, interrupt)
    try:
        with pytest.raises(pytest.fail.Exception, match="parent wait interrupted"):
            spawn_accelerator_ranks(_interrupt_parent, tmp_path, world_size=1, timeout=300, args=(os.getpid(),))

        assert not _running(before), "the interrupted call left its rank running"
        assert _pid_of_rank_0(tmp_path, "after") != before
    finally:
        signal.signal(signal.SIGUSR2, previous_handler)
        close_pool(timeout=0)


def _change_the_environment(rank, world_size, init_method, directory):
    os.environ["XDIT_RANK_POOL_TEST"] = "1"
    os.environ["RANK_POOL_TEST_LIBRARY_VARIABLE"] = "1"
    os.environ["PATH"] += os.pathsep + "/rank-pool-test"
    os.chdir(directory)


def _check_the_environment(rank, world_size, init_method, directory):
    # Only a test sets an XDIT_ variable, so it goes. A library can set other variables at import, so they stay.
    assert "XDIT_RANK_POOL_TEST" not in os.environ
    assert os.environ["RANK_POOL_TEST_LIBRARY_VARIABLE"] == "1"
    assert not os.environ["PATH"].endswith("/rank-pool-test")
    assert os.path.realpath(os.getcwd()) != os.path.realpath(directory)


def test_a_pool_rank_restores_its_environment_and_working_directory(tmp_path):
    pid = _pid_of_rank_0(tmp_path, "before")
    spawn_accelerator_ranks(_change_the_environment, tmp_path, world_size=1, timeout=300, args=(str(tmp_path),))
    spawn_accelerator_ranks(_check_the_environment, tmp_path, world_size=1, timeout=300, args=(str(tmp_path),))

    assert _pid_of_rank_0(tmp_path, "after") == pid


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
    import torch.distributed as dist

    assert not dist.is_initialized()


def test_a_pool_rank_destroys_the_process_group_that_a_test_body_left(tmp_path):
    spawn_accelerator_ranks(_leave_a_process_group, tmp_path, world_size=1, timeout=300)
    spawn_accelerator_ranks(
        _check_that_no_process_group_is_left, tmp_path, world_size=1, timeout=300, init_filename="dist-init-2"
    )


def _write_output(rank, world_size, init_method):
    print(f"stdout of rank {rank}")
    os.write(2, f"stderr of rank {rank}\n".encode())


def test_the_output_of_a_pool_rank_is_in_the_stderr_of_its_test(tmp_path, capfd):
    spawn_accelerator_ranks(_write_output, tmp_path, world_size=1, timeout=300)

    err = capfd.readouterr().err
    assert "----- output of rank 0 -----" in err
    assert "stdout of rank 0" in err
    assert "stderr of rank 0" in err


# A pytest process that starts a pool, gives a test body that hangs to rank 0, and writes the pid of rank 0.
_POOL_PARENT = """
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, {accelerator_dir!r})

import torch
from _spawn import RankPool


def hang(rank, world_size, init_method):
    while True:
        time.sleep(1)


if __name__ == "__main__":
    pool = RankPool(torch, 1)
    threading.Thread(target=pool.run, args=(hang, "", 1, (), 3600, Path({output_dir!r})), daemon=True).start()
    print(pool.pids()[0], flush=True)
    time.sleep(3600)
"""


def _running(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    # An orphan that nobody reaps stays a zombie (state Z) after it exits.
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_pool_rank_exits_when_pytest_is_killed_during_a_test_body(tmp_path):
    script = tmp_path / "pool_parent.py"
    script.write_text(_POOL_PARENT.format(accelerator_dir=str(_ACCELERATOR_DIR), output_dir=str(tmp_path)))
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    rank_pid = None
    try:
        rank_pid = int(parent.stdout.readline())
        time.sleep(3)
        assert _running(rank_pid)
        parent.send_signal(signal.SIGKILL)
        parent.wait(30)

        deadline = time.monotonic() + 30
        while _running(rank_pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not _running(rank_pid)
    finally:
        parent.kill()
        if rank_pid is not None and _running(rank_pid):
            os.kill(rank_pid, signal.SIGKILL)
