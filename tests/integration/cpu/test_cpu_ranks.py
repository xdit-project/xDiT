"""The shared rank pool runs CPU test bodies on the same ranks, isolates them, and hides the accelerators."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.integration.cpu._ranks import CpuRanks

pytestmark = [pytest.mark.gloo, pytest.mark.slow]

_POOL_ONLY = pytest.mark.skipif(
    os.environ.get("XFUSER_TEST_FRESH_RANKS") == "1", reason="XFUSER_TEST_FRESH_RANKS=1 turns the rank pool off"
)
_REPOSITORY_DIR = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def cpu_ranks():
    """Give this module its own small pool, so that a replaced pool does not slow the other modules."""
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("Gloo distributed support is unavailable")
    ranks = CpuRanks(size=2)
    yield ranks
    ranks.close()


def _collect(rank, world_size, init_method, results, payload=b""):
    import torch
    import torch.distributed as dist

    from xfuser.core.cache_manager.cache_manager import get_cache_manager
    from xfuser.core.distributed import parallel_state, runtime_state
    from xfuser.core.distributed import attention_a2a

    assert not dist.is_initialized()
    assert not parallel_state.model_parallel_is_initialized()
    assert runtime_state._RUNTIME is None
    assert not get_cache_manager().cache
    assert not attention_a2a._OP_CACHE
    assert torch.nn.GroupNorm is torch.nn.modules.normalization.GroupNorm
    assert "XDIT_CPU_RANKS_TEST" not in os.environ
    assert "XFUSER_CPU_RANKS_TEST" not in os.environ
    assert os.environ["RANK"] == str(rank)
    assert os.environ["WORLD_SIZE"] == str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size, init_method=init_method)
    value = torch.tensor(rank + 1)
    dist.all_reduce(value)
    results.put(("returned", rank, (os.getpid(), value.item(), payload)))
    # The process group stays open on purpose: the rank reset must destroy it before the next body.


def _pids(results):
    return [pid for _, _, (pid, _, _) in results]


@_POOL_ONLY
def test_reuse_supports_changing_world_sizes_and_large_results(tmp_path, run_spawned):
    pids = {}
    payload = b"x" * (1024 * 1024)
    for index, size in enumerate((2, 1, 2)):
        returned = run_spawned(
            _collect, f"file://{tmp_path / str(index)}", world_size=size, timeout=120, args=(payload,)
        )
        for status, rank, (pid, total, received) in returned:
            assert status == "returned"
            assert total == size * (size + 1) // 2
            assert received == payload
            assert pids.setdefault(rank, pid) == pid


@_POOL_ONLY
def test_a_larger_world_size_replaces_the_pool_with_a_larger_one(tmp_path, run_spawned):
    before = _pids(run_spawned(_collect, f"file://{tmp_path / 'two'}", world_size=2, timeout=120))
    larger = _pids(run_spawned(_collect, f"file://{tmp_path / 'three'}", world_size=3, timeout=120))
    after = _pids(run_spawned(_collect, f"file://{tmp_path / 'again'}", world_size=3, timeout=120))

    assert not set(before) & set(larger)
    assert larger == after


def _device_view(rank, world_size, init_method, results):
    import torch

    visibility = (os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("HIP_VISIBLE_DEVICES"))
    results.put(("returned", rank, (visibility, torch.cuda.is_available(), torch.cuda.device_count())))


@pytest.mark.parametrize("fresh_ranks", [False, True], ids=["pool", "fresh"])
def test_cpu_ranks_see_no_accelerator(tmp_path, run_spawned, fresh_ranks):
    ((_, _, view),) = run_spawned(_device_view, str(tmp_path), world_size=1, timeout=120, fresh_ranks=fresh_ranks)

    assert view == (("", ""), False, 0)


def _leave_state(rank, world_size, init_method, results):
    """Leave each kind of state that the rank reset must remove. These leaks are the subject of the test."""
    import torch
    from unittest.mock import patch

    from xfuser.core.cache_manager.cache_manager import get_cache_manager
    from xfuser.core.distributed import parallel_state, runtime_state
    from xfuser.core.distributed import attention_a2a

    with patch.object(parallel_state, "set_device"):
        parallel_state.init_distributed_environment(
            backend="gloo",
            distributed_init_method=f"file://{Path(init_method) / 'left-open'}",
            local_rank=rank,
            rank=rank,
            world_size=world_size,
        )
    parallel_state.initialize_model_parallel(backend="gloo")

    runtime_state._RUNTIME = SimpleNamespace(test=True)
    get_cache_manager().register_cache_entry(torch.nn.Linear(1, 1), "attn")
    attention_a2a._OP_CACHE[("cpu-ranks-test",)] = SimpleNamespace()
    torch.nn.GroupNorm = object
    os.environ["XDIT_CPU_RANKS_TEST"] = "1"
    os.environ["XFUSER_CPU_RANKS_TEST"] = "1"
    os.chdir(init_method)
    results.put(("returned", rank, os.getpid()))


@_POOL_ONLY
def test_cpu_state_is_removed_before_the_next_body(tmp_path, run_spawned):
    ((_, _, before),) = run_spawned(_leave_state, str(tmp_path), world_size=1, timeout=120)
    ((_, _, (after, total, _)),) = run_spawned(_collect, f"file://{tmp_path / 'next'}", world_size=1, timeout=120)

    assert before == after
    assert total == 1


def _fail(rank, world_size, init_method, results, mode):
    if mode == "reported":
        try:
            results.put(("error", rank, "caught worker failure"))
        except RuntimeError:
            pass
        results.put(("returned", rank, "error must not become success"))
    elif mode == "after_result":
        results.put(("returned", rank, "body passed"))
        raise RuntimeError("the body failed after the result")
    elif mode == "duplicate":
        results.put(("returned", rank, None))
        results.put(("returned", rank, None))
    elif mode == "reset":
        from xfuser.core.distributed import parallel_state

        def failed_reset():
            raise RuntimeError("CPU reset failed")

        # This patch stays on purpose: the failed call replaces the pool, so no later body sees it.
        parallel_state.destroy_model_parallel = failed_reset
        results.put(("returned", rank, None))
    elif mode == "timeout":
        import threading

        Path(init_method).touch()
        threading.Event().wait()
    # With mode "missing", the worker returns without a result.


@_POOL_ONLY
@pytest.mark.parametrize(
    "mode, message",
    [
        ("reported", "caught worker failure"),
        ("after_result", "the body failed after the result"),
        ("missing", "expected one result per rank"),
        ("duplicate", "expected one result per rank"),
        ("reset", "CPU reset failed"),
        ("timeout", "at the timeout"),
    ],
)
def test_failed_calls_do_not_return_results_and_replace_the_pool(tmp_path, run_spawned, mode, message):
    ((_, _, (before, _, _)),) = run_spawned(_collect, f"file://{tmp_path / 'before'}", world_size=1, timeout=120)
    with pytest.raises(pytest.fail.Exception, match=message):
        run_spawned(_fail, str(tmp_path / "started"), world_size=1, timeout=3, args=(mode,))
    if mode == "timeout":
        assert (tmp_path / "started").exists()
    ((_, _, (after, _, _)),) = run_spawned(_collect, f"file://{tmp_path / 'after'}", world_size=1, timeout=120)

    assert before != after


def _identity(rank, world_size, init_method, results):
    results.put(("returned", rank, os.getpid()))


def _leak_inductor_setting(rank, world_size, init_method, results):
    import torch._inductor.config as inductor_config

    inductor_config.coordinate_descent_tuning = not inductor_config.coordinate_descent_tuning
    results.put(("returned", rank, os.getpid()))


def _scoped_inductor_patch(rank, world_size, init_method, results):
    import torch._inductor.config as inductor_config

    with inductor_config.patch(coordinate_descent_tuning=not inductor_config.coordinate_descent_tuning):
        pass
    results.put(("returned", rank, os.getpid()))


@_POOL_ONLY
def test_pool_rank_fails_and_replaces_pool_on_leaked_global_state(tmp_path, run_spawned):
    ((_, _, before),) = run_spawned(_identity, str(tmp_path), world_size=1, timeout=120)
    ((_, _, same),) = run_spawned(_scoped_inductor_patch, str(tmp_path), world_size=1, timeout=120)
    assert same == before

    with pytest.raises(pytest.fail.Exception, match="torch._inductor.config.coordinate_descent_tuning"):
        run_spawned(_leak_inductor_setting, str(tmp_path), world_size=1, timeout=120)

    ((_, _, after),) = run_spawned(_identity, str(tmp_path), world_size=1, timeout=120)
    assert after != before


@pytest.mark.parametrize("use_environment", [False, True], ids=["argument", "environment"])
def test_a_call_can_require_fresh_processes(tmp_path, run_spawned, monkeypatch, use_environment):
    if use_environment:
        monkeypatch.setenv("XFUSER_TEST_FRESH_RANKS", "1")
    pids = []
    for _ in range(2):
        ((status, rank, pid),) = run_spawned(
            _identity, str(tmp_path), world_size=1, timeout=120, fresh_ranks=not use_environment
        )
        assert (status, rank) == ("returned", 0)
        pids.append(pid)

    assert pids[0] != pids[1]


def _write_output(rank, world_size, init_method, results):
    print(f"stdout of rank {rank}")
    os.write(2, f"stderr of rank {rank}\n".encode())
    results.put(("returned", rank, None))


@_POOL_ONLY
def test_the_output_of_a_pool_rank_is_in_the_stderr_of_its_test(tmp_path, run_spawned, capfd):
    run_spawned(_write_output, str(tmp_path), world_size=1, timeout=120)

    err = capfd.readouterr().err
    assert "----- output of rank 0 -----" in err
    assert "stdout of rank 0" in err
    assert "stderr of rank 0" in err


def _interrupt_parent(rank, world_size, init_method, results, parent_pid):
    results.put(("returned", rank, os.getpid()))
    os.kill(parent_pid, signal.SIGUSR2)
    while True:
        time.sleep(1)


def _running(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    # An orphan that nobody reaps stays a zombie (state Z) after it exits.
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


@_POOL_ONLY
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses SIGUSR2 and reads /proc")
def test_the_pool_is_replaced_after_the_parent_wait_is_interrupted(tmp_path, run_spawned):
    ((_, _, (before, _, _)),) = run_spawned(_collect, f"file://{tmp_path / 'before'}", world_size=1, timeout=120)

    def interrupt(signum, frame):
        pytest.fail("parent wait interrupted")

    previous_handler = signal.signal(signal.SIGUSR2, interrupt)
    try:
        with pytest.raises(pytest.fail.Exception, match="parent wait interrupted"):
            run_spawned(_interrupt_parent, str(tmp_path), world_size=1, timeout=120, args=(os.getpid(),))
    finally:
        signal.signal(signal.SIGUSR2, previous_handler)

    assert not _running(before), "the interrupted call left its rank running"
    ((_, _, (after, _, _)),) = run_spawned(_collect, f"file://{tmp_path / 'after'}", world_size=1, timeout=120)
    assert after != before


# A pytest process that starts a pool, gives a test body that hangs to rank 0, and writes the pid of rank 0.
_POOL_PARENT = """
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, {repository_dir!r})

import torch
from tests.integration._rank_pool import RankPool


def hang(rank, world_size, init_method):
    while True:
        time.sleep(1)


if __name__ == "__main__":
    pool = RankPool(torch, 1, hide_accelerators=True)
    threading.Thread(target=pool.run, args=(hang, "", 1, (), 3600, Path({output_dir!r})), daemon=True).start()
    print(pool.pids()[0], flush=True)
    time.sleep(3600)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_pool_rank_exits_when_pytest_is_killed_during_a_test_body(tmp_path):
    script = tmp_path / "pool_parent.py"
    script.write_text(_POOL_PARENT.format(repository_dir=str(_REPOSITORY_DIR), output_dir=str(tmp_path)))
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
