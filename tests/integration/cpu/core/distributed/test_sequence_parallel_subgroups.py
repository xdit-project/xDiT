"""The Ulysses and ring groups are subgroups of the sequence-parallel group of each rank.

xDiT orders the ranks tensor-parallel first, so with a tensor-parallel degree
above 1 the ranks of a sequence-parallel group are not adjacent. The Ulysses
and ring groups must still divide that group, and not other ranks.
"""

import queue
import time
import traceback

import pytest

pytestmark = pytest.mark.gloo

_WORLD_SIZE = 4


def _worker(rank, world_size, init_method, result_queue, degrees):
    dist = None
    try:
        import sys
        from unittest.mock import patch

        import torch.distributed as dist

        from xfuser.core.distributed import group_coordinator, parallel_state

        with patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )
        # Long-context attention needs CUDA or NPU; the groups do not.
        with (
            patch.dict(parallel_state.env_info, has_long_ctx_attn=True),
            patch.dict(group_coordinator.env_info, has_long_ctx_attn=True),
        ):
            parallel_state.initialize_model_parallel(backend="gloo", **degrees)

        sp_group = parallel_state.get_sp_group()
        ulysses_group = parallel_state.get_ulysses_parallel_group()
        ring_group = parallel_state.get_ring_parallel_group()
        report = {
            "sp": sp_group.ranks,
            "ulysses": dist.get_process_group_ranks(ulysses_group),
            "ring": dist.get_process_group_ranks(ring_group),
            "ulysses_rank": parallel_state.get_ulysses_parallel_rank(),
            "ring_rank": parallel_state.get_ring_parallel_rank(),
            "yunchang_imported": "yunchang" in sys.modules,
        }
        result_queue.put(("returned", rank, report))
    except BaseException:
        result_queue.put(("error", rank, traceback.format_exc()))
    finally:
        try:
            from xfuser.core.distributed import parallel_state

            parallel_state.destroy_model_parallel()
        except BaseException:
            pass
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()


def _run_spawned(torch, init_method, degrees, *, timeout):
    context = torch.multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    processes = [
        context.Process(target=_worker, args=(rank, _WORLD_SIZE, init_method, result_queue, degrees))
        for rank in range(_WORLD_SIZE)
    ]
    for process in processes:
        process.start()

    deadline = time.monotonic() + timeout
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))

    hung = [process.pid for process in processes if process.is_alive()]
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join(5)

    results = []
    while len(results) < _WORLD_SIZE:
        try:
            results.append(result_queue.get(timeout=1))
        except queue.Empty:
            break
    return processes, hung, results


@pytest.mark.parametrize(
    "degrees, expected",
    [
        pytest.param(
            dict(ulysses_degree=2, ring_degree=2),
            {
                0: ([0, 1, 2, 3], [0, 1], [0, 2]),
                1: ([0, 1, 2, 3], [0, 1], [1, 3]),
                2: ([0, 1, 2, 3], [2, 3], [0, 2]),
                3: ([0, 1, 2, 3], [2, 3], [1, 3]),
            },
            id="ulysses2-ring2",
        ),
        pytest.param(
            dict(tensor_parallel_degree=2, ulysses_degree=2),
            {
                0: ([0, 2], [0, 2], [0]),
                1: ([1, 3], [1, 3], [1]),
                2: ([0, 2], [0, 2], [2]),
                3: ([1, 3], [1, 3], [3]),
            },
            id="tp2-ulysses2",
        ),
        pytest.param(
            dict(tensor_parallel_degree=2, ring_degree=2),
            {
                0: ([0, 2], [0], [0, 2]),
                1: ([1, 3], [1], [1, 3]),
                2: ([0, 2], [2], [0, 2]),
                3: ([1, 3], [3], [1, 3]),
            },
            id="tp2-ring2",
        ),
        pytest.param(
            dict(classifier_free_guidance_degree=2, ulysses_degree=2),
            {
                0: ([0, 1], [0, 1], [0]),
                1: ([0, 1], [0, 1], [1]),
                2: ([2, 3], [2, 3], [2]),
                3: ([2, 3], [2, 3], [3]),
            },
            id="cfg2-ulysses2",
        ),
    ],
)
def test_ulysses_and_ring_groups_divide_the_sequence_parallel_group(tmp_path, degrees, expected):
    torch = pytest.importorskip("torch", reason="PyTorch is required for gloo test")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")

    processes, hung, results = _run_spawned(torch, f"file://{tmp_path / 'gloo-init'}", degrees, timeout=300)

    assert not hung, f"hung worker pids: {hung}"
    errors = [result[2] for result in results if result[0] == "error"]
    assert not errors, "\n".join(errors)
    assert [process.exitcode for process in processes] == [0] * _WORLD_SIZE
    reports = {rank: report for _, rank, report in results}
    assert sorted(reports) == list(range(_WORLD_SIZE))
    for rank, (sp, ulysses, ring) in expected.items():
        report = reports[rank]
        assert (report["sp"], report["ulysses"], report["ring"]) == (sp, ulysses, ring), f"rank {rank}"
        assert report["ulysses_rank"] == ulysses.index(rank)
        assert report["ring_rank"] == ring.index(rank)
        # yunchang imports AITER, which initializes the GPU runtime (#1043).
        assert not report["yunchang_imported"], f"rank {rank}"
