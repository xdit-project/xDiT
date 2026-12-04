"""The Ulysses and ring groups are subgroups of the sequence-parallel group of each rank.

xDiT orders the ranks tensor-parallel first, so with a tensor-parallel degree
above 1 the ranks of a sequence-parallel group are not adjacent. The Ulysses
and ring groups must still divide that group, and not other ranks.
"""

import traceback

import pytest

pytestmark = pytest.mark.gloo

_WORLD_SIZE = 4


def _worker(rank, world_size, init_method, result_queue, degrees):
    try:
        import sys
        from unittest.mock import patch

        import torch.distributed as dist

        from xfuser.core.distributed import parallel_state

        with patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )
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
def test_ulysses_and_ring_groups_divide_the_sequence_parallel_group(tmp_path, run_spawned, degrees, expected):
    torch = pytest.importorskip("torch", reason="PyTorch is required for gloo test")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")

    # Fresh ranks: the test checks which modules the setup imports for the first time.
    results = run_spawned(
        _worker,
        f"file://{tmp_path / 'gloo-init'}",
        world_size=_WORLD_SIZE,
        timeout=300,
        args=(degrees,),
        fresh_ranks=True,
    )

    reports = {rank: report for _, rank, report in results}
    for rank, (sp, ulysses, ring) in expected.items():
        report = reports[rank]
        assert (report["sp"], report["ulysses"], report["ring"]) == (sp, ulysses, ring), f"rank {rank}"
        assert report["ulysses_rank"] == ulysses.index(rank)
        assert report["ring_rank"] == ring.index(rank)
        # yunchang imports AITER, which initializes the GPU runtime (#1043).
        assert not report["yunchang_imported"], f"rank {rank}"
