"""Distributed tests for model-replica process-group membership.

tests/integration/accelerator/core/distributed/test_model_replica_group_nccl.py
checks the same membership over NCCL/RCCL.
"""

import traceback
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.gloo

_WORLD_SIZE = 4
_DP_DEGREE = 2
_CFG_DEGREE = 2


def _model_replica_group_worker(rank, world_size, init_method, result_queue):
    try:
        import torch

        from xfuser.core.distributed import parallel_state

        with patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )
        parallel_state.initialize_model_parallel(
            backend="gloo",
            classifier_free_guidance_degree=_CFG_DEGREE,
            data_parallel_degree=_DP_DEGREE,
        )

        replica = parallel_state.get_model_replica_group()
        gathered = replica.all_gather(torch.tensor([rank], dtype=torch.int64))

        # Only the first replica enters this extra barrier. The following world
        # barrier proves that the second replica was not required to release it.
        if rank < world_size // _DP_DEGREE:
            replica.barrier()
        parallel_state.get_world_group().barrier()

        result_queue.put(
            (
                "returned",
                rank,
                parallel_state.get_data_parallel_rank(),
                replica.ranks,
                gathered.tolist(),
            )
        )
    except Exception:  # noqa: BLE001 - report arbitrary child failures to the parent
        result_queue.put(("error", rank, traceback.format_exc()))


@pytest.mark.slow
def test_model_replica_group_on_cpu_without_hanging(tmp_path, run_spawned):
    torch = pytest.importorskip("torch", reason="PyTorch is required for distributed process-group tests")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")

    results = run_spawned(
        _model_replica_group_worker,
        f"file://{tmp_path / 'model-replica-gloo-init'}",
        world_size=_WORLD_SIZE,
    )

    assert all(result[0] == "returned" for result in results), results
    facts = {
        rank: (dp_rank, replica_ranks, gathered_ranks) for _, rank, dp_rank, replica_ranks, gathered_ranks in results
    }
    assert facts == {
        0: (0, [0, 1], [0, 1]),
        1: (0, [0, 1], [0, 1]),
        2: (1, [2, 3], [2, 3]),
        3: (1, [2, 3], [2, 3]),
    }
