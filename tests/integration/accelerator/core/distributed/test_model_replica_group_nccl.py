"""NCCL/RCCL model-replica groups: each replica gathers and waits only within itself.

tests/integration/cpu/core/distributed/test_model_replica_group.py checks the same
membership over Gloo.
"""

import pytest
import torch

from _spawn import spawn_accelerator_ranks

pytestmark = [pytest.mark.multi_gpu, pytest.mark.slow]

_WORLD_SIZE = 4
_DP_DEGREE = 2
_CFG_DEGREE = 2


def _model_replica_group_worker(rank, world_size, init_method):
    from xfuser.core.distributed import parallel_state

    parallel_state.init_distributed_environment(
        backend="nccl",
        distributed_init_method=init_method,
        local_rank=rank,
        rank=rank,
        world_size=world_size,
    )
    parallel_state.initialize_model_parallel(
        backend="nccl",
        classifier_free_guidance_degree=_CFG_DEGREE,
        data_parallel_degree=_DP_DEGREE,
    )

    replica = parallel_state.get_model_replica_group()
    gathered = replica.all_gather(torch.tensor([rank], dtype=torch.int64, device=f"cuda:{rank}"))

    # Only the first replica enters this extra barrier. The following world
    # barrier proves that the second replica was not required to release it.
    if rank < world_size // _DP_DEGREE:
        replica.barrier()
    parallel_state.get_world_group().barrier()

    first = rank // (world_size // _DP_DEGREE) * (world_size // _DP_DEGREE)
    expected = list(range(first, first + world_size // _DP_DEGREE))
    assert parallel_state.get_data_parallel_rank() == rank // (world_size // _DP_DEGREE)
    assert replica.ranks == expected
    assert gathered.tolist() == expected


def test_model_replica_group_on_real_gpus_without_hanging(tmp_path):
    spawn_accelerator_ranks(_model_replica_group_worker, tmp_path, world_size=_WORLD_SIZE)
