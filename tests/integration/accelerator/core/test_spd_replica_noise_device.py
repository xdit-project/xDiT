"""Device replica ownership of SPD noise over NCCL/RCCL through the shared native request."""

import pytest

pytestmark = pytest.mark.multi_gpu


def _worker(rank, world_size, init_method, dp, cfg, sp):
    import torch
    import torch.distributed as dist

    from tests.integration.spd_native_flow import replica_contract
    from xfuser.core.distributed import parallel_state

    parallel_state.init_distributed_environment(
        backend="nccl",
        distributed_init_method=init_method,
        local_rank=rank,
        rank=rank,
        world_size=world_size,
    )
    try:
        device = torch.device("cuda", rank)
        owner, output, first_stage, _ = replica_contract(rank, backend="nccl", dp=dp, cfg=cfg, sp=sp, device=device)
        output, first_stage = output.contiguous(), first_stage.contiguous()
        # Gather first so cross-rank assertion failures cannot strand peers in a collective.
        outputs = [torch.empty_like(output) for _ in range(world_size)]
        first_stages = [torch.empty_like(first_stage) for _ in range(world_size)]
        owners = [None] * world_size
        dist.all_gather(outputs, output)
        dist.all_gather(first_stages, first_stage)
        dist.all_gather_object(owners, owner)
        torch.cuda.synchronize(device)
        assert len(set(owners)) == dp
        for other in range(world_size):
            for mine, theirs in ((output, outputs[other]), (first_stage, first_stages[other])):
                if owners[other] == owner:
                    torch.testing.assert_close(theirs, mine, rtol=0, atol=1e-6)
                else:  # independent unit-variance draws differ by order one
                    assert (theirs - mine).abs().max() > 1e-3
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()


def test_native_spd_device_replicas_share_owner_noise(accelerator_ranks):
    accelerator_ranks(_worker, world_size=8, args=(2, 2, 2))
