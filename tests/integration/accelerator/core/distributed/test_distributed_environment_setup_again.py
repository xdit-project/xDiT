"""The same processes set up and destroy the distributed environment many times."""

import gc

import pytest

pytestmark = pytest.mark.multi_gpu

SETUPS = 30
CALLS = 20
# 120 KiB of int32 for each rank.
ELEMENTS = 30720


def _setup_again_worker(rank, world_size, init_method):
    import torch
    import torch.distributed as dist

    from xfuser.core.distributed import init_distributed_environment
    from xfuser.core.distributed.parallel_state import destroy_distributed_environment

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    for setup in range(SETUPS):
        init_distributed_environment(
            rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=f"{init_method}-{setup}"
        )
        try:
            # New tensors for each call, as a test or a request makes them.
            for call in range(CALLS):
                base = (setup * CALLS + call) * 7919
                mine = torch.arange(ELEMENTS, dtype=torch.int32, device=device) + base + rank * ELEMENTS
                gathered = torch.empty(world_size * ELEMENTS, dtype=torch.int32, device=device)
                dist.all_gather_into_tensor(gathered, mine)
                want = torch.arange(world_size * ELEMENTS, dtype=torch.int32, device=device) + base
                wrong = int((gathered != want).sum().item())
                assert wrong == 0, f"setup {setup}, call {call}: {wrong} wrong elements"
            dist.barrier()
        finally:
            destroy_distributed_environment()
        # Free the destroyed process groups, and with them RCCL's buffers, as a long-lived
        # process does over time. Then give the freed memory back to the device, so the next
        # setup allocates new memory.
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def test_collectives_stay_correct_when_the_environment_is_set_up_again(accelerator_ranks):
    accelerator_ranks(_setup_again_worker, world_size=2, timeout=300)
