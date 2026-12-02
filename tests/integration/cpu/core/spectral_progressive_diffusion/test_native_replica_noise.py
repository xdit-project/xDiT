"""Real Gloo replica ownership through the shared SPD native request interface."""

import functools
import traceback
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.gloo


def _noise_worker(rank, world_size, init_method, result_queue, *, dp, cfg, sp):
    dist = None
    try:
        import torch.distributed as dist

        from tests.integration.spd_native_flow import replica_contract
        from xfuser.core.distributed import parallel_state

        # The only replaced boundary selects an accelerator. Groups and collectives are real.
        with patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )
        owner, output, first_stage, transitions = replica_contract(
            rank, backend="gloo", dp=dp, cfg=cfg, sp=sp, device="cpu"
        )
        result_queue.put(
            ("returned", rank, owner, (output.flatten().tolist(), first_stage.flatten().tolist(), transitions))
        )
    except Exception:  # noqa: BLE001 - preserve child evidence
        result_queue.put(("error", rank, traceback.format_exc()))
    finally:
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("dp,cfg,sp", [(1, 2, 2), (2, 2, 1)])
def test_native_spd_shares_saved_noise_with_replicas_and_keeps_dp_independent(tmp_path, run_spawned, dp, cfg, sp):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    worker = functools.partial(_noise_worker, dp=dp, cfg=cfg, sp=sp)
    processes, hung, survivors, results = run_spawned(
        torch,
        worker,
        f"file://{tmp_path / 'noise-init'}",
        world_size=4,
    )
    assert not survivors and not hung
    assert [process.exitcode for process in processes] == [0] * 4
    assert len(results) == 4 and all(result[0] == "returned" for result in results), results
    by_owner = {}
    for _, rank, owner, observed in results:
        assert by_owner.setdefault(owner, observed) == observed
    assert len(by_owner) == dp
    if dp == 2:
        assert by_owner[0][0] != by_owner[2][0] and by_owner[0][1] != by_owner[2][1]
