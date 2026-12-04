"""initialize_runtime_state() without an engine config on more than one rank."""

import traceback

import pytest

pytestmark = pytest.mark.gloo

_WORLD_SIZE = 2


def _worker(rank, world_size, init_method, result_queue, model_parallel):
    dist = None
    try:
        from unittest.mock import patch

        import torch.distributed as dist

        from xfuser.core.distributed import get_runtime_state, initialize_runtime_state, parallel_state

        with patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )
        if model_parallel is not None:
            parallel_state.initialize_model_parallel(backend="gloo", **model_parallel)

        initialize_runtime_state()

        config = get_runtime_state().parallel_config
        degrees = {name: getattr(config, name) for name in ("dp_degree", "cfg_degree", "ulysses_degree", "ring_degree")}
        result_queue.put(("returned", rank, degrees))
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


@pytest.mark.parametrize(
    "model_parallel, expected",
    [
        # Without model-parallel groups each rank runs the whole model.
        pytest.param(None, dict(dp_degree=2, cfg_degree=1, ulysses_degree=1, ring_degree=1), id="no-groups"),
        pytest.param(
            dict(classifier_free_guidance_degree=2),
            dict(dp_degree=1, cfg_degree=2, ulysses_degree=1, ring_degree=1),
            id="cfg",
        ),
        pytest.param(
            dict(data_parallel_degree=2),
            dict(dp_degree=2, cfg_degree=1, ulysses_degree=1, ring_degree=1),
            id="data-parallel",
        ),
        # Sequence parallelism does not need yunchang, which cannot load
        # without an accelerator. Ring parallelism is not here, because the
        # SDPA fallback on CPU has no ring attention.
        pytest.param(
            dict(sequence_parallel_degree=2, ulysses_degree=2),
            dict(dp_degree=1, cfg_degree=1, ulysses_degree=2, ring_degree=1),
            id="ulysses",
        ),
    ],
)
def test_runtime_state_without_engine_config_describes_the_ranks(tmp_path, run_spawned, model_parallel, expected):
    torch = pytest.importorskip("torch", reason="PyTorch is required for gloo test")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")

    results = run_spawned(
        _worker, f"file://{tmp_path / 'gloo-init'}", world_size=_WORLD_SIZE, timeout=300, args=(model_parallel,)
    )

    assert sorted(results, key=lambda result: result[1]) == [
        ("returned", rank, expected) for rank in range(_WORLD_SIZE)
    ]
