"""Real collectives follow the Attention2D mesh, including noncontiguous SP ranks."""

from unittest.mock import patch

import pytest

pytestmark = pytest.mark.gloo


def _check_mesh(rank, world_size, init_method, result_queue, degrees, expected):
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist

    from xfuser.core.distributed import parallel_state as state
    from xfuser.core.distributed.runtime_state import DiTRuntimeState, _default_engine_config

    with patch.object(state, "set_device"):
        state.init_distributed_environment(
            backend="gloo",
            distributed_init_method=init_method,
            local_rank=rank,
            rank=rank,
            world_size=world_size,
        )
    for _ in range(2):
        state.initialize_model_parallel(backend="gloo", **degrees)
        assert state.is_attention2d_enabled()
        groups = (
            state.get_ulysses_parallel_group(),
            state.get_attention2d_row_group(),
            state.get_attention2d_col_group(),
        )
        assert [dist.get_process_group_ranks(group) for group in groups] == expected[rank]
        assert state.get_ring_parallel_world_size() == 1
        for group in groups:
            value = torch.tensor(rank)
            dist.all_reduce(value, group=group)
            assert value.item() == sum(dist.get_process_group_ranks(group))
        config = _default_engine_config().parallel_config
        assert config.sp_degree == state.get_sequence_parallel_world_size()
        assert config.attn2d_row_degree == degrees["attn2d_row_degree"]
        assert config.attn2d_col_degree == degrees["attn2d_col_degree"]
        runtime = DiTRuntimeState.__new__(DiTRuntimeState)
        runtime._check_distributed_env(config)
        with pytest.raises(ValueError, match="does not match initialized mesh"):
            runtime._check_distributed_env(SimpleNamespace(attn2d_row_degree=1, attn2d_col_degree=1))
        state.destroy_model_parallel()
        assert not state.is_attention2d_enabled()
        with pytest.raises(RuntimeError, match="not initialized"):
            state.get_attention2d_row_group()
    result_queue.put(("returned", rank, True))


@pytest.mark.parametrize(
    "world_size, degrees, expected",
    [
        pytest.param(
            4,
            dict(ulysses_degree=1, attn2d_row_degree=2, attn2d_col_degree=2),
            {
                0: [[0], [0, 1], [0, 2]],
                1: [[1], [0, 1], [1, 3]],
                2: [[2], [2, 3], [0, 2]],
                3: [[3], [2, 3], [1, 3]],
            },
            id="query2-kv2",
        ),
        pytest.param(
            4,
            dict(tensor_parallel_degree=2, ulysses_degree=1, attn2d_row_degree=1, attn2d_col_degree=2),
            {
                0: [[0], [0, 2], [0]],
                1: [[1], [1, 3], [1]],
                2: [[2], [0, 2], [2]],
                3: [[3], [1, 3], [3]],
            },
            id="noncontiguous-sp",
        ),
        pytest.param(
            8,
            dict(ulysses_degree=2, attn2d_row_degree=2, attn2d_col_degree=2),
            {
                0: [[0, 1], [0, 2], [0, 4]],
                1: [[0, 1], [1, 3], [1, 5]],
                2: [[2, 3], [0, 2], [2, 6]],
                3: [[2, 3], [1, 3], [3, 7]],
                4: [[4, 5], [4, 6], [0, 4]],
                5: [[4, 5], [5, 7], [1, 5]],
                6: [[6, 7], [4, 6], [2, 6]],
                7: [[6, 7], [5, 7], [3, 7]],
            },
            id="ulysses2-query2-kv2",
        ),
    ],
)
def test_attention2d_groups_and_lifecycle(tmp_path, run_spawned, world_size, degrees, expected):
    run_spawned(
        _check_mesh,
        f"file://{tmp_path / 'mesh-init'}",
        world_size=world_size,
        args=(degrees, expected),
        timeout=300,
    )
