"""When FLUX.3's image blocks run once for all guidance branches, as decided before a call. The calls themselves:
tests/integration/cpu/model_executor/models/test_flux3_shared_image_blocks.py."""

import contextlib
from types import SimpleNamespace

import pytest

pytest.importorskip(
    "diffusers.models.transformers.transformer_flux3", reason="installed diffusers does not include FLUX.3"
)

from xfuser.core.distributed import parallel_state
from xfuser.model_executor.models.transformers import transformer_flux3


@pytest.mark.parametrize(
    ("branches", "sp", "group", "shares"),
    [
        (2, 4, True, True),
        (2, 2, True, True),
        (2, 1, True, False),  # The exchanges cost more than sharing saves.
        (2, 8, True, False),  # 24 heads do not divide over 16 ranks.
        (2, 4, False, False),
    ],
)
def test_the_image_blocks_are_shared_where_heads_and_groups_allow(monkeypatch, branches, sp, group, shares):
    monkeypatch.setattr(transformer_flux3, "get_classifier_free_guidance_world_size", lambda: branches)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: sp)
    monkeypatch.setattr(transformer_flux3, "init_shared_sp_group", lambda: group)
    block = SimpleNamespace(attn=SimpleNamespace())
    model = SimpleNamespace(
        config=SimpleNamespace(num_attention_heads=24), mode_blocks={"image": [block]}, _shares_image_blocks=False
    )

    assert transformer_flux3.xFuserFlux3Transformer2DWrapper.share_image_blocks(model) is shares

    assert model._shares_image_blocks is shares
    assert vars(block.attn) == ({"shared_ulysses_degree": branches * sp} if shares else {})


@pytest.mark.parametrize(("sp", "selected", "checked"), [(2, True, ["group of 4"]), (4, True, []), (2, False, [])])
def test_the_flydsl_exchange_is_checked_over_the_shared_group(monkeypatch, sp, selected, checked):
    """Its start-up check compares the ranks of one branch. It has no exchange over 8 ranks."""
    seen, sizes = [], [sp]
    monkeypatch.setattr(transformer_flux3, "get_classifier_free_guidance_world_size", lambda: 2)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: sp)
    monkeypatch.setattr(transformer_flux3, "init_shared_sp_group", lambda: True)

    @contextlib.contextmanager
    def shared():
        sizes.append(2 * sp)
        yield
        sizes.pop()

    monkeypatch.setattr(transformer_flux3, "shared_sequence_parallel", shared)
    monkeypatch.setattr(transformer_flux3, "get_ulysses_parallel_group", lambda: f"group of {sizes[-1]}")
    monkeypatch.setattr(transformer_flux3.flydsl_ulysses, "selected", lambda: selected)
    monkeypatch.setattr(transformer_flux3.flydsl_ulysses, "preflight", seen.append)
    model = SimpleNamespace(config=SimpleNamespace(num_attention_heads=24), mode_blocks={"image": []})

    assert transformer_flux3.xFuserFlux3Transformer2DWrapper.share_image_blocks(model)
    assert seen == checked


@pytest.mark.parametrize(
    ("branches", "ulysses", "sp", "replica", "dit", "world"),
    [
        (1, 4, 4, 4, 4, 4),
        (2, 2, 4, 8, 8, 8),
        (2, 2, 2, 8, 8, 8),
        (2, 4, 4, 8, 8, 9),
        (2, 4, 4, 8, 16, 16),
    ],
    ids=[
        "no CFG parallelism",
        "ring",
        "pipeline or tensor parallelism",
        "a rank outside the DiT",
        "branches on two nodes",
    ],
)
def test_no_group_of_all_branches_is_made(monkeypatch, branches, ulysses, sp, replica, dit, world):
    monkeypatch.setattr(parallel_state, "get_classifier_free_guidance_world_size", lambda: branches)
    monkeypatch.setattr(
        parallel_state, "get_sp_group", lambda: SimpleNamespace(ulysses_world_size=ulysses, world_size=sp)
    )
    monkeypatch.setattr(parallel_state, "get_model_replica_group", lambda: SimpleNamespace(world_size=replica))
    monkeypatch.setattr(parallel_state, "get_dit_world_size", lambda: dit)
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: SimpleNamespace(world_size=world, cpu_group=None))

    def all_gather_object(hosts, mine, group):  # Two replicas: the first on one node, the second's branches on two.
        hosts[:] = ["node 0"] * 8 + ["node 1"] * 4 + ["node 2"] * 4

    monkeypatch.setattr(parallel_state.torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(parallel_state, "_new_sequence_parallel_subgroups", lambda *args: pytest.fail("made a group"))

    assert parallel_state.init_shared_sp_group() is False
    assert parallel_state._SHARED_SP is None
