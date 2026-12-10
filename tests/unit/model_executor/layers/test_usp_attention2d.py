from types import SimpleNamespace

import pytest
import torch

from xfuser.core.attention.spec import AttentionBackendType as B
from xfuser.model_executor.layers import attention2d, usp, usp_attention2d
from xfuser.model_executor.layers.usp_attention2d import Plan, recipe_for


@pytest.mark.parametrize(
    "backend, recipe",
    [
        (B.AITER_BF16, "bf16"),
        (B.SDPA_FLASH, "bf16"),
        (B.AITER_FP8, "fp8"),
        (B.AITER_BF16FP8, "bf16fp8"),
        (B.AITER_I8FP8, "i8fp8"),
        (B.AITER_MXFP8, "mxfp8"),
        (B.AITER_F8F6, "f8f6"),
        (B.AITER_MXFP6, "f6f8"),
        (B.AITER_F6F6, "mxfp6"),
        (B.AITER_F6F4, "f6f4"),
        (B.AITER_MXFP4, "mxfp4"),
        (B.AITER_F4F4, "mxfp4"),
    ],
)
def test_backend_selects_the_recipe_of_its_mha_v4_row(backend, recipe):
    assert recipe_for(backend) == recipe


@pytest.mark.parametrize("backend", [B.SAGE, B.AITER_F8F6_SPARGE])
def test_quantizing_backend_without_a_recipe_has_none(backend):
    # The call then takes the generic Attention2D path with the backend itself.
    assert recipe_for(backend) is None


def _fused_path(monkeypatch, grid=(2, 2), ulysses=2, grid_reason=None):
    monkeypatch.setattr(usp_attention2d, "_available", lambda: True)
    monkeypatch.setattr(usp_attention2d, "selected", lambda: True)
    monkeypatch.setattr(usp_attention2d, "_recipes", lambda: tuple(set(usp_attention2d._RECIPES.values())) + ("bf16",))
    monkeypatch.setattr(usp_attention2d, "_grid_shape", lambda: grid)
    monkeypatch.setattr(usp_attention2d, "_grid", lambda: ("grid", grid_reason))
    monkeypatch.setattr(usp_attention2d, "_grid_reason", lambda: grid_reason)
    monkeypatch.setattr(usp_attention2d, "get_ulysses_parallel_world_size", lambda: ulysses)


def test_a_compiled_caller_reads_the_stored_value_without_computing_it_again(monkeypatch):
    monkeypatch.setattr(usp_attention2d, "_ONCE", {})
    calls = []

    @usp_attention2d._once
    def probe():
        calls.append(1)
        return 3

    probe()
    compiled = torch.compile(lambda x: x * probe(), backend="eager", fullgraph=True)
    assert compiled(torch.ones(1)).item() == 3
    assert calls == [1]


@pytest.mark.parametrize(
    "available, recipes, backend, serves",
    [
        (True, ("bf16", "fp8"), B.AITER_FP8, True),
        (True, ("bf16",), B.AITER_FP8, False),
        (True, ("bf16", "fp8"), B.SAGE, False),
        (True, ("bf16", "fp8"), B.SDPA, True),
        (True, ("bf16",), B.AITER_BF16, True),
        (False, ("bf16", "fp8"), B.AITER_FP8, False),
    ],
)
def test_serves_only_backends_the_installed_op_has_a_recipe_for(monkeypatch, available, recipes, backend, serves):
    monkeypatch.setattr(usp_attention2d, "_available", lambda: available)
    monkeypatch.setattr(usp_attention2d, "_recipes", lambda: recipes)
    assert usp_attention2d.serves(backend) is serves


@pytest.mark.parametrize(
    "selected, backend, grid, sp, multiple",
    [
        (False, B.AITER_F6F6, (8, 1), 8, 8),
        (True, B.AITER_BF16, (8, 1), 8, 8),
        (True, B.AITER_I8FP8, (8, 1), 8, 8),
        (True, B.AITER_F6F6, (8, 1), 8, 1024),
        (True, B.AITER_MXFP4, (2, 2), 8, 512),
        (True, B.AITER_MXFP6, (2, 1), 6, 768),
    ],
)
def test_tiled_recipe_pads_to_whole_tiles_per_chunk(monkeypatch, selected, backend, grid, sp, multiple):
    from xfuser.core import distributed

    _fused_path(monkeypatch, grid)
    monkeypatch.setattr(usp_attention2d, "selected", lambda: selected)
    monkeypatch.setattr(distributed, "get_runtime_state", lambda: SimpleNamespace(attention_backend=backend))
    assert usp_attention2d.pad_multiple(sp) == multiple


@pytest.mark.parametrize(
    "current, scheduled, multiple",
    [
        (B.AITER_I8FP8, [B.AITER_I8FP8, B.AITER_MXFP4, B.AITER_I8FP8], 1024),
        (B.AITER_MXFP4, [B.AITER_I8FP8, B.AITER_MXFP4, B.AITER_I8FP8], 1024),
        (B.AITER_I8FP8, [B.AITER_I8FP8, B.AITER_BF16], 8),
    ],
)
def test_scheduled_tiled_recipe_pads_on_every_step(monkeypatch, current, scheduled, multiple):
    from xfuser.core import distributed

    _fused_path(monkeypatch, (8, 1))
    state = SimpleNamespace(attention_backend=current, attention_schedule=SimpleNamespace(backends=scheduled))
    monkeypatch.setattr(distributed, "get_runtime_state", lambda: state)
    assert usp_attention2d.pad_multiple(8) == multiple


@pytest.mark.parametrize(
    "selected, grid_reason, calls",
    [(True, None, [("grid", 4)]), (True, "its K/V groups of 4 ranks span hosts", []), (False, None, [])],
)
def test_reserve_queues_reserves_the_ops_sdma_queues_when_it_can_run(monkeypatch, selected, grid_reason, calls):
    import sys
    from types import ModuleType

    made = []
    op = ModuleType("aiter.ops.fused_gather_attention")
    op.reserve_sdma_queues = lambda group, node_size: made.append((group, node_size))
    monkeypatch.setitem(sys.modules, "aiter.ops.fused_gather_attention", op)
    if "aiter.ops" in sys.modules:
        monkeypatch.setattr(sys.modules["aiter.ops"], "fused_gather_attention", op, raising=False)
    _fused_path(monkeypatch, (4, 2), grid_reason=grid_reason)
    monkeypatch.setattr(usp_attention2d, "selected", lambda: selected)
    usp_attention2d.reserve_queues()
    assert made == calls


def _qkv(heads=4, seq=64, head_dim=128):
    return [torch.empty(1, heads, seq, head_dim, dtype=torch.bfloat16, device="meta") for _ in range(3)]


@pytest.mark.parametrize(
    "backend, seq, head_dim, options, recipe, reason",
    [
        (B.AITER_BF16, 64, 128, {}, "bf16", None),
        (B.AITER_FP8, 64, 128, {}, "fp8", None),
        (B.AITER_MXFP4, 64, 128, {}, "mxfp4", None),
        (B.AITER_MXFP4, 48, 128, {}, None, "multiple of 128"),
        (B.AITER_BF16, 64, 64, {}, None, "head dim 64"),
        (B.AITER_BF16, 64, 128, {"joint": True}, None, "joint"),
        (B.AITER_BF16, 64, 128, {"kv_head_repeat": 2}, None, "different shapes"),
        (B.AITER_BF16, 64, 128, {"attention_kwargs": {"seqlens_k": 1}}, None, "seqlens_k"),
        (B.AITER_BF16, 64, 128, {"attention_kwargs": {"valid_kv_len": 400}}, "bf16", None),
        (B.AITER_BF16, 64, 128, {"attention_kwargs": {"valid_kv_len": 300}}, None, "beyond the last chunk"),
        (B.SAGE, 64, 128, {}, None, "no recipe"),
        (B.AITER_BF16_SPARGE, 64, 128, {}, None, "sparse"),
    ],
)
def test_plan_takes_the_calls_the_op_covers(monkeypatch, backend, seq, head_dim, options, recipe, reason):
    # A 2x2 grid with Ulysses 2: the op sees 128-token chunks of 2 heads, 512 keys in all.
    _fused_path(monkeypatch)
    settings = dict(backend=backend, joint=False, kv_head_repeat=1, attention_kwargs=None) | options
    plan = usp_attention2d.plan(*_qkv(seq=seq, head_dim=head_dim), **settings)
    assert plan.recipe == recipe
    assert (plan.reason is None) if reason is None else reason in plan.reason


def test_plan_leaves_a_grid_across_hosts_to_the_generic_path(monkeypatch):
    _fused_path(monkeypatch, grid_reason="its K/V groups of 2 ranks span hosts")
    plan = usp_attention2d.plan(*_qkv(), backend=B.AITER_BF16, joint=False, kv_head_repeat=1, attention_kwargs=None)
    assert plan == Plan(None, "its K/V groups of 2 ranks span hosts")


def test_plan_is_silent_where_the_op_does_not_exist(monkeypatch):
    monkeypatch.setattr(usp_attention2d, "_available", lambda: False)
    plan = usp_attention2d.plan(*_qkv(), backend=B.AITER_BF16, joint=False, kv_head_repeat=1, attention_kwargs=None)
    assert plan == Plan(None)


def _usp_on_attention2d(monkeypatch, backend, plan):
    runtime = SimpleNamespace(fp8_comms=None, attention_backend=backend)
    monkeypatch.setattr(usp, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(usp, "runtime_state_is_initialized", lambda: False)
    monkeypatch.setattr(usp, "is_attention2d_enabled", lambda: True)
    monkeypatch.setattr(usp.usp_sdma, "selected", lambda: False)
    monkeypatch.setattr(usp, "_ft_c_input_all_to_all", lambda tensor: tensor)
    monkeypatch.setattr(usp, "_ft_c_output_all_to_all", lambda tensor: tensor)
    monkeypatch.setattr(usp, "get_attention2d_row_group", lambda: None)
    monkeypatch.setattr(usp, "get_attention2d_col_group", lambda: None)
    monkeypatch.setattr(usp_attention2d, "plan", lambda *args, **kwargs: plan)
    calls = []
    monkeypatch.setattr(usp_attention2d, "run", lambda q, k, v, **kwargs: calls.append(("fused", kwargs)) or q + 1)
    monkeypatch.setattr(attention2d, "attention2d_attn", lambda fn, q, k, v, **kwargs: calls.append("generic") or q + 2)
    return calls


def test_usp_runs_a_planned_call_on_the_fused_path(monkeypatch):
    # AITER_FP8 returns no LSE, so the generic path would refuse it; the op runs its own recipe.
    calls = _usp_on_attention2d(monkeypatch, B.AITER_FP8, Plan("fp8"))
    query = torch.zeros(1, 2, 3, 128, dtype=torch.bfloat16)
    output = usp.USP(query, query, query)
    assert calls == [("fused", {"recipe": "fp8", "attention_kwargs": None})]
    torch.testing.assert_close(output, query + 1)


def test_usp_takes_the_generic_path_when_the_plan_refuses(monkeypatch):
    calls = _usp_on_attention2d(monkeypatch, B.SDPA_FLASH, Plan(None, "head dim 64 (128 only)"))
    query = torch.zeros(1, 2, 3, 64)
    output = usp.USP(query, query, query)
    assert calls == ["generic"]
    torch.testing.assert_close(output, query + 2)
