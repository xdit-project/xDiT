"""SPD transition resets on real Cache-DiT contexts (CPU, no distributed state)."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.cache.adapters.cache_dit.spd import spd_cache_transition_hook

cache_dit = pytest.importorskip("cache_dit")
from cache_dit.caching.cache_contexts import CachedContextManager  # noqa: E402

PREFIX = "blocks_Fn_residual"
SETTLED, INTERMEDIATE = SimpleNamespace(last=True), SimpleNamespace(last=False)


def cached_transformer(manager, name, config, calibrator=None):
    """Mirror what Cache-DiT's adapter leaves on a transformer, with one block context."""
    kwargs = {"cache_config": config}
    if calibrator is not None:
        kwargs["calibrator_config"] = calibrator
    manager.reset_context(name, **kwargs)
    return SimpleNamespace(_context_manager=manager, _context_names=[name], _context_kwargs=kwargs)


def step(manager, name, cfg=False):
    """Run one pipeline step of a context the way UnifiedBlocks does; return its cache decisions."""
    manager.set_context(name)
    decisions = []
    for _ in range(2 if cfg else 1):
        residual = torch.ones(1, 4, 8)
        manager.mark_step_begin()
        can_cache = manager.can_cache(residual, prefix=PREFIX)
        if can_cache:
            manager.add_cached_step()
        else:
            manager.set_Fn_buffer(residual, prefix=PREFIX)
            manager.set_Bn_buffer(residual, prefix="blocks_Bn_residual")
        decisions.append(can_cache)
    return decisions


def test_transition_forces_recompute_and_keeps_counters():
    manager = CachedContextManager(name="pipe")
    config = cache_dit.DBCacheConfig(max_warmup_steps=2, residual_diff_threshold=0.5, num_inference_steps=12)
    calibrator = cache_dit.TaylorSeerCalibratorConfig(taylorseer_order=1)
    transformer = cached_transformer(manager, "blocks", config, calibrator)
    hook = spd_cache_transition_hook(transformer)

    before = [step(manager, "blocks")[0] for _ in range(5)]
    context = manager.get_context("blocks")
    calibrator_state = context.calibrator
    calibrator_state.update(torch.ones(2), name="x")
    cached_steps, executed = context.get_cached_steps(), context.executed_steps

    hook(SETTLED)

    assert before == [False, False, True, True, True]
    assert manager.get_context("blocks") is context
    assert context.buffers == {}
    assert calibrator_state.states["x"].current_step == -1
    assert calibrator_state.states["x"].state["dY_current"][0] is None
    assert (context.executed_steps, context.get_cached_steps()) == (executed, cached_steps)
    assert config.steps_computation_mask is None  # later requests rebuild from this config
    after = [step(manager, "blocks")[0] for _ in range(4)]
    assert after == [False, False, True, True]
    assert context.get_cached_steps() == cached_steps + [7, 8]


def test_separate_cfg_keeps_static_mask_outside_the_window():
    manager = CachedContextManager(name="pipe")
    mask = [1, 0, 0, 1, 0, 0, 0, 0, 1, 1]
    config = cache_dit.DBCacheConfig(
        max_warmup_steps=1,
        num_inference_steps=10,
        enable_separate_cfg=True,
        steps_computation_mask=mask,
        steps_computation_policy="static",
    )
    hook = spd_cache_transition_hook(cached_transformer(manager, "blocks", config))
    for _ in range(4):
        step(manager, "blocks", cfg=True)
    context = manager.get_context("blocks")
    assert context.executed_steps == 4
    assert context.transformer_executed_steps == 8

    hook(SETTLED)

    assert context.cache_config.steps_computation_mask == [1, 0, 0, 1, 1, 0, 0, 0, 1, 1]
    assert context.cache_config.steps_computation_policy == "static"
    assert mask == [1, 0, 0, 1, 0, 0, 0, 0, 1, 1]
    # Both CFG branches of step 4 recompute; static step 5 reuses the fresh buffers.
    assert step(manager, "blocks", cfg=True) == [False, False]
    assert step(manager, "blocks", cfg=True) == [True, True]


def test_each_expert_rewarms_at_its_own_next_invocation():
    manager = CachedContextManager(name="pipe")
    high = cached_transformer(
        manager, "high", cache_dit.DBCacheConfig(max_warmup_steps=2, residual_diff_threshold=0.5, num_inference_steps=8)
    )
    low = cached_transformer(
        manager, "low", cache_dit.DBCacheConfig(max_warmup_steps=1, residual_diff_threshold=0.5, num_inference_steps=8)
    )
    hook = spd_cache_transition_hook(high, None, low)
    for _ in range(4):
        step(manager, "high")
    for _ in range(2):
        step(manager, "low")

    hook(SETTLED)

    # The high-noise expert re-enters after the transition, then the low-noise expert resumes.
    assert [step(manager, "high")[0] for _ in range(3)] == [False, False, True]
    assert [step(manager, "low")[0] for _ in range(2)] == [False, True]
    assert manager.get_context("high").executed_steps == 7
    assert manager.get_context("low").executed_steps == 4


@pytest.mark.parametrize("mask", [None, [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
def test_intermediate_grids_compute_every_step(mask):
    manager = CachedContextManager(name="pipe")
    config = cache_dit.DBCacheConfig(
        max_warmup_steps=2, residual_diff_threshold=0.5, num_inference_steps=12, steps_computation_mask=mask
    )
    hook = spd_cache_transition_hook(cached_transformer(manager, "blocks", config))

    assert [step(manager, "blocks")[0] for _ in range(3)] == [False, False, True]
    for _ in range(2):
        hook(INTERMEDIATE)
        assert [step(manager, "blocks")[0] for _ in range(3)] == [False] * 3
    hook(SETTLED)
    assert [step(manager, "blocks")[0] for _ in range(3)] == [False, False, True]


def test_uncached_transformers_need_no_hook():
    assert spd_cache_transition_hook(None, SimpleNamespace()) is None


@pytest.mark.parametrize(
    "persistent,config,match",
    [
        (True, {}, "persistent"),
        (False, {"num_inference_steps": None}, "num_inference_steps"),
        (False, {"force_refresh_step_hint": 4}, "force_refresh_step_hint"),
        (False, {"enable_seacache": True}, "SeaCache"),
    ],
)
def test_unsupported_cache_setups_fail_before_sampling(persistent, config, match):
    manager = CachedContextManager(name="pipe", persistent_context=persistent)
    transformer = cached_transformer(manager, "blocks", cache_dit.DBCacheConfig(**{"num_inference_steps": 8, **config}))

    with pytest.raises(ValueError, match=match):
        spd_cache_transition_hook(transformer)


def test_pipefusion_and_incomplete_adapters_are_rejected():
    manager = CachedContextManager(name="pipe")
    transformer = cached_transformer(manager, "blocks", cache_dit.DBCacheConfig(num_inference_steps=8))
    manager._xdit_pipefusion_patch_contexts_installed = True
    with pytest.raises(ValueError, match="PipeFusion"):
        spd_cache_transition_hook(transformer)

    with pytest.raises(RuntimeError, match="missing context names"):
        spd_cache_transition_hook(SimpleNamespace(_context_manager=CachedContextManager(), _context_names=[]))
