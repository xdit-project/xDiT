from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from xfuser.config.config import FastAttnConfig
from xfuser.core.fast_attention import FastAttnMethod, initialize_fast_attn_state, xFuserFastAttention
from xfuser.core.fast_attention import fast_attn_state as fast_attn_state_mod
from xfuser.model_executor import fast_attention_calibration as calib_mod
from xfuser.model_executor.fast_attention_calibration import (
    fast_attention_compression,
    reset_attention_stepi,
    transformer_forward_pre_hook,
)
from xfuser.model_executor.layers.attention_processor import xFuserAttentionBaseWrapper
from xfuser.model_executor.layers.base_layer import xFuserLayerBaseWrapper
from xfuser.model_executor.pipelines import base_pipeline as base_pipeline_mod
from xfuser.model_executor.pipelines.base_pipeline import xFuserPipelineBaseWrapper


class _FakeAttentionModule(nn.Module):
    def __init__(self, steps_method: list[FastAttnMethod]):
        super().__init__()
        self.to_k = nn.Linear(4, 4)
        self.to_v = nn.Linear(4, 4)
        self.stepi = 0
        self.cached_residual = None
        self.cached_output = None
        self.processor = SimpleNamespace(fast_attn=xFuserFastAttention(steps_method=list(steps_method)))


class _WrappedAttention(xFuserAttentionBaseWrapper):
    def forward(self, *args, **kwargs):
        self.stepi += 1
        return args[0]


class _NonAttentionInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.stepi = 99
        self.cached_residual = "keep-residual"
        self.cached_output = "keep-output"


class _NonAttentionWrapper(xFuserLayerBaseWrapper):
    def forward(self, *args, **kwargs):
        return args[0]


class _Block(nn.Module):
    def __init__(self, steps_method: list[FastAttnMethod]):
        super().__init__()
        self.attn1 = _WrappedAttention(_FakeAttentionModule(steps_method))
        self.ff = _NonAttentionWrapper(_NonAttentionInner())


@pytest.fixture(autouse=True)
def _default_fast_attn_state(monkeypatch):
    monkeypatch.setattr(fast_attn_state_mod, "_FASTATTN", SimpleNamespace(window_size=16))


def test_reset_attention_stepi_only_updates_attention_wrappers():
    block = _Block([FastAttnMethod.FULL_ATTN, FastAttnMethod.FULL_ATTN])
    block.attn1.stepi = 5
    block.attn1.cached_residual = "res"
    block.attn1.cached_output = "out"
    assert hasattr(block.ff, "stepi")

    reset_attention_stepi([block], stepi=2, clear_cache=False)

    assert block.attn1.stepi == 2
    assert block.attn1.cached_residual == "res"
    assert block.attn1.cached_output == "out"
    assert block.ff.module.stepi == 99

    reset_attention_stepi([block], stepi=0, clear_cache=True)

    assert block.attn1.stepi == 0
    assert block.attn1.cached_residual is None
    assert block.attn1.cached_output is None
    assert block.ff.module.stepi == 99
    assert block.ff.module.cached_residual == "keep-residual"
    assert block.ff.module.cached_output == "keep-output"


def test_enable_fast_attn_resets_attention_state_around_call(monkeypatch):
    monkeypatch.setattr(base_pipeline_mod, "get_fast_attn_enable", lambda: True)
    block = _Block([FastAttnMethod.FULL_ATTN])
    block.attn1.stepi = 4
    block.attn1.cached_residual = "stale-res"
    block.attn1.cached_output = "stale-out"

    seen_inside = {}

    class _DummyPipeline:
        def __init__(self):
            self.module = SimpleNamespace(transformer=SimpleNamespace(transformer_blocks=[block]))

        @xFuserPipelineBaseWrapper.enable_fast_attn
        def run(self):
            seen_inside["stepi"] = block.attn1.stepi
            seen_inside["cached_residual"] = block.attn1.cached_residual
            seen_inside["cached_output"] = block.attn1.cached_output
            block.attn1.stepi = 3
            block.attn1.cached_residual = "mid-res"
            block.attn1.cached_output = "mid-out"
            return "done"

    assert _DummyPipeline().run() == "done"
    assert seen_inside == {"stepi": 0, "cached_residual": None, "cached_output": None}
    assert block.attn1.stepi == 0
    assert block.attn1.cached_residual is None
    assert block.attn1.cached_output is None
    assert block.ff.module.stepi == 99


def test_transformer_forward_pre_hook_selects_method_and_restores_stepi(monkeypatch):
    class _FakeDPGroup:
        def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
            return tensor

    monkeypatch.setattr(calib_mod, "get_dp_group", lambda: _FakeDPGroup())
    monkeypatch.setattr(calib_mod, "get_fast_attn_layer_name", lambda: "attn1")
    monkeypatch.setattr(fast_attn_state_mod, "_FASTATTN", SimpleNamespace(window_size=16))

    block = _Block([FastAttnMethod.FULL_ATTN, FastAttnMethod.FULL_ATTN])
    block.attn1.processor.fast_attn.set_methods(
        [FastAttnMethod.FULL_ATTN, FastAttnMethod.FULL_ATTN],
        selecting=True,
    )
    block.attn1.stepi = 1
    block.attn1.cached_residual = "saved-residual"
    block.attn1.cached_output = "saved-output"

    class _FakeTransformer:
        def __init__(self):
            self.transformer_blocks = [block]
            self.loss_thresholds = [[0.1], [0.2]]
            self.forward_stepis: list[int] = []

        def forward(self, x: torch.Tensor):
            self.forward_stepis.append(block.attn1.stepi)
            method = block.attn1.processor.fast_attn.steps_method[block.attn1.stepi]
            block.attn1.stepi += 1
            if method == FastAttnMethod.FULL_ATTN:
                return (x,)
            if method == FastAttnMethod.OUTPUT_SHARE:
                return (x + 10.0,)
            return (x + 0.01,)

    transformer = _FakeTransformer()
    transformer_forward_pre_hook(transformer, (torch.ones(2, 2),), {})

    assert transformer.forward_stepis == [1, 1, 1]
    assert block.attn1.processor.fast_attn.steps_method[1] == FastAttnMethod.RESIDUAL_WINDOW_ATTN_CFG_SHARE
    assert block.attn1.stepi == 1
    assert block.attn1.cached_residual == "saved-residual"
    assert block.attn1.cached_output == "saved-output"
    assert block.attn1.processor.fast_attn.need_compute_residual[1] is True
    assert block.attn1.processor.fast_attn.need_cache_output is True
    assert block.ff.module.stepi == 99


def test_fast_attention_compression_loads_cached_methods(tmp_path, monkeypatch):
    block = _Block([FastAttnMethod.FULL_ATTN, FastAttnMethod.FULL_ATTN])
    pipe = SimpleNamespace(
        config=SimpleNamespace(_name_or_path="org/model"),
        transformer=SimpleNamespace(transformer_blocks=[block]),
    )
    prev_state = fast_attn_state_mod._FASTATTN
    try:
        initialize_fast_attn_state(
            pipe,
            FastAttnConfig(
                use_fast_attn=True,
                n_step=2,
                n_calib=1,
                threshold=0.2,
                window_size=16,
                use_cache=True,
            ),
        )
        cache_file = tmp_path / "cached_methods.json"
        monkeypatch.setattr(fast_attn_state_mod._FASTATTN, "config_file", str(cache_file))
        expected = [[FastAttnMethod.FULL_ATTN, FastAttnMethod.RESIDUAL_WINDOW_ATTN]]
        calib_mod.save_config_file(expected, str(cache_file))

        fast_attention_compression(pipe)

        assert block.attn1.processor.fast_attn.steps_method == expected[0]
        assert block.attn1.processor.fast_attn.need_compute_residual == [True, False]
    finally:
        fast_attn_state_mod._FASTATTN = prev_state
