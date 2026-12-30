"""Compiled runs take one heuristic config per reduction, so repeated runs give identical outputs."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.models.runner_models import ltx
from xfuser.model_executor.models.runner_models.base_model import xFuserModel


class _Runner(xFuserModel):
    def _load_model(self):
        raise NotImplementedError

    def _run_pipe(self, input_args):
        raise NotImplementedError


def _model(**config):
    model = object.__new__(_Runner)
    model.config = SimpleNamespace(fully_shard_degree=1, profile_capture_phase=False, cache_method=None, **config)
    model.pipe = SimpleNamespace(transformer=torch.nn.Linear(4, 4))
    model.settings = SimpleNamespace(fsdp_strategy={})
    model._enable_compute_comm_overlap = lambda: None
    model._get_compile_mode = lambda: "default"
    model._get_compile_dynamic = lambda: False
    model._get_compiled_pipe_components = lambda: ["transformer"]
    model._get_compile_warmup_steps = lambda input_args: None
    model._run_timed_pipe = lambda input_args: None
    return model


@pytest.mark.parametrize("autotune", [False, True])
def test_reductions_take_one_heuristic_config_unless_autotuning_is_asked_for(monkeypatch, autotune):
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)

    # Inductor's own patch, not monkeypatch: on PyTorch 2.15, monkeypatch's undo drops the
    # test_configs key, so the next case cannot set it.
    with torch._inductor.config.patch(
        {"test_configs.force_filter_reduction_configs": False, "dynamic_scale_rblock": True}
    ):
        _model(inductor_autotune_reductions=autotune)._compile_model({"num_inference_steps": 4})

        assert torch._inductor.config.test_configs.force_filter_reduction_configs is not autotune
        assert torch._inductor.config.dynamic_scale_rblock is autotune


@pytest.mark.parametrize(
    "runner", [ltx.xFuserLTX2VideoModel, ltx.xFuserLTX23VideoModel, ltx.xFuserLTX25DistilledVideoModel]
)
def test_ltx_compiles_its_blocks_with_one_heuristic_config_per_reduction(runner):
    model = object.__new__(runner)
    model.config = SimpleNamespace(inductor_autotune_reductions=False)
    seen = []
    transformer = SimpleNamespace(
        compile_repeated_blocks=lambda **kwargs: seen.append(torch._inductor.config.dynamic_scale_rblock),
        register_forward_pre_hook=lambda *args, **kwargs: None,
    )
    model.pipe = SimpleNamespace(transformer=transformer)
    model._get_compile_mode = lambda: "default"
    model._run_compile_warmup = model._run_timed_pipe = lambda input_args: None
    with (
        torch._inductor.config.patch(
            {"test_configs.force_filter_reduction_configs": False, "dynamic_scale_rblock": True}
        ),
        pytest.MonkeyPatch.context() as patch,
    ):
        patch.setattr(xFuserModel, "_enable_compute_comm_overlap", lambda self: None)
        model._compile_model({})
        assert torch._inductor.config.test_configs.force_filter_reduction_configs
    assert seen == [False]
