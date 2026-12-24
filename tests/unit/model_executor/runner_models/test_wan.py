"""Runner contract for the Wan2.1 text-to-video 1.3B checkpoint.

Everything here builds the runner model from a parsed config only; nothing loads
weights or touches the network.
"""

import pytest

# transformer/config.json of the 1.3B checkpoint.
WAN21_T2V_1_3B_HEADS = 12


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def _build(model_name="Wan2.1-T2V-1.3B", **config):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    return MODEL_REGISTRY[model_name](xFuserArgs(model=model_name, **config))


@pytest.mark.parametrize(
    "parallel",
    [
        {"ulysses_degree": 2},
        {"ulysses_degree": 3},
        {"ulysses_degree": 4},
        {"ring_degree": 2},
        {"ulysses_degree": 4, "ring_degree": 2},
    ],
)
def test_wan21_t2v_1_3b_accepts_ulysses_degrees_that_divide_its_heads(parallel):
    _build(**parallel)


def test_wan21_t2v_1_3b_rejects_ulysses_degree_that_splits_a_head():
    with pytest.raises(ValueError, match=rf"{WAN21_T2V_1_3B_HEADS} attention heads.*got 8.*--ring_degree"):
        _build(ulysses_degree=8)


def test_wan21_t2v_14b_keeps_accepting_ulysses_degree_8():
    _build("Wan2.1-T2V", ulysses_degree=8)


def test_wan22_t2v_accepts_the_temporal_hybrid_gemm_schedule():
    _build(
        "Wan2.2-T2V",
        ulysses_degree=8,
        gemm_quantization="low=fp4,high=fp8",
        use_hybrid_gemm_schedule=True,
        num_hybrid_gemm_high_precision_steps=5,
    )


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
def test_attention_a2a_output_requires_the_runner_capability(monkeypatch):
    from dataclasses import replace

    from xfuser.model_executor.models.runner_models.wan import xFuserWan22T2VModel

    config = dict(
        ulysses_degree=8,
        attention_backend="aiter_fp8",
        attention_a2a="auto",
        attention_a2a_output="mori",
        gemm_quantization="fp8",
    )
    _build("Wan2.2-T2V", **config)

    monkeypatch.setattr(
        xFuserWan22T2VModel,
        "capabilities",
        replace(xFuserWan22T2VModel.capabilities, supports_attention_a2a_output=False),
    )
    with pytest.raises(ValueError, match="does not support --attention_a2a_output"):
        _build("Wan2.2-T2V", **config)


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.parametrize("model_name", ["Wan2.2-T2V", "Wan2.1-I2V", "Wan2.2-I2V"])
def test_attention_a2a_is_enabled_for_validated_wan_runners(model_name):
    _build(
        model_name,
        ulysses_degree=8,
        attention_backend="aiter_fp8",
        attention_a2a="auto",
    )


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.parametrize("model_name", ["Wan2.2-T2V", "Wan2.1-I2V", "Wan2.2-I2V"])
def test_attention_a2a_output_is_enabled_for_validated_wan_runners(model_name):
    _build(
        model_name,
        ulysses_degree=8,
        attention_backend="aiter_fp8",
        attention_a2a="auto",
        attention_a2a_output="mori",
        gemm_quantization="fp8",
    )


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
def test_attention_a2a_is_rejected_for_unvalidated_wan_runners():
    with pytest.raises(ValueError, match="does not support --attention_a2a"):
        _build(
            "Wan2.1-T2V",
            ulysses_degree=8,
            attention_backend="aiter_fp8",
            attention_a2a="auto",
        )


def test_int8_gemms_are_enabled_for_wan22_t2v():
    _build("Wan2.2-T2V", gemm_quantization="int8")


def test_int8_gemms_are_rejected_for_unvalidated_wan_runners():
    with pytest.raises(ValueError, match="does not support use_int8_gemms"):
        _build("Wan2.1-T2V", gemm_quantization="int8")


def test_monokernel_is_enabled_for_wan22_t2v():
    _build(
        "Wan2.2-T2V",
        ulysses_degree=8,
        attention_backend="aiter_fp8",
        gemm_quantization="fp6",
        pre_attention_monokernel=True,
    )


@pytest.mark.parametrize("model_name", ["Wan2.1-I2V", "Wan2.2-I2V"])
def test_monokernel_is_rejected_for_unvalidated_wan_runners(model_name):
    with pytest.raises(ValueError, match="does not support pre_attention_monokernel"):
        _build(
            model_name,
            ulysses_degree=8,
            attention_backend="aiter_fp8",
            gemm_quantization="fp6",
            pre_attention_monokernel=True,
        )


def _wan22_pipe(boundary_ratio, flow_shift):
    from types import SimpleNamespace

    from diffusers import UniPCMultistepScheduler

    # scheduler_config.json of the A14B checkpoints; the runner then sets flow_shift as an attribute.
    scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0)
    scheduler.config.flow_shift = flow_shift
    return SimpleNamespace(
        config=SimpleNamespace(boundary_ratio=boundary_ratio), transformer_2=object(), scheduler=scheduler
    )


@pytest.mark.parametrize(
    ("model_name", "boundary_ratio", "flow_shift"),
    [("Wan2.2-I2V", 0.9, 5.0), ("Wan2.2-T2V", 0.875, 12.0), ("Wan2.2-I2V", 0.9, 1.0)],
)
def test_wan22_compile_warmup_reaches_the_low_noise_expert(model_name, boundary_ratio, flow_shift):
    """Each expert is its own compiled graph; a warmup that never switches experts
    leaves the second graph to compile inside the first timed run."""
    import copy

    model = _build(model_name)
    model.pipe = _wan22_pipe(boundary_ratio, flow_shift)

    steps = model._get_compile_warmup_steps({"num_inference_steps": 40})

    assert steps < 40
    scheduler = copy.deepcopy(model.pipe.scheduler)
    scheduler.set_timesteps(steps)
    assert (scheduler.timesteps < boundary_ratio * 1000).any()
    scheduler.set_timesteps(steps - 1)
    assert steps == 2 or not (scheduler.timesteps < boundary_ratio * 1000).any()


def test_wan22_compile_warmup_runs_the_full_schedule_without_a_second_expert():
    model = _build("Wan2.2-I2V")
    model.pipe = _wan22_pipe(None, 5.0)

    assert model._get_compile_warmup_steps({"num_inference_steps": 40}) is None


@pytest.mark.parametrize("model_name", ["Wan2.2-I2V", "Wan2.2-T2V"])
@pytest.mark.parametrize(
    ("backends", "full_cycle"),
    [({"attention_backend": "aiter_vsa", "cross_attention_backend": "aiter"}, True), ({}, False)],
)
def test_wan22_compile_warmup_runs_the_full_schedule_under_vsa(model_name, backends, full_cycle):
    """Jenga's drop-rate schedule stays dense through a short warmup; only the full
    cycle reaches AITER VSA's sparse path before the timed calls."""
    model = _build(model_name, **backends)
    model.pipe = _wan22_pipe(0.9, 5.0)

    assert (model._compile_warmup_steps({"num_inference_steps": 40}) is None) == full_cycle


@pytest.mark.parametrize("text_kv_cache", [False, True])
def test_post_attention_monokernel_is_enabled_for_wan22_t2v(text_kv_cache):
    runner = _build(
        "Wan2.2-T2V",
        ulysses_degree=8,
        attention_backend="aiter_fp8",
        gemm_quantization="fp6",
        pre_attention_monokernel=True,
        post_attention_monokernel=True,
        text_kv_cache=text_kv_cache,
    )

    assert runner._prefer_blockwise_compile()


@pytest.mark.parametrize(
    ("gemm_quantization", "hosts"),
    [("fp6", ("a6w6",)), ("fp4", ("a4w4",)), ("low=fp4,high=fp6", ("a4w4", "a6w6"))],
)
def test_wan22_t2v_checks_aiters_post_attention_stack_on_its_gemms_hosts(monkeypatch, gemm_quantization, hosts):
    """With low=fp4,high=fp6 the high-noise expert's blocks run on the A4W4 host, the low-noise expert's on the
    A6W6 host."""
    from types import SimpleNamespace

    from xfuser.model_executor.layers import monokernel
    from xfuser.model_executor.models.runner_models import wan
    from xfuser.model_executor.models.transformers import transformer_wan

    runner = _build(
        "Wan2.2-T2V",
        ulysses_degree=8,
        attention_backend="aiter_fp8",
        gemm_quantization=gemm_quantization,
        pre_attention_monokernel=True,
        post_attention_monokernel=True,
    )
    checked = []
    monkeypatch.setattr(wan.xFuserWan21T2VModel, "_post_load_and_state_initialization", lambda self, input_args: None)
    monkeypatch.setattr(transformer_wan, "require_monokernel_qkv", lambda transformer, name: None)
    monkeypatch.setattr(monokernel, "require_post_attention_monokernel", checked.append)
    runner.pipe = SimpleNamespace(transformer=None, transformer_2=None)

    runner._post_load_and_state_initialization({})

    assert checked == [hosts]


def test_wan22_t2v_compiles_whole_transformers_without_the_post_attention_monokernel(monkeypatch):
    monkeypatch.delenv("XDIT_BLOCKWISE_COMPILE", raising=False)
    runner = _build(
        "Wan2.2-T2V",
        ulysses_degree=8,
        attention_backend="aiter_fp8",
        gemm_quantization="fp6",
        pre_attention_monokernel=True,
    )

    assert not runner._prefer_blockwise_compile()
