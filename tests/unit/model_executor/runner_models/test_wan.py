"""Runner contract for the Wan2.1 text-to-video 1.3B checkpoint.

Everything here builds the runner model from a parsed config only; nothing loads
weights or touches the network.
"""

import pytest
import torch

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


@pytest.fixture
def cpu_gemm_probes(monkeypatch):
    """The runner's GEMM checks as on a CPU host, whatever GPU this host has: the MXFP6 runners
    below are refused on CUDA and on ROCm without AITER."""
    from xfuser.model_executor.models.runner_models import base_model

    monkeypatch.setattr(base_model, "_is_cuda", lambda: False)
    monkeypatch.setattr(base_model, "_is_hip", lambda: False)


_POST_ATTENTION = dict(
    ulysses_degree=8,
    attention_backend="aiter_fp8",
    gemm_quantization="fp6",
    pre_attention_monokernel=True,
    post_attention_monokernel=True,
)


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


@pytest.mark.parametrize("model_name", ["Wan2.1-T2V", "Wan2.1-I2V", "Wan2.2-I2V"])
def test_int8_gemms_are_rejected_for_unvalidated_wan_runners(model_name):
    with pytest.raises(ValueError, match="does not support use_int8_gemms"):
        _build(model_name, gemm_quantization="int8")


_MONOKERNEL_RUNNERS = ["Wan2.2-T2V", "Wan2.1-I2V", "Wan2.2-I2V"]


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.usefixtures("cpu_gemm_probes")
@pytest.mark.parametrize("model_name", _MONOKERNEL_RUNNERS)
def test_monokernel_is_enabled_for_validated_wan_runners(model_name):
    _build(
        model_name,
        ulysses_degree=8,
        attention_backend="aiter_fp8",
        gemm_quantization="fp6",
        pre_attention_monokernel=True,
    )


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.usefixtures("cpu_gemm_probes")
@pytest.mark.parametrize("model_name", ["Wan2.1-T2V", "Wan2.2-Distilled-I2V"])
def test_monokernel_is_rejected_for_unvalidated_wan_runners(model_name):
    # The flag implies Attention A2A, which these runners do not take either and which is checked first.
    with pytest.raises(ValueError, match="does not support --attention_a2a"):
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


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.usefixtures("cpu_gemm_probes")
@pytest.mark.parametrize("text_kv_cache", [False, True])
def test_post_attention_monokernel_is_enabled_for_wan22_t2v(text_kv_cache):
    runner = _build("Wan2.2-T2V", **_POST_ATTENTION, text_kv_cache=text_kv_cache)

    assert runner._prefer_blockwise_compile()


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.usefixtures("cpu_gemm_probes")
@pytest.mark.parametrize("model_name", ["Wan2.1-I2V", "Wan2.2-I2V"])
def test_post_attention_monokernel_is_enabled_for_wan_i2v_without_the_text_kv_cache(model_name):
    assert _build(model_name, **_POST_ATTENTION)._prefer_blockwise_compile()

    with pytest.raises(ValueError, match="does not support text_kv_cache"):
        _build(model_name, **_POST_ATTENTION, text_kv_cache=True)


class _HostProjection(torch.nn.Module):
    """A fused Q/K/V projection packed for the monokernel's A6W6 host."""

    weight_packed_host = None


def _load_tiny(monkeypatch, model_name, post_attention=True, unfused=None):
    """``model_name``'s runner after its own load and post-load steps, with tiny transformers, and those transformers
    by subfolder. The pipeline holds what ``from_pretrained`` receives. As the FP6 loader does, the placement gives
    each self-attention a fused Q/K/V projection for the A6W6 host, except in the ``unfused`` transformer."""
    from types import SimpleNamespace

    from xfuser.model_executor.models.runner_models import wan
    from xfuser.model_executor.models.transformers import transformer_wan

    config = dict(
        num_attention_heads=2,
        attention_head_dim=12,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=8,
        ffn_dim=32,
        num_layers=2,
        rope_max_seq_len=32,
    )
    if model_name == "Wan2.1-I2V":
        config.update(image_dim=24, added_kv_proj_dim=24)
    loaded = {}

    def load_transformer(cls, subfolder="transformer", init_kwargs=None):
        loaded[subfolder] = cls(**config, **init_kwargs).to(torch.bfloat16)
        return loaded[subfolder]

    def materialize_pipeline():
        for name, transformer in loaded.items():
            for block in transformer.blocks if name != unfused else ():
                block.attn1.fuse_projections()
                block.attn1.to_qkv = _HostProjection()

    def from_pretrained(**components):
        return SimpleNamespace(scheduler=SimpleNamespace(config=SimpleNamespace(flow_shift=None)), **components)

    monkeypatch.setattr(transformer_wan, "xFuserMXFP6Linear", _HostProjection)
    monkeypatch.setattr(wan, "xFuserWanImageToVideoPipeline", SimpleNamespace(from_pretrained=from_pretrained))
    monkeypatch.setattr("diffusers.WanPipeline", SimpleNamespace(from_pretrained=from_pretrained))
    runner = _build(model_name, **{**_POST_ATTENTION, "post_attention_monokernel": post_attention})
    runner.loader = SimpleNamespace(
        load_transformer=load_transformer,
        plan_text_encoders=lambda: ({}, None),
        materialize_pipeline=materialize_pipeline,
    )
    runner.pipe = runner._load_model()
    runner._post_load_and_state_initialization({"flow_shift": 5})
    return runner, loaded


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.usefixtures("cpu_gemm_probes")
@pytest.mark.parametrize("model_name", _MONOKERNEL_RUNNERS)
@pytest.mark.parametrize("post_attention", [False, True])
def test_monokernel_runners_set_up_every_transformer(monkeypatch, model_name, post_attention):
    """The pipeline gets each loaded transformer in its own place. With the post-attention monokernel, every block of
    each runs fused and has its cross-attention norm in FP32 too."""
    from xfuser.model_executor.models.transformers.transformer_wan import fused_block_forward

    runner, loaded = _load_tiny(monkeypatch, model_name, post_attention)

    assert set(loaded) == ({"transformer"} if model_name == "Wan2.1-I2V" else {"transformer", "transformer_2"})
    for name, transformer in loaded.items():
        assert getattr(runner.pipe, name) is transformer
        for block in transformer.blocks:
            assert (block.forward.__func__ is fused_block_forward) == post_attention
            for kind in ("weight", "bias"):
                kept = getattr(block.norm2, f"{kind}_fp32", None)
                if post_attention:
                    assert kept.dtype == torch.float32 and torch.equal(kept, getattr(block.norm2, kind).float())
                else:
                    assert kept is None


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.usefixtures("cpu_gemm_probes")
@pytest.mark.parametrize(
    ("model_name", "unfused"),
    [
        ("Wan2.1-I2V", "transformer"),
        ("Wan2.2-I2V", "transformer"),
        ("Wan2.2-I2V", "transformer_2"),
        ("Wan2.2-T2V", "transformer_2"),
    ],
)
def test_monokernel_runners_check_the_qkv_of_every_transformer(monkeypatch, model_name, unfused):
    with pytest.raises(ValueError, match=f"and {unfused}.blocks.0.attn1 has Linear Q/K/V"):
        _load_tiny(monkeypatch, model_name, unfused=unfused)


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.usefixtures("cpu_gemm_probes")
def test_the_text_kv_cache_is_cleared_after_a_generation_even_when_it_raises(monkeypatch):
    from xfuser.model_executor.layers import cross_kv_cache
    from xfuser.model_executor.models.runner_models.wan import xFuserWan21T2VModel

    runner = _build("Wan2.2-T2V", **_POST_ATTENTION, text_kv_cache=True)
    monkeypatch.setattr(cross_kv_cache, "_TEXT", {"prompt": "text states"})
    monkeypatch.setattr(cross_kv_cache, "_KV", {"block": "K and V"})

    def generation(self, input_args):
        raise RuntimeError("the generation failed")

    monkeypatch.setattr(xFuserWan21T2VModel, "_run_pipe", generation)

    with pytest.raises(RuntimeError, match="the generation failed"):
        runner._run_pipe({})

    assert cross_kv_cache._TEXT == {} and cross_kv_cache._KV == {}


@pytest.mark.not_npu(reason="--attention_a2a is rejected on an effective NPU")
@pytest.mark.usefixtures("cpu_gemm_probes")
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
