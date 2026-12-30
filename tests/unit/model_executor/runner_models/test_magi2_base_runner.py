"""MAGI-2's runner refuses flags and inputs it cannot honour before any weights are downloaded or loaded."""

import pytest

from xfuser import xFuserArgs
from xfuser.model_executor.models.runner_models.magi2_base import SIZES, xFuserMagi2BaseModel


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _build(**kwargs):
    return xFuserMagi2BaseModel(xFuserArgs(model="MAGI-2", **kwargs))


def _inputs(**overrides):
    args = {"prompt": ["a fox in the snow"], "dataset_path": None, "height": 720, "width": 1280, "num_frames": 250}
    args["num_inference_steps"] = 16
    return {**args, **overrides}


@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_accepts_degrees_that_divide_the_kv_heads(degree):
    assert _build(ulysses_degree=degree).pipe is None


@pytest.mark.parametrize("degree", [3, 6, 16])
def test_refuses_degrees_that_do_not_divide_the_kv_heads(degree):
    with pytest.raises(ValueError, match="heads"):
        _build(ulysses_degree=degree)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"attention_backend": "SDPA"}, "does not support attention backend"),
        ({"ring_degree": 2}, "ring_degree"),
        ({"gemm_quantization": "fp8"}, "does not support use_fp8_gemms"),
        ({"ulysses_a2a": "flydsl", "ulysses_degree": 2}, "does not support --ulysses_a2a flydsl"),
        ({"ulysses_a2a": "sdma", "ulysses_sdma_overlap_qkv": True}, "--ulysses_sdma_overlap_qkv"),
        ({"ulysses_a2a": "sdma", "ulysses_sdma_head_groups": 2}, "--ulysses_sdma_head_groups"),
        ({"use_parallel_vae": True, "parallel_vae_impl": "sharded"}, "--parallel_vae_impl"),
        ({"attention_backend": "aiter_mxfp6_sol", "solattn_tilt_rank": 2}, "--solattn_tilt_rank"),
        (
            {"attention_backend": "aiter_mxfp6_sol", "use_sparseattn_head_balance": True},
            "--use_sparseattn_head_balance",
        ),
        ({"enable_sequential_cpu_offload": True}, "--enable_sequential_cpu_offload"),
    ],
)
def test_refuses_unsupported_flags_at_construction(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _build(**kwargs)


@pytest.mark.parametrize("size", SIZES)
def test_accepts_every_generated_size(size):
    _build()._validate_args(_inputs(width=size[0], height=size[1]))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"height": 1088, "width": 1920}, "does not generate 1920x1088"),
        ({"input_images": ["a.png", "b.png"]}, "at most one input image"),
        ({"negative_prompt": "blurry"}, "--negative_prompt"),
        ({"guidance_scale": 5.0}, "--guidance_scale"),
        ({"flow_shift": 5.0}, "--flow_shift"),
        ({"audio_prompt": "birdsong"}, "--audio_prompt"),
        ({"prompt": []}, "needs a prompt"),
        ({"num_frames": 0}, "--num_frames must be at least 1"),
        ({"num_inference_steps": 0}, "--num_inference_steps must be at least 1"),
    ],
)
def test_refuses_inputs_it_would_ignore(overrides, message):
    with pytest.raises(ValueError, match=message):
        _build()._validate_args(_inputs(**overrides))


def test_refuses_other_frame_rates():
    with pytest.raises(ValueError, match="--frame_rate 30; it generates at 25 or 12.5 fps"):
        _build().preprocess_args(_inputs(frame_rate=30.0))


@pytest.mark.parametrize(
    ("chosen", "default", "message"),
    [
        (None, "SDPA", "default here is SDPA.*log-sum-exp"),
        ("AITER_BF16", "SDPA", "AITER_BF16 cannot run here: no kernel"),
    ],
)
def test_attention_backend_is_checked_before_any_download(monkeypatch, chosen, default, message):
    """A host without AITER and FlashAttention falls back to SDPA, which cannot run the sinks."""
    import torch
    import torch.distributed as dist

    from xfuser.core.attention.spec import AttentionBackendType, Spec
    from xfuser.core.distributed import parallel_state
    from xfuser.model_executor.models.runner_models import magi2_base

    def download(*args, **kwargs):
        raise AssertionError("downloaded")

    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(magi2_base, "get_world_group", lambda: type("Group", (), {"local_rank": 0}))
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.setattr(magi2_base, "select_default_attention_backend", lambda: AttentionBackendType[default])
    monkeypatch.setattr(Spec, "unavailable", lambda self: "no kernel")
    model = _build(attention_backend=chosen)
    model.config.attention_backend = chosen  # the model's own default depends on the platform
    with pytest.raises(ValueError, match=message):
        model._load_model()


def test_accepts_the_low_frame_rate():
    _build()._validate_frame_rate(_inputs(frame_rate=12.5))


def test_cuda_defaults_to_a_supported_backend(monkeypatch):
    from xfuser.model_executor.models.runner_models import magi2_base

    monkeypatch.setattr(magi2_base, "prefer_mha_v4", lambda settings, splits: None)
    monkeypatch.setattr(magi2_base, "_is_cuda", lambda: True)
    model = _build()
    assert model.config.attention_backend == "FLASH"


@pytest.mark.parametrize("decodes", [True, False])
def test_batched_prompts_on_ranks_with_and_without_output(monkeypatch, decodes):
    """Only the last rank decodes; the others return no video for any batch."""
    model = _build(batch_size=1)
    model.pipe = lambda prompt, **kwargs: (prompt, "audio") if decodes else None
    monkeypatch.setattr(model, "_run_timed_pipe", lambda args: (model._run_pipe(args), 0.0))
    output, timings = model._run_pipe_batched(_inputs(prompt=["a", "b"], seed=0))
    assert [video[0] for video, _ in output.get_outputs()] == (["a", "b"] if decodes else [])
    assert len(timings) == 2


def _hybrid(**kwargs):
    return _build(use_hybrid_attn_schedule=True, **kwargs)


def test_hybrid_schedule_starts_over_with_every_run(monkeypatch):
    """BF16 attention for the first steps only, and again at the start of the next run."""
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed.attention_schedule import AttentionSchedule
    from xfuser.core.distributed.runtime_state import DiTRuntimeState
    from xfuser.model_executor.models.runner_models import magi2_base

    state = DiTRuntimeState.__new__(DiTRuntimeState)
    state.attention_schedule = state.gemm_schedule = state.gemm_schedule_total_steps = None
    state.runtime_config = type("Config", (), {"attention_a2a": type("A2A", (), {"enabled": False})})
    monkeypatch.setattr(state, "_check_if_backend_compatible_with_current_configuration", lambda backend: None)
    monkeypatch.setattr(magi2_base, "get_runtime_state", lambda: state)
    monkeypatch.setattr("xfuser.model_executor.models.runner_models.base_model.get_runtime_state", lambda: state)

    model = _hybrid(hybrid_attn_schedule="aiter_bf16,aiter_bf16,aiter_mxfp8,aiter_mxfp8")
    model._post_load_and_state_initialization({"num_inference_steps": 4, "num_hybrid_attn_high_precision_steps": None})
    assert isinstance(state.attention_schedule, AttentionSchedule)

    def run(steps):
        model.prepare_run({})
        used = []
        for _ in range(steps):
            state.increment_step_counter()
            used.append(state.attention_backend)
        return used

    bf16, mxfp8 = AttentionBackendType.AITER_BF16, AttentionBackendType.AITER_MXFP8
    assert run(1) == [bf16]  # a one-step compile warmup
    assert run(4) == [bf16, bf16, mxfp8, mxfp8]
    assert run(4) == [bf16, bf16, mxfp8, mxfp8]


@pytest.mark.parametrize("use_parallel_vae", [False, True])
def test_parallel_vae_gives_every_rank_a_video_decoder(monkeypatch, use_parallel_vae):
    """A rank other than the last; also the VAE group, which the base runner reads with --use_parallel_vae, and no
    generic decoder wrapping of ``pipe.vae``, which is the encoder here."""
    import torch
    import torch.distributed as dist

    from xfuser.core.distributed import parallel_state
    from xfuser.model_executor.models.customized.magi2_base import loading, parallel
    from xfuser.model_executor.models.runner_models import magi2_base

    groups = {}
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(magi2_base, "get_world_group", lambda: type("Group", (), {"local_rank": 0}))
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: False)
    monkeypatch.setattr(parallel_state, "initialize_model_parallel", lambda **kwargs: groups.update(kwargs))
    monkeypatch.setattr(parallel, "is_main", lambda: False)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda repo: repo)
    monkeypatch.setattr(loading, "load_model", lambda *args: "transformer")
    monkeypatch.setattr(loading, "load_video_decoder", lambda *args: "decoder")
    model = _build(ulysses_degree=8, use_parallel_vae=use_parallel_vae)
    monkeypatch.setattr(model, "_check_attention_backends", lambda: None)
    pipe = model._load_model()
    assert groups["use_parallel_vae"] is use_parallel_vae
    assert (pipe.video_decoder, pipe.parallel_decode) == (("decoder", True) if use_parallel_vae else (None, False))
    model.pipe = type("Pipe", (), {"vae": object()})()
    assert model._decoding_vaes() == []


def test_sdma_is_refused_on_cuda(monkeypatch):
    from xfuser.model_executor.models.runner_models import magi2_base

    monkeypatch.setattr(magi2_base, "_is_cuda", lambda: True)
    with pytest.raises(ValueError, match="AMD"):
        _build(ulysses_a2a="sdma")


@pytest.mark.parametrize(
    "backend", ["aiter_bf16_sol", "aiter_mxfp8_sol", "aiter_mxfp6_sol", "aiter_f6f6_sol", "aiter_mxfp4_sol"]
)
def test_accepts_sol_attention_after_dense_steps(backend):
    model = _hybrid(hybrid_attn_schedule=",".join(["aiter_bf16"] * 4 + [backend] * 12))
    model._validate_args(_inputs())
    _build(attention_backend=backend)


def test_backends_with_per_step_state_get_the_step_plan(monkeypatch):
    """--solattn_beta_schedule is installed there; without it every step would silently take --solattn_beta."""
    from xfuser.model_executor.models.runner_models import magi2_base

    plans = []
    state = type("State", (), {"configure_attention_backends": lambda self, *plan: plans.append(plan)})()
    monkeypatch.setattr(magi2_base, "get_runtime_state", lambda: state)
    model = _build(attention_backend="aiter_mxfp6_sol", solattn_beta_schedule="0.0:0.5")
    model._post_load_and_state_initialization({"num_inference_steps": 16})
    assert plans == [(16, 1)]


def test_compile_warmup_runs_every_scheduled_backend_once_on_one_prompt(monkeypatch):
    """A one-step run would leave the later backends' kernels to the first timed run."""
    import torch

    from xfuser.core.attention.spec import AttentionBackendType as Backend
    from xfuser.core.distributed.attention_schedule import AttentionSchedule
    from xfuser.model_executor.models.runner_models import magi2_base

    names = ["aiter_bf16"] * 2 + ["aiter_mxfp8"] + ["aiter_mxfp4"]
    schedule = AttentionSchedule.from_comma_delimited_string(",".join(names))
    counter = torch.zeros((), dtype=torch.int64)
    state = type("State", (), {"attention_schedule": schedule, "step_counter": counter})()
    state.reset_step_counter = lambda: counter.zero_()
    monkeypatch.setattr(magi2_base, "get_runtime_state", lambda: state)
    calls = []

    class Pipe:
        def warm_up(self, prompt, image, *, before, **request):
            for prepare in before:
                prepare()
                calls.append((prompt, schedule.backends[int(counter)]))

    model = _hybrid(hybrid_attn_schedule=",".join(names))
    model.pipe = Pipe()
    model._compile_model(_inputs(prompt=["first", "second"], seed=0))
    assert calls == [("first", b) for b in (Backend.AITER_BF16, Backend.AITER_MXFP8, Backend.AITER_MXFP4)]


def test_a_schedule_that_is_not_in_use_is_not_checked():
    _build(hybrid_attn_schedule="aiter_bf16")._validate_args(_inputs())


def test_schedule_must_cover_the_steps():
    model = _hybrid(hybrid_attn_schedule=",".join(["aiter_bf16"] * 4))
    model._validate_args(_inputs(num_inference_steps=4))
    with pytest.raises(ValueError, match="4 backends for 16 steps"):
        model._validate_args(_inputs())


def test_hybrid_schedule_refuses_a_backend_without_a_log_sum_exp():
    with pytest.raises(ValueError, match="does not support attention backend"):
        _hybrid(hybrid_attn_schedule="aiter_bf16,sdpa")
