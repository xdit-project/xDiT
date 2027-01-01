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
        ({"ulysses_a2a": "sdma"}, "--ulysses_a2a sdma"),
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
