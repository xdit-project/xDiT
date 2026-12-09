"""MAGI-2's runner refuses unsupported flags and inputs before any weights are downloaded or loaded."""

import pytest

from xfuser import xFuserArgs
from xfuser.model_executor.models.runner_models.magi2 import xFuserMagi2PreviewModel


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _build(**kwargs):
    return xFuserMagi2PreviewModel(xFuserArgs(model="MAGI-2-preview", **kwargs))


def _inputs(**overrides):
    args = {"prompt": ["a fox in the snow"], "height": 512, "width": 896, "num_inference_steps": 4}
    args.update(overrides)
    return args


def test_accepts_the_reference_configuration():
    assert _build(attention_backend="AITER_BF16").pipe is None
    assert _build(attention_backend="AITER").pipe is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"attention_backend": "SDPA"}, "does not support attention backend"),
        ({"gemm_quantization": "fp6"}, "does not support use_fp6_gemms"),
        ({"ulysses_a2a": "sdma"}, "--ulysses_a2a sdma is not supported"),
        ({"use_torch_compile": True}, "--use_torch_compile"),
        ({"enable_model_cpu_offload": True}, "--enable_model_cpu_offload"),
        ({"enable_sequential_cpu_offload": True}, "--enable_sequential_cpu_offload"),
    ],
)
def test_refuses_unsupported_flags_at_construction(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _build(**kwargs)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"prompt": ["a", "b"]}, "one prompt"),
        ({"input_images": ["a.png", "b.png"]}, "at most one input image"),
        ({"negative_prompt": "blurry"}, "--negative_prompt"),
        ({"guidance_scale": 5.0}, "--guidance_scale"),
        ({"num_frames": 49}, "--num_frames"),
    ],
)
def test_refuses_inputs_it_would_ignore_before_loading(overrides, message):
    model = _build()
    with pytest.raises(ValueError, match=message):
        model.initialize(_inputs(**overrides))
    assert model.pipe is None


@pytest.mark.parametrize("degree", [3, 6])
def test_refiner_needs_a_degree_dividing_its_kv_heads(degree):
    model = _build(ulysses_degree=degree)
    with pytest.raises(ValueError, match="must divide 8"):
        model.initialize(_inputs(height=1088, width=1920))
    assert model.pipe is None
