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


@pytest.mark.parametrize(
    "kwargs",
    [
        {"attention_backend": "AITER_BF16"},
        {"attention_backend": "AITER"},
        {"attention_backend": "AITER_MXFP8"},
        {"ulysses_a2a": "sdma"},
        {"ulysses_a2a": "sdma", "ulysses_sdma_overlap_qkv": True, "use_fp8_comms": True},
    ],
)
def test_accepts_supported_configurations(kwargs):
    assert _build(**kwargs).pipe is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"attention_backend": "SDPA"}, "does not support attention backend"),
        ({"gemm_quantization": "fp8"}, "does not support use_fp8_gemms"),
        # the FP8 attention-output return rides on the K/V-first SDMA exchange
        ({"use_fp8_comms": True}, "needs --ulysses_a2a sdma --ulysses_sdma_overlap_qkv"),
        ({"ulysses_a2a": "sdma", "use_fp8_comms": True}, "needs --ulysses_a2a sdma --ulysses_sdma_overlap_qkv"),
        ({"ulysses_a2a": "sdma", "ulysses_sdma_kernel_issue": True}, "--ulysses_sdma_kernel_issue"),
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


@pytest.mark.parametrize("hip", [True, False])
def test_names_select_the_runner_of_the_platform(monkeypatch, hip):
    from xfuser.model_executor.models.runner_models import base_model, magi2, magi2_usp

    monkeypatch.setattr(base_model, "_is_hip", lambda: hip)
    preview = magi2.xFuserMagi2PreviewModel if hip else magi2_usp.xFuserMagi2PreviewUSPModel
    refined = magi2.xFuserMagi2Preview1080pModel if hip else magi2_usp.xFuserMagi2RefinedModel
    registry = base_model.platform_model_registry()
    assert registry["MAGI-2-preview"] is preview
    assert registry["sand-ai/MAGI-2-preview"] is preview
    assert registry["MAGI-2-preview-1080p"] is refined


def test_registry_is_the_same_on_every_platform():
    """The ROCm runner is a platform override: the registry (docs, registry tests) lists the CUDA runner everywhere."""
    from xfuser.model_executor.models.runner_models import magi2_usp
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    assert MODEL_REGISTRY["MAGI-2-preview"] is magi2_usp.xFuserMagi2PreviewUSPModel
    assert MODEL_REGISTRY["MAGI-2-preview-1080p"] is magi2_usp.xFuserMagi2RefinedModel


def test_1080p_preset_defaults_to_the_refiner_size():
    from xfuser.model_executor.models.runner_models.magi2 import xFuserMagi2Preview1080pModel

    defaults = xFuserMagi2Preview1080pModel.default_input_values
    assert (defaults.width, defaults.height) == (1920, 1088)


@pytest.mark.parametrize("hip", [True, False])
def test_runner_engine_and_cli_select_through_the_platform_registry(monkeypatch, hip):
    """All three lookups see the platform overrides: none reads MODEL_REGISTRY directly."""
    from xfuser import runner
    from xfuser.engine import cli, engine
    from xfuser.model_executor.models.runner_models import base_model, magi2

    monkeypatch.setattr(base_model, "_is_hip", lambda: hip)
    expected = base_model.platform_model_registry()
    for lookup in (runner._model_registry, engine._model_registry, cli._registry):
        registry = lookup()
        assert registry == expected, lookup.__module__
        assert (registry["MAGI-2-preview"] is magi2.xFuserMagi2PreviewModel) is hip


def test_missing_extra_is_named_before_loading(monkeypatch):
    """Through the load entry point: the check runs before any vendored import, whatever the host has installed."""
    import importlib.util
    import sys

    from xfuser.model_executor.models.runner_models import magi2

    real_find_spec = importlib.util.find_spec

    def find_spec(name, *args):
        if name == "unfoldNd":
            return None
        if name in magi2._EXTRA_MODULES:
            return object()  # present, so only unfoldNd is reported
        return real_find_spec(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    # unfoldNd cannot be imported, and the vendored modules are not cached: a vendored import before the check
    # fails this test even on a host that has the extra
    monkeypatch.setitem(sys.modules, "unfoldNd", None)
    for name in [m for m in sys.modules if m.startswith("xfuser.model_executor.models.magi2.")]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(ValueError, match=r"^MAGI-2 needs unfoldNd: pip install 'xfuser\[magi2\]'$"):
        _build()._load_model()
