"""Which device each offload mode onloads to.

Diffusers defaults its offload hooks to cuda:0. A multi-rank run that accepts that
default puts every rank on one device, and nothing notices until the first
collective fails with a duplicate GPU, so the device each rank names is worth
pinning rather than leaving to a library default.
"""

from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.models.runner_models import base_model
from xfuser.model_executor.models.runner_models.base_model import xFuserModel
from xfuser.model_executor.models.runner_models.loading import placement, transformer_load


@pytest.fixture(autouse=True)
def _cuda_device(monkeypatch):
    """Pin the effective device to CUDA for tests that assert literal device
    strings: on a CPU-only CI host get_device() would otherwise resolve every
    rank to "cpu", and the rank-local placement assertion would reduce to
    "cpu" == "cpu" (R2: the regression the test exists for would go silent)."""
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_cuda", lambda: True)


@pytest.fixture(autouse=True)
def _quiet_logging(monkeypatch):
    monkeypatch.setattr(base_model, "log", lambda *args, **kwargs: None)


def _model(*, local_rank, monkeypatch, **offload_flags):
    monkeypatch.setattr(
        base_model,
        "get_world_group",
        lambda: SimpleNamespace(local_rank=local_rank),
    )
    calls = {}
    pipe = SimpleNamespace(
        enable_sequential_cpu_offload=lambda **kwargs: calls.update(sequential=kwargs),
        enable_model_cpu_offload=lambda **kwargs: calls.update(model=kwargs),
        components={},
    )
    flags = {
        "use_sparseattn_head_balance": False,
        "enable_slicing": False,
        "enable_tiling": False,
        "enable_group_cpu_offload": False,
        "enable_sequential_cpu_offload": False,
        "enable_model_cpu_offload": False,
        "group_offload_low_cpu_mem": False,
        **offload_flags,
    }
    model = SimpleNamespace(
        config=SimpleNamespace(**flags),
        pipe=pipe,
        _vae_manager=SimpleNamespace(enable_options=lambda vaes: None),
        _decoding_vaes=lambda: [],
        _get_compiled_pipe_components=lambda: [],
    )
    model._block_level_offload_components = lambda: xFuserModel._block_level_offload_components(model)
    model._local_onload_device = lambda: xFuserModel._local_onload_device(model)
    model._group_offload_kwargs = lambda offload_type: xFuserModel._group_offload_kwargs(model, offload_type)
    model._enable_cpu_offload = lambda: xFuserModel._enable_cpu_offload(model)
    return model, calls


@pytest.mark.parametrize("local_rank", [0, 3])
@pytest.mark.parametrize(
    ("flag", "recorded"),
    [
        ("enable_sequential_cpu_offload", "sequential"),
        ("enable_model_cpu_offload", "model"),
    ],
)
def test_whole_pipeline_offload_onloads_to_this_ranks_device(monkeypatch, local_rank, flag, recorded):
    """Every rank taking cuda:0 collides at the first all-to-all rather than at startup."""
    model, calls = _model(local_rank=local_rank, monkeypatch=monkeypatch, **{flag: True})

    xFuserModel._enable_options(model)

    assert str(calls[recorded]["device"]) == f"cuda:{local_rank}"


@pytest.mark.parametrize("local_rank", [0, 3])
def test_group_offload_onloads_to_this_ranks_device(monkeypatch, local_rank):
    """Group offloading named the local device already; this holds it to that."""
    model, _ = _model(
        local_rank=local_rank,
        monkeypatch=monkeypatch,
        enable_group_cpu_offload=True,
    )
    offloaded = {}

    class Component(torch.nn.Module):
        """The loop filters on Module, so the recorder has to be one."""

        def enable_group_offload(self, **kwargs):
            offloaded.update(kwargs)

    model.pipe.components = {"transformer": Component()}

    xFuserModel._enable_options(model)

    assert str(offloaded["onload_device"]) == f"cuda:{local_rank}"


def test_group_offload_splits_only_the_components_block_level_reaches(monkeypatch):
    """A component whose blocks block-level grouping cannot reach stays on leaf level."""
    model, _ = _model(
        local_rank=0,
        monkeypatch=monkeypatch,
        enable_group_cpu_offload=True,
    )
    model._get_compiled_pipe_components = lambda: ["transformer", "text_encoder"]
    model._block_level_offload_components = lambda: ["transformer"]
    offload_types = {}

    class Component(torch.nn.Module):
        """The loop filters on Module, so each recorder has to be one."""

        def __init__(self, name):
            super().__init__()
            self.name = name

        def enable_group_offload(self, **kwargs):
            offload_types[self.name] = kwargs["offload_type"]

    model.pipe.components = {
        "transformer": Component("transformer"),
        "text_encoder": Component("text_encoder"),
        "vae": Component("vae"),
    }

    xFuserModel._enable_options(model)

    assert offload_types == {
        "transformer": "block_level",
        "text_encoder": "leaf_level",
        "vae": "leaf_level",
    }


def test_offload_places_only_the_runners_resident_components(monkeypatch):
    """A runner that offloads part of its pipeline gets the rest placed, and quantized, on device."""
    monkeypatch.setattr(placement, "get_world_group", lambda: SimpleNamespace(local_rank=3))
    moved = []

    class Component:
        def __init__(self, name):
            self.name = name

    monkeypatch.setattr(
        placement,
        "move_module_to_device",
        lambda component, device: moved.append((component.name, device)),
    )

    def whole_pipeline_to(device):
        raise AssertionError("an offloaded pipeline must not be moved whole")

    pipe = SimpleNamespace(
        transformer=Component("transformer"),
        text_encoder=Component("text_encoder"),
        to=whole_pipeline_to,
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            enable_model_cpu_offload=True,
            enable_sequential_cpu_offload=False,
            enable_group_cpu_offload=False,
            use_fp4_gemms=False,
            use_int8_gemms=False,
        ),
        pipe=pipe,
        _offload_resident_components=lambda: ("transformer",),
    )
    loader = SimpleNamespace(
        model=model,
        fill_eager_transformers=lambda: None,
        replicated_broadcast_load=lambda: False,
        backends=SimpleNamespace(fp8=None),
    )

    placement.place_pipeline_components(loader)

    assert moved == [("transformer", torch.device("cuda", 3))]


def _resident_pipeline_loader(monkeypatch, components, whole_pipeline_to):
    monkeypatch.setattr(placement, "get_world_group", lambda: SimpleNamespace(local_rank=2))
    pipe = SimpleNamespace(components=components, to=whole_pipeline_to)
    model = SimpleNamespace(
        config=SimpleNamespace(
            enable_model_cpu_offload=False,
            enable_sequential_cpu_offload=False,
            enable_group_cpu_offload=False,
            use_fp4_gemms=False,
            use_int8_gemms=False,
        ),
        pipe=pipe,
    )
    loader = SimpleNamespace(
        model=model,
        fill_eager_transformers=lambda: None,
        replicated_broadcast_load=lambda: False,
        backends=SimpleNamespace(fp8=None),
    )
    return loader, model, pipe


def test_resident_pipeline_without_nvfp4_weights_moves_whole(monkeypatch):
    moved = []
    loader, model, _ = _resident_pipeline_loader(
        monkeypatch,
        {"transformer": torch.nn.Linear(2, 2), "scheduler": object()},
        lambda device: moved.append(device) or "moved_pipe",
    )
    monkeypatch.setattr(
        placement,
        "move_module_to_device",
        lambda *_: pytest.fail("a pipeline without NVFP4 weights moves through pipe.to"),
    )

    placement.place_pipeline_components(loader)

    assert moved == [torch.device("cuda", 2)]
    assert model.pipe == "moved_pipe"


def test_resident_pipeline_with_nvfp4_weights_moves_each_module(monkeypatch):
    """``pipe.to`` is ``Module.to`` on every component, which NVFP4 weights do not support."""
    nvfp4_tensor = pytest.importorskip(
        "torchao.prototype.mx_formats.nvfp4_tensor", reason="torchao provides NVFP4Tensor"
    )
    quantized = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    quantized.weight = torch.nn.Parameter(
        nvfp4_tensor.NVFP4Tensor.to_nvfp4(torch.randn(16, 32, dtype=torch.bfloat16)), requires_grad=False
    )
    plain = torch.nn.Linear(2, 2)

    def whole_pipeline_to(device):
        raise AssertionError("a pipeline holding NVFP4 weights must not go through pipe.to")

    loader, model, pipe = _resident_pipeline_loader(
        monkeypatch,
        {"transformer": quantized, "text_encoder": plain, "scheduler": object()},
        whole_pipeline_to,
    )
    moved = []
    monkeypatch.setattr(placement, "move_module_to_device", lambda module, device: moved.append((module, device)))

    placement.place_pipeline_components(loader)

    assert moved == [(quantized, torch.device("cuda", 2)), (plain, torch.device("cuda", 2))]
    assert model.pipe is pipe


@pytest.mark.parametrize(
    "offload_flag",
    [
        "enable_model_cpu_offload",
        "enable_sequential_cpu_offload",
        "enable_group_cpu_offload",
    ],
)
def test_native_fp8_load_targets_cpu_when_offload_is_requested(monkeypatch, offload_flag):
    monkeypatch.setattr(
        transformer_load,
        "get_world_group",
        lambda: SimpleNamespace(local_rank=3),
    )
    model = SimpleNamespace(config=SimpleNamespace(**{offload_flag: True}))
    adapter = SimpleNamespace(
        format=SimpleNamespace(value="fp8"),
        backend=SimpleNamespace(value="aiter"),
    )

    assert transformer_load.native_quantization_device_map(model, adapter) == {"": "cpu"}


@pytest.mark.parametrize(
    ("format_name", "backend_name"),
    [("fp4", "aiter"), ("int8", "torchao"), ("fp8", "torchao")],
)
def test_other_native_loads_stay_on_accelerator_during_cpu_offload(monkeypatch, format_name, backend_name):
    monkeypatch.setattr(
        transformer_load,
        "get_world_group",
        lambda: SimpleNamespace(local_rank=3),
    )
    model = SimpleNamespace(config=SimpleNamespace(enable_model_cpu_offload=True))
    adapter = SimpleNamespace(
        format=SimpleNamespace(value=format_name),
        backend=SimpleNamespace(value=backend_name),
    )

    assert transformer_load.native_quantization_device_map(model, adapter) == {"": 3}


def test_native_fp8_load_stays_on_accelerator_without_cpu_offload(monkeypatch):
    monkeypatch.setattr(
        transformer_load,
        "get_world_group",
        lambda: SimpleNamespace(local_rank=3),
    )
    model = SimpleNamespace(config=SimpleNamespace())
    adapter = SimpleNamespace(
        format=SimpleNamespace(value="fp8"),
        backend=SimpleNamespace(value="aiter"),
    )

    assert transformer_load.native_quantization_device_map(model, adapter) == {"": 3}


def test_model_offload_routes_only_nvfp4_components_through_tensor_moves(monkeypatch):
    """Model offload moves whole components with Module.to, which NVFP4 weights reject."""
    model, calls = _model(local_rank=0, monkeypatch=monkeypatch, enable_model_cpu_offload=True)
    nvfp4_tensor = pytest.importorskip(
        "torchao.prototype.mx_formats.nvfp4_tensor", reason="torchao provides NVFP4Tensor"
    )
    quantized = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    quantized.weight = torch.nn.Parameter(
        nvfp4_tensor.NVFP4Tensor.to_nvfp4(torch.randn(16, 32, dtype=torch.bfloat16)), requires_grad=False
    )
    plain = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    model.pipe.components = {"transformer": quantized, "vae": plain}

    xFuserModel._enable_options(model)

    assert "model" in calls
    assert "to" in vars(quantized)
    assert "to" not in vars(plain)
    with torch.inference_mode():
        quantized.to("meta")
    assert quantized.weight.qdata.device.type == "meta"
