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


@pytest.fixture
def cpu_group_offload(monkeypatch):
    from diffusers.hooks import group_offloading

    cpu = torch.device("cpu")
    trackers = {}
    apply = group_offloading.apply_group_offloading

    def apply_on_cpu(module, *, use_stream, record_stream, **kwargs):
        assert record_stream == use_stream
        apply(module, **kwargs)
        if use_stream:
            # Install Diffusers' streamed tracing hooks without allocating a transfer stream.
            group = group_offloading.ModuleGroup([], cpu, cpu, offload_leader=module, onload_leader=module)
            config = group_offloading.GroupOffloadingConfig(
                cpu, cpu, group_offloading.GroupOffloadingType.LEAF_LEVEL, False, False, False
            )
            group_offloading._apply_lazy_group_offloading_hook(module, group, config=config)
            tracker = module._diffusers_hook.get_hook("lazy_prefetch_group_offloading")
            assert isinstance(tracker, group_offloading.LazyPrefetchGroupOffloadingHook)
            assert any(
                isinstance(
                    submodule._diffusers_hook.get_hook("layer_execution_tracker"),
                    group_offloading.LayerExecutionTrackerHook,
                )
                for submodule in module.modules()
                if hasattr(submodule, "_diffusers_hook")
            )
            trackers[module] = tracker

    # ModelMixin.enable_group_offload and the runner import this public entry point.
    monkeypatch.setattr("diffusers.hooks.apply_group_offloading", apply_on_cpu)
    model, _ = _model(local_rank=0, monkeypatch=monkeypatch, enable_group_cpu_offload=True)
    model._local_onload_device = lambda: cpu
    return model, trackers


@pytest.mark.parametrize("vae_class", ["AutoencoderKL", "AutoencoderKLFlux2"])
def test_direct_vae_calls_finalize_leaf_prefetch(cpu_group_offload, vae_class):
    import diffusers

    model, trackers = cpu_group_offload
    vae_type = getattr(diffusers, vae_class, None)
    if vae_type is None:
        pytest.skip(f"Diffusers does not provide {vae_class}")
    vae = vae_type(
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
        block_out_channels=(8,),
        latent_channels=4,
        norm_num_groups=4,
    ).eval()
    model.pipe.components = {"vae": vae}
    latents = torch.ones(1, 4, 4, 4)
    image = torch.ones(1, 3, 4, 4)
    with torch.no_grad():
        expected_image = vae.decode(latents).sample
        expected_latents = vae.encode(image).latent_dist.mode()

        xFuserModel._enable_options(model)
        decoder = vae.decoder
        if vae_class == "AutoencoderKLFlux2":
            vae.decoder = torch.compile(decoder, backend="eager")

        for call, component, expected in (
            (lambda: vae.decode(latents).sample, decoder, expected_image),
            (lambda: vae.encode(image).latent_dist.mode(), vae.encoder, expected_latents),
        ):
            tracker_root = next(module for module in trackers if component in module.modules())
            trace = trackers[tracker_root].execution_order
            torch.testing.assert_close(call(), expected)
            first_count = len(trace)
            torch.testing.assert_close(call(), expected)
            assert len(trace) == first_count > 0, f"Trace grew {first_count} -> {len(trace)}"
            assert tracker_root._diffusers_hook.get_hook("lazy_prefetch_group_offloading") is None
            first_leaf = trace[0][1]._diffusers_hook.get_hook("group_offloading")
            assert first_leaf.next_group is not None
            assert not first_leaf.next_group.onload_self

    for conv in (vae.quant_conv, vae.post_quant_conv):
        assert conv not in trackers
        group = conv._diffusers_hook.get_hook("group_offloading").group
        assert any(weight is conv.weight for module in group.modules for weight in module.parameters())
    if vae_class == "AutoencoderKLFlux2":
        assert vae.bn not in trackers
        group = vae.bn._diffusers_hook.get_hook("group_offloading").group
        assert any(buffer is vae.bn.running_mean for buffer in group.buffers)
        assert any(buffer is vae.bn.running_var for buffer in group.buffers)


def test_vae_without_group_offload_support_is_rejected(cpu_group_offload, monkeypatch):
    from diffusers import AutoencoderKL

    model, _ = cpu_group_offload
    vae = AutoencoderKL(block_out_channels=(8,), latent_channels=4, norm_num_groups=4)
    monkeypatch.setattr(vae, "_supports_group_offloading", False)
    model.pipe.components = {"vae": vae}

    with pytest.raises(ValueError, match="does not support group offloading"):
        xFuserModel._enable_options(model)


@pytest.mark.parametrize("vae_class", ["AutoencoderKLWan", "AutoencoderKLQwenImage"])
def test_temporal_vae_offloads_leaves_with_frame_dependent_execution(cpu_group_offload, vae_class):
    import diffusers

    model, trackers = cpu_group_offload
    vae_type = getattr(diffusers, vae_class, None)
    if vae_type is None:
        pytest.skip(f"Diffusers does not provide {vae_class}")
    vae = vae_type(base_dim=8, z_dim=4, dim_mult=[1, 2], num_res_blocks=1, temperal_downsample=[True]).eval()
    model.pipe.components = {"vae": vae}
    latents = torch.ones(1, 4, 2, 4, 4)
    video = torch.ones(1, 3, 5, 4, 4)
    with torch.no_grad():
        expected_video = vae.decode(latents).sample
        expected_latents = vae.encode(video).latent_dist.mode()
        xFuserModel._enable_options(model)
        assert vae in trackers, "Temporal VAE must request streamed offload"
        assert vae._diffusers_hook.get_hook("lazy_prefetch_group_offloading") is None
        for module in vae.modules():
            registry = getattr(module, "_diffusers_hook", None)
            assert registry is None or registry.get_hook("layer_execution_tracker") is None
        for _ in range(2):
            torch.testing.assert_close(vae.decode(latents).sample, expected_video)
            torch.testing.assert_close(vae.encode(video).latent_dist.mode(), expected_latents)

    for conv in (vae.quant_conv, vae.post_quant_conv):
        assert conv._diffusers_hook.get_hook("group_offloading") is not None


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
