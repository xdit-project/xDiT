"""The registered quantization backends: what they probe, what they refuse and how they convert a layer."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from xfuser.config.gemm import GEMM_FORMATS, GemmQuantizationSpec
from xfuser.model_executor.layers import mxfp4_linear
from xfuser.model_executor.models.runner_models.loading import backend_adapters as adapters
from xfuser.model_executor.models.runner_models.loading import backend_capabilities as probes
from xfuser.model_executor.models.runner_models.loading.quant_adapter import (
    REGISTRY,
    Capability,
    TargetMappingUnavailable,
    adapter_class,
    implementations,
    plan_eager_blockwise_fallback,
    prepare_native_load,
    text_encoder_formats,
)
from xfuser.model_executor.quant.targets import GemmTargets, Select, resolve

AVAILABLE = Capability(available=True, streams=True, te_streams=True, fsdp_safe=True)
OK = (True, None)


def _adapter(format_name, impl, capability=AVAILABLE):
    return adapter_class(format_name, impl)(capability)


def _plan(profile, *, hybrid=False):
    targets = GemmTargets(transformer=Select(roots=("transformer.blocks",)))
    return resolve(targets, GemmQuantizationSpec.parse(profile), hybrid=hybrid)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_each_format_has_its_implementations():
    assert {name: set(implementations(name)) for name in GEMM_FORMATS} == {
        "fp8": {"aiter", "torchao"},
        "fp4": {"aiter", "torchao"},
        "fp6": {"aiter"},
        "a6w4": {"aiter"},
        "int8": {"aiter", "torchao"},
    }
    assert all(cls.format_name == name and cls.impl == impl for (name, impl), cls in REGISTRY.items())


def test_aiter_fp8_is_preferred_where_both_fp8_implementations_run():
    assert implementations("fp8") == ("aiter", "torchao")


def test_only_fp8_can_be_placed_in_a_text_encoder():
    assert text_encoder_formats() == ("fp8",)


# ---------------------------------------------------------------------------
# Capability probes
# ---------------------------------------------------------------------------


@pytest.fixture
def machine(monkeypatch):
    """Describe the machine to the probes, and make each package probe succeed."""
    calls = []

    def passing(name):
        def probe(*args, **kwargs):
            calls.append(name)
            return OK

        return probe

    for name in (
        "probe_torchao_config",
        "probe_diffusers_config",
        "probe_torchao_text_encoder_streaming",
        "probe_torchao_float8_fsdp",
        "probe_torchao_int8_fsdp",
        "probe_aiter_transformers_streaming",
        "probe_aiter_mxfp4_apis",
        "probe_aiter_mxfp6_apis",
        "probe_aiter_a6w4_apis",
        "probe_aiter_int8_apis",
        "probe_fsdp_non_float_parameters",
    ):
        monkeypatch.setattr(probes, name, passing(name))

    def describe(*, hip=False, cuda=False, capability=None, rdna4=False):
        monkeypatch.setattr(probes, "on_hip", lambda: hip)
        monkeypatch.setattr(probes, "on_cuda", lambda: cuda)
        monkeypatch.setattr(probes, "cuda_capability", lambda: capability if cuda else None)
        monkeypatch.setattr(probes, "probe_aiter_fp8", lambda: OK if rdna4 else (False, "AITER FP8 requires RDNA4"))
        calls.clear()
        return calls

    return describe


def _available():
    return {key for key, cls in REGISTRY.items() if cls.probe().available}


def test_a_machine_without_an_accelerator_stores_no_format(machine):
    calls = machine()

    assert _available() == set()
    assert calls == []
    for cls in REGISTRY.values():
        record = cls.probe()
        assert record.reason
        assert record.streams_reason == record.te_streams_reason == record.fsdp_reason == record.reason


def test_rocm_stores_the_aiter_formats_and_torchao_fp8(machine):
    machine(hip=True)

    assert _available() == {
        ("fp8", "torchao"),
        ("fp4", "aiter"),
        ("fp6", "aiter"),
        ("a6w4", "aiter"),
        ("int8", "aiter"),
    }
    assert adapters.TorchaoNvfp4Adapter.probe().reason == "NVFP4 requires CUDA capability >= 10.0"
    assert adapters.TorchaoInt8Adapter.probe().reason == "TorchAO INT8 is supported only on CUDA"
    assert adapters.AiterFp8Adapter.probe().reason == "AITER FP8 requires RDNA4"


def test_rdna4_adds_aiter_fp8(machine):
    machine(hip=True, rdna4=True)

    record = adapters.AiterFp8Adapter.probe()
    assert record.available and record.streams and record.te_streams and record.fsdp_safe


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((10, 0), {("fp8", "torchao"), ("fp4", "torchao"), ("int8", "torchao")}),
        ((8, 9), {("fp8", "torchao"), ("int8", "torchao")}),
        ((8, 0), {("int8", "torchao")}),
    ],
)
def test_cuda_stores_the_torchao_formats_that_its_capability_allows(machine, capability, expected):
    machine(cuda=True, capability=capability)

    assert _available() == expected


def test_an_aiter_format_without_quantize_on_load_gives_its_reason(machine):
    machine(hip=True)

    record = adapters.AiterMxfp4Adapter.probe()
    assert record.available and record.fsdp_safe
    assert not record.streams and "no safe Diffusers per-weight loader" in record.streams_reason
    assert not record.te_streams

    a6w4 = adapters.AiterA6w4Adapter.probe()
    assert a6w4.available and not a6w4.fsdp_safe
    assert a6w4.fsdp_reason == "A6W4 currently requires eager materialization"


def test_nvfp4_is_not_validated_under_fsdp(machine):
    machine(cuda=True, capability=(10, 0))

    record = adapters.TorchaoNvfp4Adapter.probe()
    assert record.available and record.streams and not record.fsdp_safe
    assert "not validated" in record.fsdp_reason


def test_a_failed_package_probe_keeps_its_reason(machine, monkeypatch):
    machine(hip=True)
    monkeypatch.setattr(
        probes, "probe_aiter_mxfp4_apis", lambda: (False, "missing required AITER MXFP4 API: aiter.gemm_a4w4")
    )
    monkeypatch.setattr(
        probes, "probe_diffusers_config", lambda build: (False, "Diffusers TorchAoConfig per-weight API is unavailable")
    )

    assert adapters.AiterMxfp4Adapter.probe().reason == "missing required AITER MXFP4 API: aiter.gemm_a4w4"
    fp8 = adapters.TorchaoFp8Adapter.probe()
    assert fp8.available and not fp8.streams
    assert fp8.streams_reason == "Diffusers TorchAoConfig per-weight API is unavailable"


@pytest.mark.parametrize(
    ("hip", "cuda", "capability", "expected"),
    [
        (True, False, None, OK),
        (False, False, None, (False, "TorchAO FP8 requires CUDA or HIP/ROCm")),
        (False, True, (8, 9), OK),
        (False, True, (8, 0), (False, "TorchAO FP8 requires CUDA capability >= 8.9; observed 8.0")),
        (False, True, None, (False, "TorchAO FP8 requires CUDA capability >= 8.9; observed unknown")),
    ],
)
def test_torchao_fp8_needs_rocm_or_cuda_capability_89(hip, cuda, capability, expected):
    result = probes.probe_torchao_fp8_accelerator(
        hip_probe=lambda: hip,
        cuda_probe=lambda: cuda,
        cuda_capability_probe=lambda: capability,
    )

    assert result == expected


def test_rocm_fp8_does_not_query_the_cuda_capability():
    def fail():
        raise AssertionError("queried the CUDA capability")

    assert (
        probes.probe_torchao_fp8_accelerator(hip_probe=lambda: True, cuda_probe=fail, cuda_capability_probe=fail) == OK
    )


@pytest.mark.parametrize(
    ("arch", "available"),
    [("gfx950", True), ("gfx1250", True), ("gfx942", False), ("gfx1201", False), (None, False)],
)
def test_aiter_fp4_kernels_exist_only_for_some_architectures(monkeypatch, arch, available):
    monkeypatch.delenv("AITER_FP4x2", raising=False)

    ok, reason = probes.probe_aiter_fp4_kernels(lambda: arch)

    assert ok is available
    assert (reason is None) is available


def test_aiter_fp4_kernels_can_be_disabled_by_the_environment(monkeypatch):
    monkeypatch.setenv("AITER_FP4x2", "0")

    assert probes.probe_aiter_fp4_kernels(lambda: "gfx950") == (
        False,
        "AITER FP4 kernels are disabled by AITER_FP4x2=0",
    )


def _fake_aiter(monkeypatch, **symbols):
    aiter = ModuleType("aiter")
    for name, value in symbols.items():
        setattr(aiter, name, value)
    shuffle = ModuleType("aiter.ops.shuffle")
    shuffle.shuffle_weight = lambda *args, **kwargs: None
    ops = ModuleType("aiter.ops")
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setitem(sys.modules, "aiter.ops", ops)
    monkeypatch.setitem(sys.modules, "aiter.ops.shuffle", shuffle)
    return aiter


def test_the_mxfp4_probe_names_the_missing_aiter_symbol(monkeypatch):
    monkeypatch.delenv("AITER_FP4x2", raising=False)
    complete = dict(
        get_hip_quant=lambda *args: None,
        gemm_a4w4=lambda *args: None,
        QuantType=SimpleNamespace(per_1x32=object()),
    )
    _fake_aiter(monkeypatch, **complete)
    assert probes.probe_aiter_mxfp4_apis(lambda: "gfx950") == OK
    assert not probes.probe_aiter_mxfp4_apis(lambda: "gfx942")[0]

    for missing, named in (
        ("gemm_a4w4", "aiter.gemm_a4w4"),
        ("get_hip_quant", "aiter.get_hip_quant"),
        ("QuantType", "aiter.QuantType.per_1x32"),
    ):
        _fake_aiter(monkeypatch, **{name: value for name, value in complete.items() if name != missing})
        assert probes.probe_aiter_mxfp4_apis(lambda: "gfx950") == (False, f"missing required AITER MXFP4 API: {named}")


@pytest.mark.parametrize(
    ("methods", "streams"),
    [
        (("get_quantize_ops", "param_needs_quantization"), True),
        (("create_quantized_param", "check_if_quantized_param"), True),
        (("create_quantized_param",), False),
        ((), False),
    ],
)
def test_either_per_parameter_quantizer_interface_counts_as_quantize_on_load(methods, streams):
    quantizer = type("Quantizer", (), {name: lambda self: None for name in methods})

    assert probes._quantizes_parameter_by_parameter(quantizer) is streams


# ---------------------------------------------------------------------------
# What a backend refuses
# ---------------------------------------------------------------------------


def _config(**options):
    return SimpleNamespace(**options)


@pytest.mark.parametrize(
    ("low_cpu_mem", "detail"),
    [(True, "torch cannot pin a Float4_e2m1fn_x2 tensor"), (False, "resolves to an invalid ordinal")],
)
def test_aiter_fp4_refuses_group_offload(low_cpu_mem, detail):
    adapter = _adapter("fp4", "aiter")
    config = _config(enable_group_cpu_offload=True, group_offload_low_cpu_mem=low_cpu_mem)

    reason = adapter.unsupported_reason(config, _plan("fp4"))

    assert "--enable_group_cpu_offload cannot be combined with FP4 on the AITER backend" in reason
    assert detail in reason
    assert adapter.unsupported_reason(_config(enable_model_cpu_offload=True), _plan("fp4")) is None


def test_aiter_fp6_refuses_offload_only_in_a_tiered_run():
    adapter = _adapter("fp6", "aiter")
    offload = _config(enable_model_cpu_offload=True)

    assert adapter.unsupported_reason(offload, _plan("fp6")) is None
    reason = adapter.unsupported_reason(offload, _plan("low=fp4,high=fp6"))
    assert "--enable_model_cpu_offload cannot be combined with low=fp4,high=fp6" in reason
    assert adapter.unsupported_reason(_config(), _plan("low=fp4,high=fp6")) is None


@pytest.mark.parametrize(
    "flag", ["enable_model_cpu_offload", "enable_sequential_cpu_offload", "enable_group_cpu_offload"]
)
def test_a6w4_refuses_each_offload_mode(flag):
    adapter = _adapter("a6w4", "aiter")

    reason = adapter.unsupported_reason(_config(**{flag: True}), _plan("a6w4"))

    assert f"--{flag} cannot be combined with a6w4" in reason
    assert adapter.unsupported_reason(_config(), _plan("a6w4")) is None
    assert adapter.eager_only_reason == "A6W4 currently requires eager materialization"


@pytest.mark.parametrize("profile", ["low=fp4,high=fp8", "low=fp8,high=fp4"])
def test_nvfp4_refuses_each_role_in_a_per_step_schedule(profile):
    adapter = _adapter("fp4", "torchao")

    assert "does not implement the per-step GEMM schedule" in adapter.unsupported_reason(
        _config(), _plan(profile, hybrid=True)
    )
    assert adapter.unsupported_reason(_config(), _plan(profile)) is None


def test_nvfp4_is_unavailable_when_the_cuda_capability_cannot_be_read(monkeypatch):
    def unreadable():
        raise RuntimeError("no device")

    monkeypatch.setattr(probes, "cuda_capability", unreadable)

    capability = adapters.TorchaoNvfp4Adapter.probe()

    assert not capability.available
    assert capability.reason == "cannot query CUDA capability for NVFP4: RuntimeError: no device"


def test_torchao_int8_takes_only_layers_of_512_or_more():
    adapter = _adapter("int8", "torchao")

    assert adapter.accepts(nn.Linear(512, 1024))
    assert not adapter.accepts(nn.Linear(511, 1024))
    assert not adapter.accepts(nn.Linear(1024, 256))
    assert adapter.needs_long_sequences


def test_aiter_int8_takes_the_shapes_that_its_gemm_supports(monkeypatch):
    four_wave = ModuleType("aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave")
    four_wave.supports_4wave_int8_shape = lambda m, n, k: (m, n % 64, k % 64) == (0, 0, 0)
    for name in ("aiter", "aiter.ops", "aiter.ops.flydsl"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, four_wave.__name__, four_wave)
    adapter = _adapter("int8", "aiter")

    assert adapter.accepts(nn.Linear(128, 64))
    assert not adapter.accepts(nn.Linear(100, 64))
    assert not adapter.needs_long_sequences


# ---------------------------------------------------------------------------
# The conversion of one linear layer
# ---------------------------------------------------------------------------


class _PackedLayer(nn.Module):
    """Records how a packed AITER layer is built and loaded."""

    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        self.construction = dict(
            in_features=in_features, out_features=out_features, bias=bias, device=device, dtype=dtype
        )

    def load_and_quantize_weights(self, weight, bias=None, *, device=None):
        self.loaded = dict(weight=weight, bias=bias, device=device, source_weight=self.source.weight)


@pytest.mark.parametrize(
    ("format_name", "construction_device"),
    [("fp6", "meta"), ("a6w4", "meta"), ("int8", "meta"), ("fp8", torch.device("cpu"))],
)
def test_a_packed_aiter_backend_builds_its_layer_from_the_released_weight(
    monkeypatch, format_name, construction_device
):
    adapter = _adapter(format_name, "aiter")
    linear = nn.Linear(8, 4, dtype=torch.bfloat16).eval()
    weight, bias = linear.weight.data_ptr(), linear.bias.data_ptr()
    monkeypatch.setattr(_PackedLayer, "source", linear, raising=False)
    monkeypatch.setattr(adapter, "layer_class", lambda: _PackedLayer)

    layer = adapter.quantize_linear(linear, device="cuda:1")

    assert isinstance(layer, _PackedLayer)
    assert layer.construction == dict(
        in_features=8, out_features=4, bias=True, device=construction_device, dtype=torch.bfloat16
    )
    assert layer.training is False
    assert layer.loaded["weight"].data_ptr() == weight and layer.loaded["bias"].data_ptr() == bias
    assert layer.loaded["device"] == "cuda:1"
    # The source layer released its weight before the quantization.
    assert layer.loaded["source_weight"] is None


def test_a_packed_layer_without_bias_gets_no_bias(monkeypatch):
    adapter = _adapter("fp6", "aiter")
    linear = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    monkeypatch.setattr(_PackedLayer, "source", linear, raising=False)
    monkeypatch.setattr(adapter, "layer_class", lambda: _PackedLayer)

    layer = adapter.quantize_linear(linear, device="cuda:0")

    assert layer.construction["bias"] is False
    assert layer.loaded["bias"] is None


@pytest.mark.parametrize(("device", "expected"), [(None, torch.device("cpu")), ("meta", torch.device("meta"))])
def test_aiter_fp4_packs_on_the_conversion_device(monkeypatch, device, expected):
    built = []

    class Layer(nn.Module):
        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            super().__init__()
            built.append(
                dict(in_features=in_features, out_features=out_features, bias=bias, device=device, dtype=dtype)
            )

        def load_and_quantize_weights(self, weight, bias=None):
            self.loaded = (weight, bias)

    monkeypatch.setattr(mxfp4_linear, "xFuserMXFP4Linear", Layer)
    linear = nn.Linear(8, 4, dtype=torch.bfloat16).eval()
    weight, bias = linear.weight.detach().clone(), linear.bias.detach().clone()

    layer = _adapter("fp4", "aiter").quantize_linear(linear, device=device)

    assert built == [dict(in_features=8, out_features=4, bias=True, device=expected, dtype=torch.bfloat16)]
    assert [tensor.device for tensor in layer.loaded] == [expected, expected]
    if expected.type == "cpu":
        assert torch.equal(layer.loaded[0], weight) and torch.equal(layer.loaded[1], bias)
    # The packed layer keeps the mode of the source layer, and the source layer keeps no weight.
    assert not layer.training
    assert linear.weight is None and linear.bias is None


@pytest.mark.parametrize(
    ("format_name", "config_name"),
    [
        ("fp8", "Float8DynamicActivationFloat8WeightConfig"),
        ("fp4", "NVFP4DynamicActivationNVFP4WeightConfig"),
        ("int8", "Int8DynamicActivationInt8WeightConfig"),
    ],
)
def test_a_torchao_backend_moves_the_layer_and_quantizes_it_in_place(monkeypatch, format_name, config_name):
    quant_api = pytest.importorskip("torchao.quantization.quant_api", reason="torchao provides quantize_")
    seen = []
    monkeypatch.setattr(
        quant_api,
        "quantize_",
        lambda module, config: seen.append((module, type(config).__name__, module.weight.device.type)),
    )
    adapter = _adapter(format_name, "torchao")
    linear = nn.Linear(32, 16, dtype=torch.bfloat16)

    # The meta device stands in for an accelerator.
    layer = adapter.quantize_linear(linear, device="meta")

    assert layer is linear
    assert seen == [(linear, config_name, "meta")]
    assert adapter.moves_module_to_device


def _torchao_quantized(format_name, device):
    from torchao.utils import TorchAOBaseTensor

    linear = nn.Linear(64, 64, dtype=torch.bfloat16)
    layer = _adapter(format_name, "torchao").quantize_linear(linear, device=device)
    return layer is linear and isinstance(linear.weight, TorchAOBaseTensor)


def test_the_installed_torchao_quantizes_one_linear_layer_to_int8():
    pytest.importorskip("torchao", reason="torchao quantizes the layer")

    assert _torchao_quantized("int8", None)


@pytest.mark.accelerator
def test_the_installed_torchao_quantizes_one_linear_layer_to_fp8():
    pytest.importorskip("torchao", reason="torchao quantizes the layer")
    if not torch.cuda.is_available() or not probes.probe_torchao_fp8_accelerator()[0]:
        pytest.skip("TorchAO float8 needs ROCm or CUDA capability >= 8.9")

    assert _torchao_quantized("fp8", 0)


# ---------------------------------------------------------------------------
# Quantize-on-load
# ---------------------------------------------------------------------------


class _Structure(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.ModuleDict({"attn": nn.Linear(1024, 1024), "small": nn.Linear(64, 64)}) for _ in range(2)
        )
        self.proj_out = nn.Linear(1024, 1024)


def _stream_names(adapter, leaf_format, roots=("blocks",), model_factory=_Structure, whole=True):
    return adapter.stream_names(roots, leaf_format=leaf_format, whole=whole, model_factory=model_factory)


def _below_blocks(format_name):
    return lambda name: format_name if name.startswith("blocks.") else None


def test_a_torchao_load_excludes_each_linear_that_does_not_take_its_format():
    exclusions, streamed = _stream_names(_adapter("fp8", "torchao"), _below_blocks("fp8"))

    assert exclusions == ("proj_out",)
    assert streamed == ("blocks",)


def test_a_torchao_load_excludes_the_layers_that_the_backend_does_not_accept():
    exclusions, streamed = _stream_names(_adapter("int8", "torchao"), _below_blocks("int8"))

    assert exclusions == ("blocks.0.small", "blocks.1.small", "proj_out")
    assert streamed == ("blocks",)


def test_a_torchao_load_names_its_layers_when_another_format_takes_some_of_them():
    def leaf_format(name):
        if name.startswith("blocks.0."):
            return "fp8"
        return "fp4" if name.startswith("blocks.") else None

    exclusions, streamed = _stream_names(_adapter("fp4", "torchao"), leaf_format)

    assert exclusions == ("blocks.0.attn", "blocks.0.small", "proj_out")
    assert streamed == ("blocks.1.attn", "blocks.1.small")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model_factory": None}, "no model structure factory"),
        ({"model_factory": lambda: (_ for _ in ()).throw(OSError("offline"))}, "OSError: offline"),
        ({"roots": ("missing_blocks",)}, "model structure is missing 'missing_blocks'"),
    ],
)
def test_a_torchao_load_without_a_usable_structure_is_unavailable(kwargs, message):
    with pytest.raises(TargetMappingUnavailable, match=message):
        _stream_names(_adapter("fp8", "torchao"), _below_blocks("fp8"), **kwargs)


def _native_load(adapter, **options):
    return prepare_native_load(
        adapter,
        component_name="transformer",
        roots=("blocks",),
        leaf_format=_below_blocks(adapter.format_name),
        whole=True,
        stream_quant=True,
        model_factory=_Structure,
        **options,
    )


def test_a_load_falls_back_when_the_backend_cannot_express_the_targets(monkeypatch):
    adapter = _adapter("fp8", "aiter")

    def unavailable(roots, **kwargs):
        raise TargetMappingUnavailable("the targets have no mapping")

    monkeypatch.setattr(adapter, "stream_names", unavailable)

    prepared = _native_load(adapter)

    assert prepared.quantization_config is None
    assert prepared.descriptor.materialization_mode == "post_load"
    assert prepared.descriptor.fallback_reason == "the targets have no mapping"


def test_a_load_does_not_hide_an_unexpected_failure_of_the_stream_config(monkeypatch):
    adapter = _adapter("fp8", "aiter")

    def broken(names):
        raise KeyError("registration")

    monkeypatch.setattr(adapter, "transformer_stream_config", broken)

    with pytest.raises(KeyError, match="registration"):
        _native_load(adapter)


def test_a_torchao_config_that_diffusers_refuses_is_a_fallback(monkeypatch):
    adapter = _adapter("fp8", "torchao")

    def refused(exclusions, quant_config):
        raise ValueError("unknown argument")

    monkeypatch.setattr(type(adapter), "build_quant_config", staticmethod(lambda row_scales=False: object()))
    monkeypatch.setattr(type(adapter), "build_stream_config", staticmethod(refused))

    prepared = _native_load(adapter)

    assert prepared.descriptor.materialization_mode == "post_load"
    assert prepared.descriptor.fallback_reason == (
        "Diffusers TorchAoConfig API is unavailable: ValueError: unknown argument"
    )


def test_a_per_step_schedule_stops_the_quantize_on_load_of_its_format():
    prepared = _native_load(_adapter("fp8", "aiter"), hybrid=True)

    assert prepared.quantization_config is None
    assert "per-step GEMM schedule" in prepared.descriptor.fallback_reason


def _post_load():
    return SimpleNamespace(descriptor=SimpleNamespace(materialization_mode="post_load"))


def _local_fill(prepared=None, **options):
    arguments = {
        "prepared": prepared or _post_load(),
        "targets": ("blocks",),
        "wrap_attrs": ("blocks",),
        "world_size": 1,
        "standard_loader": True,
        "offload_requested": False,
    }
    return plan_eager_blockwise_fallback(**{**arguments, **options})


def test_a_one_rank_load_that_converts_later_can_fill_its_blocks_locally():
    plan = _local_fill()

    assert plan.enabled is True
    assert plan.reason is None


@pytest.mark.parametrize(
    "options",
    [
        {"prepared": SimpleNamespace(descriptor=SimpleNamespace(materialization_mode="streaming"))},
        {"targets": ("tail",)},
        {"targets": ()},
        {"world_size": 2},
        {"standard_loader": False},
        {"offload_requested": True},
        {"eager_only_reason": "A6W4 currently requires eager materialization"},
    ],
)
def test_a_local_block_fill_refuses_a_load_that_it_cannot_do(options):
    plan = _local_fill(**options)

    assert plan.enabled is False
    assert plan.reason


def test_an_aiter_fp8_load_names_whole_targets_only():
    adapter = _adapter("fp8", "aiter")

    assert _stream_names(adapter, _below_blocks("fp8"), model_factory=None) == (("blocks",), ("blocks",))
    with pytest.raises(TargetMappingUnavailable, match="does not give all of them FP8"):
        _stream_names(adapter, _below_blocks("fp8"), whole=False)


@pytest.mark.parametrize(
    ("row_scales", "granularity", "storage"),
    [(False, "tensor", "tensorwise_dynamic"), (True, "row", "rowwise_dynamic")],
)
def test_torchao_fp8_row_scales_reach_the_conversion_and_the_quantize_on_load(
    monkeypatch, row_scales, granularity, storage
):
    from xfuser.core.utils import runner_utils

    converted = []
    monkeypatch.setattr(
        runner_utils, "build_torchao_fp8_config", lambda *, row_scales: "row" if row_scales else "tensor"
    )
    fakes = {
        "diffusers": SimpleNamespace(TorchAoConfig=lambda quant_type, modules_to_not_convert: quant_type),
        "torchao.quantization.quant_api": SimpleNamespace(quantize_=lambda module, config: converted.append(config)),
        "xfuser.model_executor.quant.torchao_quantizer": SimpleNamespace(register_torchao_fp32_policy=lambda: None),
    }
    for name, fake in fakes.items():
        monkeypatch.setitem(sys.modules, name, fake)
    adapter = adapters.TorchaoFp8Adapter(AVAILABLE, row_scales=row_scales)

    adapter.quantize_linear(nn.Linear(8, 8), device=None)

    assert adapter.storage_semantics == storage
    assert adapter.transformer_stream_config(["proj_out"]) == granularity
    assert converted == [granularity]


@pytest.mark.parametrize(("row_scales", "granularity"), [(False, "PerTensor"), (True, "PerRow")])
def test_the_installed_torchao_stream_config_keeps_the_fp8_settings(row_scales, granularity):
    pytest.importorskip("diffusers")
    torchao_granularity = pytest.importorskip("torchao.quantization.granularity")

    adapter = adapters.TorchaoFp8Adapter(AVAILABLE, row_scales=row_scales)
    config = adapter.transformer_stream_config(["input_proj"])

    assert config.modules_to_not_convert == ["input_proj"]
    assert config.quant_type.set_inductor_config is False
    assert all(isinstance(value, getattr(torchao_granularity, granularity)) for value in config.quant_type.granularity)


@pytest.mark.accelerator
def test_native_diffusers_load_quantizes_only_targeted_linears(tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("torchao")
    if not torch.cuda.is_available():
        pytest.skip("TorchAO float8 runtime needs a supported accelerator")
    if not probes.probe_torchao_fp8_accelerator()[0]:
        pytest.skip("TorchAO float8 runtime needs ROCm or CUDA capability >= 8.9")

    from diffusers import ConfigMixin, ModelMixin
    from diffusers.configuration_utils import register_to_config
    from torchao.utils import TorchAOBaseTensor

    # TorchAO silently leaves a linear in bf16 unless both dimensions are a
    # multiple of 16, which _scaled_mm requires.
    class TinyTransformer(ModelMixin, ConfigMixin):
        @register_to_config
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(32, 32)])
            self.input_proj = torch.nn.Linear(32, 32)

    adapter = _adapter("fp8", "torchao")
    TinyTransformer().to(torch.bfloat16).save_pretrained(tmp_path)
    exclusions, _ = _stream_names(adapter, _below_blocks("fp8"), model_factory=TinyTransformer)

    loaded = TinyTransformer.from_pretrained(
        tmp_path,
        torch_dtype=torch.bfloat16,
        quantization_config=adapter.transformer_stream_config(exclusions),
        device_map={"": 0},
    )

    assert isinstance(loaded.blocks[0].weight, TorchAOBaseTensor)
    assert not isinstance(loaded.input_proj.weight, TorchAOBaseTensor)
    assert loaded.input_proj.weight.dtype is torch.bfloat16
