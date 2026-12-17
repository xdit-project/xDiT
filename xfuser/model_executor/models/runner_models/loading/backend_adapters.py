"""The GEMM quantization backends: one registered adapter class for each (format, implementation).

An adapter states what its backend stores, probes what this machine can run, and converts one
linear layer. ``QuantAdapter`` in ``quant_adapter`` defines the interface, and the rest of the
loader uses only that interface.

The order of the classes of one format is the order of preference between its implementations.
Nothing here imports torch, AITER or TorchAO at module level. An adapter imports its kernels when
it probes or converts.
"""

import functools
from typing import Optional

from . import backend_capabilities as probes
from .quant_adapter import Capability, QuantAdapter, TargetMappingUnavailable, register

_OFFLOAD_FLAGS = (
    "enable_model_cpu_offload",
    "enable_sequential_cpu_offload",
    "enable_group_cpu_offload",
)


def _offload_flags(config) -> str:
    """The CPU offload options that the configuration sets, as command-line text."""
    return ", ".join(f"--{flag}" for flag in _OFFLOAD_FLAGS if getattr(config, flag, False))


# ---------------------------------------------------------------------------
# AITER
# ---------------------------------------------------------------------------


class _AiterPackedAdapter(QuantAdapter):
    """A backend that replaces a linear layer with an AITER layer that packs the weight."""

    parameter_semantics = "packed_weight_parameter"
    serialization = "packed_state_supported_not_portable"

    def layer_class(self):
        raise NotImplementedError

    def quantize_linear(self, linear, *, device):
        weight = linear.weight.data
        bias = linear.bias.data if linear.bias is not None else None
        layer = self.layer_class()(
            linear.in_features,
            linear.out_features,
            bias=bias is not None,
            device=self._construction_device(weight),
            dtype=weight.dtype,
        )
        layer.train(linear.training)
        # Release the weight from the source layer before the quantization, so that the device
        # holds one full-precision copy at most.
        linear.weight = None
        linear.bias = None
        layer.load_and_quantize_weights(weight, bias, device=device)
        return layer

    def _construction_device(self, weight):
        # The layer allocates its packed weight in load_and_quantize_weights.
        return "meta"


@register("fp8", "aiter")
class AiterFp8Adapter(_AiterPackedAdapter):
    """Block-128 FP8 through AITER's ``gemm_a8w8_blockscale``."""

    storage_semantics = "block_128_scaled"
    auxiliary_state_semantics = "persistent_scale_buffer"
    converts_before_device_move = True
    evicts_under_offload = True
    loads_to_host_under_offload = True
    meta_layout_matches_storage = True
    places_text_encoder = True

    @classmethod
    def probe(cls) -> Capability:
        return Capability.probed(
            probes.probe_aiter_fp8(),
            streams=lambda: (True, None),
            te_streams=probes.probe_aiter_transformers_streaming,
            fsdp=lambda: (True, None),
        )

    def layer_class(self):
        from xfuser.model_executor.layers.fp8_linear import xFuserFP8BlockScaleLinear

        return xFuserFP8BlockScaleLinear

    def _construction_device(self, weight):
        return weight.device

    def apply_meta_layout(self, module, targets) -> None:
        from torch import nn

        from xfuser.model_executor.layers.fp8_linear import _fp8_dtype
        from xfuser.model_executor.quant.aiter_fp8_quantizer import _swap_linears_to_fp8

        for target in targets:
            _swap_linears_to_fp8(module.get_submodule(target), preshuffle=False, add_scale_buffer=True)
        fp8 = _fp8_dtype()
        for layer in module.modules():
            if isinstance(layer, self.layer_class()) and layer.weight is not None and layer.weight.is_meta:
                # The placeholder weight takes the FP8 dtype of the state that rank 0 sends.
                layer.weight = nn.Parameter(layer.weight.to(fp8), requires_grad=False)
                # The quantize-on-load of rank 0 keeps the FP8 weight in ``weight_fp8`` and the scale
                # in the ``weight_scale`` buffer. The meta layers get the same names, order and
                # shapes, which the broadcast and the state-dict fill both need.
                layer.absorb_fp8_weight_from_weight_attr()

    def stream_names(self, roots, *, leaf_format, whole, model_factory):
        if not whole:
            raise TargetMappingUnavailable(
                "AITER FP8 quantize-on-load converts each linear layer below a target, "
                "and this run does not give all of them FP8"
            )
        return tuple(roots), tuple(roots)

    def transformer_stream_config(self, names):
        from xfuser.model_executor.quant.aiter_load import stream_config

        return stream_config(list(names))

    def text_encoder_stream_config(self, names):
        from .text_encoder_adapter import TextEncoderFrameworkAdapter

        return TextEncoderFrameworkAdapter().component_quantization_config(backend="aiter", targets=names)


@register("fp4", "aiter")
class AiterMxfp4Adapter(QuantAdapter):
    """MXFP4 through AITER's ``gemm_a4w4``."""

    storage_semantics = "aiter_mxfp4_per_1x32"
    parameter_semantics = "packed_weight_parameter"
    auxiliary_state_semantics = "replicated_scale_buffer"
    serialization = "packed_state_supported_not_portable"

    @classmethod
    def probe(cls) -> Capability:
        available = probes.probe_aiter_mxfp4_apis() if probes.on_hip() else (False, "AITER MXFP4 requires ROCm")
        return Capability.probed(
            available,
            streams=lambda: (
                False,
                "AITER MXFP4 conversion requires each full-precision weight before creating "
                "xFuserMXFP4Linear packed state; no safe Diffusers per-weight loader exists",
            ),
            fsdp=probes.probe_fsdp_non_float_parameters,
        )

    def unsupported_reason(self, config, plan) -> Optional[str]:
        # Group offload moves the parameters of a module between the host and the device around
        # each call, and the packed FP4 weights cannot make either move.
        if not getattr(config, "enable_group_cpu_offload", False):
            return None
        detail = (
            "torch cannot pin a Float4_e2m1fn_x2 tensor"
            if getattr(config, "group_offload_low_cpu_mem", False)
            else "AITER binds a device from the parameter it is given, and a host parameter resolves to an invalid ordinal"
        )
        return (
            f"--enable_group_cpu_offload cannot be combined with FP4 on the AITER backend: {detail}. "
            "Offload the model at FP8 or bf16, or run FP4 without offload."
        )

    def quantize_linear(self, linear, *, device):
        import torch

        from xfuser.model_executor.layers.mxfp4_linear import xFuserMXFP4Linear

        # The layer packs the weight on the conversion device, or on the device of the weight
        # when the conversion names no device.
        target = linear.weight.device if device is None else torch.device(device)
        weight = linear.weight.data.to(target)
        bias = linear.bias.data.to(target) if linear.bias is not None else None
        layer = xFuserMXFP4Linear(
            linear.in_features,
            linear.out_features,
            bias=bias is not None,
            device=target,
            dtype=weight.dtype,
        )
        layer.train(linear.training)
        # The source layer is replaced, so it keeps no reference to its weight.
        linear.weight = None
        linear.bias = None
        with torch.no_grad():
            layer.load_and_quantize_weights(weight, bias)
        return layer


@register("fp6", "aiter")
class AiterMxfp6Adapter(_AiterPackedAdapter):
    """MXFP6 through AITER's ``gemm_a6w6``."""

    storage_semantics = "aiter_mxfp6_e2m3_per_1x32"
    auxiliary_state_semantics = "persistent_scale_buffer"
    evicts_under_offload = True

    @classmethod
    def probe(cls) -> Capability:
        available = probes.probe_aiter_mxfp6_apis() if probes.on_hip() else (False, "AITER MXFP6 requires ROCm")
        return Capability.probed(
            available,
            streams=lambda: (
                False,
                "AITER MXFP6 conversion requires each full-precision weight before creating "
                "xFuserMXFP6Linear packed state; no native Diffusers per-weight loader exists",
            ),
            fsdp=probes.probe_fsdp_non_float_parameters,
        )

    def unsupported_reason(self, config, plan) -> Optional[str]:
        flags = _offload_flags(config)
        if flags and plan.high is not None:
            return (
                f"{flags} cannot be combined with low={plan.low},high={plan.high} on the AITER backend: "
                "mixed-MXFP packing requires GPU-resident source weights."
            )
        return None

    def layer_class(self):
        from xfuser.model_executor.layers.mxfp6_linear import xFuserMXFP6Linear

        return xFuserMXFP6Linear


@register("a6w4", "aiter")
class AiterA6w4Adapter(_AiterPackedAdapter):
    """MXFP4 weights with MXFP6 activations through AITER's ``gemm_a6w4``."""

    storage_semantics = "aiter_a6w4_per_1x32"
    auxiliary_state_semantics = "persistent_scale_buffer"
    eager_only_reason = "A6W4 currently requires eager materialization"

    @classmethod
    def probe(cls) -> Capability:
        available = probes.probe_aiter_a6w4_apis() if probes.on_hip() else (False, "AITER A6W4 requires ROCm")
        return Capability.probed(available, fsdp=lambda: (False, cls.eager_only_reason))

    def unsupported_reason(self, config, plan) -> Optional[str]:
        flags = _offload_flags(config)
        if flags:
            return (
                f"{flags} cannot be combined with a6w4 on the AITER backend: "
                "mixed-MXFP packing requires GPU-resident source weights."
            )
        return None

    def layer_class(self):
        from xfuser.model_executor.layers.mixed_mxfp_linear import xFuserA6W4Linear

        return xFuserA6W4Linear


@register("int8", "aiter")
class AiterInt8Adapter(_AiterPackedAdapter):
    """Signed INT8 through AITER's 4-wave ``gemm_a8w8_bpreshuffle``."""

    storage_semantics = "aiter_int8_per_row_preshuffled"
    auxiliary_state_semantics = "replicated_scale_buffer"
    serialization = "runtime_conversion_only"

    @classmethod
    def probe(cls) -> Capability:
        available = probes.probe_aiter_int8_apis() if probes.on_hip() else (False, "AITER INT8 requires ROCm gfx950")
        return Capability.probed(
            available,
            streams=lambda: (
                False,
                "AITER INT8 conversion requires each full-precision weight before creating "
                "preshuffled signed-INT8 state; no native Diffusers per-weight loader exists",
            ),
            fsdp=probes.probe_fsdp_non_float_parameters,
        )

    def accepts(self, linear) -> bool:
        from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave import supports_4wave_int8_shape

        # The number of rows is known only at each call, where the GEMM checks it.
        return bool(supports_4wave_int8_shape(0, linear.out_features, linear.in_features))

    def layer_class(self):
        from xfuser.model_executor.layers.aiter_int8_linear import xFuserAiterInt8Linear

        return xFuserAiterInt8Linear


# ---------------------------------------------------------------------------
# TorchAO
# ---------------------------------------------------------------------------


class _TorchaoAdapter(QuantAdapter):
    """A backend that quantizes a linear layer in place with a TorchAO config."""

    moves_module_to_device = True
    # The name of the format in the probe messages.
    label = ""

    @staticmethod
    def build_quant_config():
        raise NotImplementedError

    @functools.cached_property
    def quant_config(self):
        """The config of this adapter. The conversion after the load and the quantize-on-load both use it."""
        return self.build_quant_config()

    @classmethod
    def build_stream_config(cls, exclusions, quant_config=None):
        """The Diffusers config that quantizes each linear layer, except ``exclusions``, during the load.

        Without ``quant_config``, it uses the config from ``build_quant_config``.
        """
        from diffusers import TorchAoConfig

        from xfuser.model_executor.quant.torchao_quantizer import register_torchao_fp32_policy

        register_torchao_fp32_policy()
        if quant_config is None:
            quant_config = cls.build_quant_config()
        return TorchAoConfig(quant_config, modules_to_not_convert=list(exclusions))

    def quantize_linear(self, linear, *, device):
        from torchao.quantization.quant_api import quantize_

        # Move one full-precision layer at a time. TorchAO then makes the quantized weight on the device.
        if device is not None:
            linear.to(device)
        quantize_(linear, config=self.quant_config)
        return linear

    def stream_names(self, roots, *, leaf_format, whole, model_factory):
        """Name the linear layers that the load must not quantize. A TorchAO config excludes modules."""
        from torch import nn

        if model_factory is None:
            raise TargetMappingUnavailable("target mapping unavailable: no model structure factory")
        try:
            model = model_factory()
        except Exception as exc:
            raise TargetMappingUnavailable(f"target mapping unavailable: {type(exc).__name__}: {exc}") from exc
        for root in roots:
            try:
                model.get_submodule(root)
            except (AttributeError, KeyError) as exc:
                raise TargetMappingUnavailable(
                    f"target mapping unavailable: model structure is missing '{root}'"
                ) from exc

        exclusions, streamed = [], []
        other_format = False
        for name, module in model.named_modules():
            if not name or not isinstance(module, nn.Linear):
                continue
            format_name = leaf_format(name)
            if format_name == self.format_name and self.accepts(module):
                streamed.append(name)
            else:
                exclusions.append(name)
                other_format = other_format or format_name not in (None, self.format_name)
        # The post-load conversion must still reach the layers that take another format.
        return tuple(exclusions), (tuple(streamed) if other_format else tuple(roots))

    def transformer_stream_config(self, names):
        try:
            return self.build_stream_config(names, self.quant_config)
        except Exception as exc:
            raise TargetMappingUnavailable(
                f"Diffusers TorchAoConfig API is unavailable: {type(exc).__name__}: {exc}"
            ) from exc


@register("fp8", "torchao")
class TorchaoFp8Adapter(_TorchaoAdapter):
    """Dynamic FP8 through TorchAO, with one scale per tensor, or per row where the device runs that faster."""

    label = "FP8 conversion"
    storage_semantics = "tensorwise_dynamic"
    parameter_semantics = "torchao_float8_tensor_subclass"
    places_text_encoder = True

    def __init__(self, capability: Capability, *, row_scales: bool = False) -> None:
        super().__init__(capability)
        # One scale for each activation row and weight output channel, instead of one for each tensor.
        self.row_scales = row_scales
        if row_scales:
            self.storage_semantics = "rowwise_dynamic"

    @classmethod
    def for_run(cls, capability: Capability, *, under_fsdp2: bool) -> "TorchaoFp8Adapter":
        from xfuser.core.utils.runner_utils import prefers_fp8_row_scales

        # The Float8Tensor patches for FSDP2 accept only one scale for each tensor.
        return cls(capability, row_scales=prefers_fp8_row_scales() and not under_fsdp2)

    @staticmethod
    def build_quant_config(row_scales: bool = False):
        from xfuser.core.utils.runner_utils import build_torchao_fp8_config

        return build_torchao_fp8_config(row_scales=row_scales)

    @functools.cached_property
    def quant_config(self):
        return self.build_quant_config(row_scales=self.row_scales)

    @classmethod
    def probe(cls) -> Capability:
        available, reason = probes.probe_torchao_fp8_accelerator()
        if available:
            available, reason = probes.probe_torchao_config(cls.label, cls.build_quant_config)
        return Capability.probed(
            (available, reason),
            streams=lambda: probes.probe_diffusers_config(cls.build_stream_config),
            te_streams=probes.probe_torchao_text_encoder_streaming,
            fsdp=probes.probe_torchao_float8_fsdp,
        )

    def text_encoder_stream_config(self, names):
        from .text_encoder_adapter import TextEncoderFrameworkAdapter

        return TextEncoderFrameworkAdapter().component_quantization_config(
            backend="torchao",
            targets=(),
            exclusions=names,
            row_scales=self.row_scales,
        )


@register("fp4", "torchao")
class TorchaoNvfp4Adapter(_TorchaoAdapter):
    """NVFP4 through TorchAO, on CUDA."""

    label = "NVFP4"
    storage_semantics = "torchao_nvfp4_dynamic_per_tensor"
    parameter_semantics = "torchao_nvfp4_tensor_subclass"

    @staticmethod
    def build_quant_config():
        from torchao.prototype.mx_formats.inference_workflow import NVFP4DynamicActivationNVFP4WeightConfig

        return NVFP4DynamicActivationNVFP4WeightConfig(
            use_dynamic_per_tensor_scale=True,
            use_triton_kernel=True,
        )

    @classmethod
    def probe(cls) -> Capability:
        try:
            capability = probes.cuda_capability()
        except Exception as exc:
            return Capability.probed((False, f"cannot query CUDA capability for NVFP4: {type(exc).__name__}: {exc}"))
        if capability is not None and capability >= (10, 0):
            available = probes.probe_torchao_config(cls.label, cls.build_quant_config)
        else:
            available = (False, "NVFP4 requires CUDA capability >= 10.0")
        return Capability.probed(
            available,
            streams=lambda: probes.probe_diffusers_config(cls.build_stream_config),
            fsdp=lambda: (False, "NVFP4 tensor-subclass FSDP gather/scatter support is not validated"),
        )

    def unsupported_reason(self, config, plan) -> Optional[str]:
        # The plan selects this backend only when the run uses NVFP4, as the low or the high format.
        if plan.hybrid_high is not None:
            return (
                "CUDA NVFP4 does not implement the per-step GEMM schedule; "
                "disable --use_hybrid_gemm_schedule or use ROCm with AITER MXFP4"
            )
        return None


@register("int8", "torchao")
class TorchaoInt8Adapter(_TorchaoAdapter):
    """Per-row dynamic INT8 through TorchAO, on CUDA."""

    label = "INT8"
    storage_semantics = "torchao_w8a8_dynamic_per_row_symmetric"
    parameter_semantics = "torchao_int8_tensor_subclass"
    # Under torch.compile the GEMM lowers to torch._int_mm, which needs at least 16 rows.
    needs_long_sequences = True
    # The quantization overhead of a smaller layer is more than the GEMM saves.
    min_layer_size = 512

    @staticmethod
    def build_quant_config():
        from torchao.quantization.granularity import PerRow
        from torchao.quantization.quant_api import Int8DynamicActivationInt8WeightConfig
        from torchao.quantization.quant_primitives import MappingType

        return Int8DynamicActivationInt8WeightConfig(
            granularity=PerRow(),
            act_mapping_type=MappingType.SYMMETRIC,
            set_inductor_config=False,
        )

    @classmethod
    def probe(cls) -> Capability:
        if probes.on_cuda():
            available = probes.probe_torchao_config(cls.label, cls.build_quant_config)
        else:
            available = (False, "TorchAO INT8 is supported only on CUDA")
        return Capability.probed(
            available,
            streams=lambda: probes.probe_diffusers_config(cls.build_stream_config),
            fsdp=lambda: probes.probe_torchao_int8_fsdp(cls.build_quant_config),
        )

    def accepts(self, linear) -> bool:
        return min(linear.out_features, linear.in_features) >= self.min_layer_size
