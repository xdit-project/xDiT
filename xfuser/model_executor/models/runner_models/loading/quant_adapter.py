"""The interface of a GEMM quantization backend, and the registry of the backends.

A backend stores one format with one implementation. ("fp8", "aiter") is block-128 FP8 through
AITER, and ("fp8", "torchao") is dynamic FP8 through TorchAO. The pair identifies the backend.

The loader knows a backend only through ``QuantAdapter``. It reads the declared properties, asks
``unsupported_reason``, and calls ``quantize_linear``. Only the adapter classes in
``backend_adapters`` know which format they store, so a new format or a new implementation is
one more registered class.
"""

from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Tuple, Type

from xfuser.model_executor.quant.targets import is_under, paths_overlap
from .contracts import UnsupportedLoadContract

_Probe = Callable[[], Tuple[bool, Optional[str]]]


@dataclass(frozen=True)
class Capability:
    """What one backend can do on this machine, with the reason for each thing that it cannot do."""

    available: bool = False
    reason: Optional[str] = None
    # Diffusers can quantize each weight of a transformer during the load.
    streams: bool = False
    streams_reason: Optional[str] = None
    # Transformers can quantize each weight of a text encoder during the load.
    te_streams: bool = False
    te_streams_reason: Optional[str] = None
    # FSDP2 can shard the parameters that the backend stores.
    fsdp_safe: bool = False
    fsdp_reason: Optional[str] = None

    @classmethod
    def probed(
        cls,
        available: Tuple[bool, Optional[str]],
        *,
        streams: Optional[_Probe] = None,
        te_streams: Optional[_Probe] = None,
        fsdp: Optional[_Probe] = None,
    ) -> "Capability":
        """Make the record of one backend.

        ``streams``, ``te_streams`` and ``fsdp`` run only when the backend is available. Without
        a probe, the backend does not have that ability.
        """
        ok, reason = available
        if not ok:
            return cls(reason=reason, streams_reason=reason, te_streams_reason=reason, fsdp_reason=reason)

        def ask(probe: Optional[_Probe], default: str) -> Tuple[bool, Optional[str]]:
            if probe is None:
                return False, default
            result, result_reason = probe()
            return bool(result), result_reason

        streams_ok, streams_reason = ask(streams, "this backend has no quantize-on-load for a transformer")
        te_ok, te_reason = ask(te_streams, "this backend has no quantize-on-load for a text encoder")
        fsdp_ok, fsdp_reason = ask(fsdp, "this backend does not support FSDP2")
        return cls(
            available=True,
            reason=reason,
            streams=streams_ok,
            streams_reason=streams_reason,
            te_streams=te_ok,
            te_streams_reason=te_reason,
            fsdp_safe=fsdp_ok,
            fsdp_reason=fsdp_reason,
        )


# The adapter class of each (format, implementation) pair. The order in which the implementations
# of one format register is the order of preference between them.
REGISTRY: dict[Tuple[str, str], Type["QuantAdapter"]] = {}


def register(format_name: str, impl: str):
    """Register the adapter class that stores ``format_name`` with ``impl``."""

    def decorate(cls):
        cls.format_name = format_name
        cls.impl = impl
        REGISTRY[(format_name, impl)] = cls
        return cls

    return decorate


def _registry() -> Mapping[Tuple[str, str], Type["QuantAdapter"]]:
    # The adapter classes register when their module loads.
    from . import backend_adapters  # noqa: F401

    return REGISTRY


def implementations(format_name: str) -> Tuple[str, ...]:
    """The implementations of a format, in order of preference."""
    return tuple(impl for name, impl in _registry() if name == format_name)


def adapter_class(format_name: str, impl: str) -> Optional[Type["QuantAdapter"]]:
    return _registry().get((format_name, impl))


def text_encoder_formats() -> Tuple[str, ...]:
    """The formats that some backend can place in a text encoder."""
    return tuple(dict.fromkeys(name for (name, _), cls in _registry().items() if cls.places_text_encoder))


class Capabilities:
    """The capability of each backend on this machine. A backend is probed on first use."""

    def __init__(self, records: Optional[Mapping[Tuple[str, str], Capability]] = None) -> None:
        self._records = dict(records or {})

    def of(self, format_name: str, impl: str) -> Capability:
        key = (format_name, impl)
        if key not in self._records:
            cls = adapter_class(format_name, impl)
            self._records[key] = (
                cls.probe() if cls is not None else Capability(reason=f"no {impl} implementation of {format_name}")
            )
        return self._records[key]


class TargetMappingUnavailable(RuntimeError):
    """A quantize-on-load configuration cannot express the targets of this component."""


class QuantAdapter:
    """One format stored by one implementation. Subclasses register with ``register``."""

    format_name = ""
    impl = ""

    # The fields of the load log line.
    storage_semantics = ""
    parameter_semantics = "tensor_subclass_parameter"
    auxiliary_state_semantics = "backend_managed"
    trainability = "inference_only"
    serialization = "torchao_version_dependent"

    # Convert while the pipeline is on the host, before it moves to the device.
    converts_before_device_move = False
    # With CPU offload, move each converted layer to the CPU immediately.
    evicts_under_offload = False
    # With CPU offload, a quantize-on-load leaves each weight on the host.
    loads_to_host_under_offload = False
    # The converted layers hold tensor-subclass weights, which must be on their final device.
    # The conversion moves the layer and then its parent module to the device.
    moves_module_to_device = False
    # A component built on the meta device already has the parameter layout that this backend
    # stores, so a broadcast fill or a block fill can quantize during the load.
    meta_layout_matches_storage = False
    # This backend can quantize a text encoder.
    places_text_encoder = False
    # The GEMM kernel needs more rows than a sequence divided by sequence parallelism can have.
    needs_long_sequences = False
    # The reason that the backend cannot use a materialization other than an eager load, or None.
    eager_only_reason: Optional[str] = None

    def __init__(self, capability: Capability) -> None:
        self.capability = capability

    @classmethod
    def for_run(cls, capability: Capability, *, under_fsdp2: bool) -> "QuantAdapter":
        """The adapter of one run. ``under_fsdp2`` is set when FSDP2 shards the parameters that it stores."""
        return cls(capability)

    @classmethod
    def probe(cls) -> Capability:
        """Probe the packages and the hardware that this backend needs."""
        raise NotImplementedError

    def unsupported_reason(self, config, plan) -> Optional[str]:
        """The reason that this backend cannot run with this configuration and plan, or None."""
        return None

    def accepts(self, linear) -> bool:
        """Whether this backend quantizes a linear layer of this shape."""
        return True

    def quantize_linear(self, linear, *, device):
        """Return the quantized replacement of ``linear``. The call can change ``linear``."""
        raise NotImplementedError

    def apply_meta_layout(self, module, targets) -> None:
        """Give the linear layers below ``targets`` of a meta module the layout that this backend stores.

        A backend implements this only when it sets ``meta_layout_matches_storage``.
        """
        raise NotImplementedError(f"{self.impl} {self.format_name} has no meta layout")

    def stream_names(self, roots, *, leaf_format, whole, model_factory):
        """The module names for a quantize-on-load configuration, and the paths that it quantizes.

        ``roots`` are the declared targets relative to the component. ``leaf_format`` gives the
        format of a module name, or None. ``whole`` is set when each linear layer below the roots
        takes this format. ``model_factory`` builds the component on the meta device.
        """
        raise TargetMappingUnavailable(self.capability.streams_reason or "quantize-on-load is unavailable")

    def transformer_stream_config(self, names):
        """The Diffusers quantization configuration for the names from ``stream_names``."""
        raise TargetMappingUnavailable(self.capability.streams_reason or "quantize-on-load is unavailable")

    def text_encoder_stream_config(self, names):
        """The Transformers quantization configuration for the names from ``stream_names``."""
        raise TargetMappingUnavailable(self.capability.te_streams_reason or "quantize-on-load is unavailable")


def validate_fsdp_placement(adapter, *, required: bool) -> None:
    """Refuse a backend whose stored parameters FSDP2 cannot shard, when FSDP2 wraps them."""
    capability = adapter.capability
    if not required or capability.fsdp_safe:
        return
    suffix = f": {capability.fsdp_reason}" if capability.fsdp_reason else ""
    raise UnsupportedLoadContract(
        f"{adapter.parameter_semantics} stored by {adapter.impl} {adapter.format_name} "
        f"cannot be placed under FSDP2{suffix}"
    )


@dataclass(frozen=True)
class QuantLoadDescriptor:
    """How the load quantizes one component, for the log and for the ledger."""

    requested_format: str
    selected_backend: str
    storage_semantics: str
    materialization_mode: str
    parameter_semantics: str
    auxiliary_state_semantics: str
    trainability: str
    serialization: str
    fallback_reason: Optional[str] = None
    component_name: str = "transformer"

    def log_message(self) -> str:
        message = (
            f"{self.component_name} quantization: "
            f"requested={self.requested_format}, "
            f"backend={self.selected_backend}, "
            f"storage={self.storage_semantics}, "
            f"materialization={self.materialization_mode}, "
            f"parameters={self.parameter_semantics}, "
            f"auxiliary={self.auxiliary_state_semantics}, "
            f"trainability={self.trainability}, "
            f"serialization={self.serialization}"
        )
        if self.fallback_reason:
            message += f"; fallback={self.fallback_reason}"
        return message


@dataclass(frozen=True)
class PreparedQuantLoad:
    """The descriptor of a load, and its quantize-on-load configuration when it has one."""

    descriptor: QuantLoadDescriptor
    quantization_config: Optional[object] = None
    # The component-relative paths that the configuration quantizes during the load.
    streamed_targets: Tuple[str, ...] = ()


def descriptor_for(adapter, component_name, mode, fallback=None) -> QuantLoadDescriptor:
    return QuantLoadDescriptor(
        requested_format=adapter.format_name,
        selected_backend=adapter.impl,
        storage_semantics=adapter.storage_semantics,
        materialization_mode=mode,
        parameter_semantics=adapter.parameter_semantics,
        auxiliary_state_semantics=adapter.auxiliary_state_semantics,
        trainability=adapter.trainability,
        serialization=adapter.serialization,
        fallback_reason=fallback,
        component_name=component_name,
    )


def _prepare_stream(adapter, component_name, config_factory, *, roots, leaf_format, whole, model_factory):
    names, streamed = adapter.stream_names(
        roots,
        leaf_format=leaf_format,
        whole=whole,
        model_factory=model_factory,
    )
    return PreparedQuantLoad(
        descriptor=descriptor_for(adapter, component_name, "streaming"),
        quantization_config=config_factory(names),
        streamed_targets=tuple(streamed),
    )


def prepare_native_load(
    adapter,
    *,
    component_name,
    roots,
    leaf_format,
    whole,
    stream_quant,
    model_factory=None,
    hybrid=False,
) -> PreparedQuantLoad:
    """Plan a quantize-on-load of a transformer, or give the reason that the load converts later."""
    roots = tuple(roots)
    if not stream_quant:
        fallback = "streaming disabled by the runner"
    elif not roots:
        fallback = f"{component_name} has no {adapter.format_name.upper()} targets"
    elif hybrid:
        fallback = "a per-step GEMM schedule builds two layers from each full-precision weight"
    elif not adapter.capability.streams:
        fallback = adapter.capability.streams_reason or "quantize-on-load is unavailable"
    else:
        try:
            return _prepare_stream(
                adapter,
                component_name,
                adapter.transformer_stream_config,
                roots=roots,
                leaf_format=leaf_format,
                whole=whole,
                model_factory=model_factory,
            )
        except TargetMappingUnavailable as exc:
            fallback = str(exc)
    return PreparedQuantLoad(descriptor=descriptor_for(adapter, component_name, "post_load", fallback))


def prepare_text_encoder_load(
    adapter,
    *,
    component_name,
    roots,
    leaf_format,
    whole,
    model_factory=None,
    stream_quant=True,
    supports_post_load=True,
) -> PreparedQuantLoad:
    """Plan a quantize-on-load of a text encoder, or give the reason that the load converts later.

    ``supports_post_load`` is not set for a materialization that cannot convert after the load.
    Then a load that cannot quantize during the load is an error.
    """
    roots = tuple(roots)
    label = adapter.format_name.upper()
    if not roots:
        fallback = f"{component_name} has no {label} targets"
    elif not stream_quant:
        fallback = "streaming disabled by the runner"
    elif not adapter.capability.te_streams:
        fallback = adapter.capability.te_streams_reason or "text-encoder quantize-on-load is unavailable"
    else:
        try:
            return _prepare_stream(
                adapter,
                component_name,
                adapter.text_encoder_stream_config,
                roots=roots,
                leaf_format=leaf_format,
                whole=whole,
                model_factory=model_factory,
            )
        except TargetMappingUnavailable as exc:
            fallback = str(exc)
        except Exception as exc:
            fallback = f"text-encoder framework config unavailable: {type(exc).__name__}: {exc}"

    if roots and not supports_post_load:
        raise RuntimeError(f"{component_name} {label} cannot fall back before allocation: {fallback}")
    return PreparedQuantLoad(descriptor=descriptor_for(adapter, component_name, "post_load", fallback))


def describe_blockwise_load(adapter, *, component_name, targets, wrap_attrs) -> QuantLoadDescriptor:
    """Describe a load that fills a component block by block and quantizes each block."""
    targets = tuple(targets)
    wrap_attrs = tuple(wrap_attrs)
    if not targets:
        return descriptor_for(
            adapter,
            component_name,
            "post_load",
            f"{component_name} has no {adapter.format_name.upper()} targets",
        )
    if not any(paths_overlap(target, attr) for target in targets for attr in wrap_attrs):
        return descriptor_for(
            adapter,
            component_name,
            "post_load",
            "quantization targets do not align with streamed transformer blocks",
        )
    return descriptor_for(adapter, component_name, "blockwise")


@dataclass(frozen=True)
class EagerBlockwisePlan:
    enabled: bool
    reason: Optional[str] = None


def plan_eager_blockwise_fallback(
    *,
    prepared,
    targets,
    wrap_attrs,
    world_size: int,
    standard_loader: bool,
    offload_requested: bool,
    eager_only_reason: Optional[str] = None,
) -> EagerBlockwisePlan:
    """Decide whether an eager load that converts after the load can fill its blocks locally.

    ``eager_only_reason`` is set when a backend of the component cannot convert during a fill.
    """
    if prepared.descriptor.materialization_mode != "post_load":
        return EagerBlockwisePlan(False, "native loading already owns materialization")
    if eager_only_reason:
        return EagerBlockwisePlan(False, eager_only_reason)
    if world_size != 1:
        return EagerBlockwisePlan(False, "local blockwise loading requires one rank")
    if not standard_loader:
        return EagerBlockwisePlan(False, "loader does not expose the standard checkpoint seam")
    if offload_requested:
        return EagerBlockwisePlan(False, "local blockwise loading does not support offload")
    targets = tuple(targets)
    wrap_attrs = tuple(wrap_attrs)
    if not targets or not wrap_attrs:
        return EagerBlockwisePlan(False, "quantization targets or wrap attributes are empty")
    if not all(any(is_under(target, attr) for attr in wrap_attrs) for target in targets):
        return EagerBlockwisePlan(
            False,
            "quantization targets are not fully owned by streamed transformer blocks",
        )
    return EagerBlockwisePlan(True)
