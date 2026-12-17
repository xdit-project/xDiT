"""The backends that a run quantizes with, and the walk that converts the linear layers of a module.

The run names formats, and the plan gives each module a format. ``QuantizationBackends`` selects
the implementation that stores each format on this machine, checks that the run can use it, and
converts modules. ``ModelLoader`` owns one instance for the run, so each part of the load gets
the same adapters.

The selection probes the machine only for the backends that the run asks about.
"""

from typing import Optional

from xfuser.model_executor.quant.targets import is_under, relative_to
from .contracts import UnsupportedLoadContract
from .quant_adapter import Capabilities, adapter_class, implementations, validate_fsdp_placement


class QuantizationBackends:
    """The adapters of one run, selected on first use and then kept."""

    def __init__(self, loader, capabilities: Optional[Capabilities] = None) -> None:
        self.loader = loader
        self.model = loader.model
        self.capabilities = capabilities or Capabilities()
        self._adapters = {}

    @property
    def plan(self):
        return self.loader.quantization_plan.gemm_plan

    def preflight(self) -> None:
        """Select and check each backend that the run needs, before the load allocates weights."""
        plan = self.plan
        if plan is None:
            return
        config = self.model.config
        eager = not (
            getattr(config, "fully_shard_degree", 1) > 1
            or getattr(config, "memory_efficient_sharding", False)
            or getattr(config, "memory_efficient_replicated_load", False)
        )
        for format_name in plan.formats:
            adapter = self.adapter_for(format_name)
            if adapter.eager_only_reason and not eager:
                raise UnsupportedLoadContract(adapter.eager_only_reason)
            reason = adapter.unsupported_reason(config, plan)
            if reason:
                raise UnsupportedLoadContract(reason)

    def implementations_for(self, format_name: str) -> tuple:
        """The implementations of a format that the model allows, in order of preference."""
        capabilities = getattr(self.model, "capabilities", None)
        allowed = (getattr(capabilities, "gemm_implementations", None) or {}).get(format_name)
        return tuple(impl for impl in implementations(format_name) if allowed is None or impl in allowed)

    def impl_for(self, format_name: str) -> Optional[str]:
        """The implementation that stores a format on this machine, or None when there is none."""
        for impl in self.implementations_for(format_name):
            if self.capabilities.of(format_name, impl).available:
                return impl
        return None

    def why_not(self, format_name: str) -> str:
        """The reason that each implementation of a format cannot store it here."""
        known = implementations(format_name)
        if not known:
            return f"{format_name} is not a GEMM format that this build knows"
        allowed = self.implementations_for(format_name)
        reasons = []
        for impl in known:
            if impl in allowed:
                reasons.append(f"{impl}: {self.capabilities.of(format_name, impl).reason or 'unavailable'}")
            else:
                reasons.append(f"{impl}: {type(self.model).__name__} does not declare this implementation")
        return "; ".join(reasons)

    def adapter_class_for(self, format_name: str):
        """The adapter class that stores a format on this machine, or None when there is none."""
        impl = self.impl_for(format_name)
        return None if impl is None else adapter_class(format_name, impl)

    def adapter_for(self, format_name: Optional[str]):
        """The adapter that stores a format on this machine. Refuses a format that nothing can store."""
        if format_name in (None, "none"):
            return None
        if format_name not in self._adapters:
            self._adapters[format_name] = self._select(format_name)
        return self._adapters[format_name]

    def _select(self, format_name: str):
        impl = self.impl_for(format_name)
        if impl is None:
            raise UnsupportedLoadContract(
                f"this run asked for {format_name}, which nothing here can store: {self.why_not(format_name)}"
            )
        under_fsdp2 = self.places_under_fsdp2(format_name)
        capability = self.capabilities.of(format_name, impl)
        adapter = adapter_class(format_name, impl).for_run(capability, under_fsdp2=under_fsdp2)
        validate_fsdp_placement(adapter, required=under_fsdp2)
        return adapter

    def _fsdp_target_paths(self) -> set:
        """Each pipeline path that FSDP wraps. Empty when the run does not shard."""
        if self.model.config.fully_shard_degree <= 1:
            return set()
        return {
            f"{component_name}.{wrap_attr}"
            for component_name, strategy in (self.model.settings.fsdp_strategy or {}).items()
            for wrap_attr in strategy.get("wrap_attrs", ())
        }

    def places_under_fsdp2(self, format_name: str) -> bool:
        """Whether a module that FSDP2 wraps will hold parameters of this format."""
        plan = self.plan
        if plan is None:
            return False
        return any(format_name in plan.formats_under(path) for path in self._fsdp_target_paths())

    def transformer_adapter(self, component_name: str):
        """The adapter of the first format that a component takes, and the targets of the component.

        The targets are relative to the component. A component with two formats names the low
        format first.
        """
        plan = self.plan
        if plan is None:
            return None, ()
        formats = plan.formats_under(component_name)
        if not formats:
            return None, ()
        return self.adapter_for(formats[0]), relative_to(component_name, plan.roots())

    def quantize(
        self,
        module,
        path: str,
        *,
        device,
        offload: bool = False,
        before_device_move: Optional[bool] = None,
        skip_recorded: bool = True,
    ) -> dict:
        """Quantize the linear layers below ``module`` to the formats that the plan gives them.

        ``path`` is the pipeline path of ``module``: the plan and the ledger use pipeline paths.
        ``offload`` is set when the run uses CPU offload.
        ``before_device_move`` selects the backends that convert on that side of the device move.
        None selects all backends.
        ``skip_recorded`` leaves the paths that the ledger records as quantized during the load.
        Returns the number of converted layers for each format.
        """
        from xfuser.core.utils.runner_utils import move_module_to_device
        from xfuser.model_executor.layers.hybrid_linear import xFuserHybridLinear
        from xfuser.model_executor.quant.linear_conversion import replace_linears, shared_linear

        plan = self.plan
        counts = {}
        if plan is None or not plan.quantizes:
            return counts
        recorded = self.loader.quantization_ledger.already_quantized() if skip_recorded else ()
        moves_module = False

        def convert(linear, fqn):
            nonlocal moves_module
            leaf_path = f"{path}.{fqn}"
            format_name = plan.format_for(leaf_path)
            if format_name is None or any(is_under(leaf_path, owner) for owner in recorded):
                return None
            adapter = self.adapter_for(format_name)
            if before_device_move is not None and adapter.converts_before_device_move != before_device_move:
                return None
            if not adapter.accepts(linear):
                return None

            companion = None
            if format_name == plan.low and plan.hybrid_high is not None:
                companion = self.adapter_for(plan.hybrid_high)
                if not companion.accepts(linear):
                    companion = None
            # The per-step schedule needs two layers from the one full-precision weight.
            twin = shared_linear(linear) if companion is not None else None
            layer = adapter.quantize_linear(linear, device=device)
            if companion is not None:
                layer = xFuserHybridLinear(
                    high_precision_linear=companion.quantize_linear(twin, device=device),
                    low_precision_linear=layer,
                )
            # A per-step pair is one module, so the needs of both of its backends apply to it.
            backends = (adapter,) if companion is None else (adapter, companion)
            if offload and any(backend.evicts_under_offload for backend in backends):
                layer.to("cpu")
            moves_module = moves_module or any(backend.moves_module_to_device for backend in backends)
            counts[format_name] = counts.get(format_name, 0) + 1
            return layer

        replace_linears(module, convert)
        if moves_module:
            move_module_to_device(module, device)
        return counts
