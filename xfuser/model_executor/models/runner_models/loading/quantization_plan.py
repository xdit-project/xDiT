"""The GEMM quantization plan of one model run."""

import functools
from dataclasses import replace
from typing import Optional

from xfuser.config.gemm import GemmQuantizationSpec
from xfuser.core.utils.runner_utils import log
from xfuser.model_executor.quant.targets import Select, is_under, resolve
from .quant_adapter import adapter_class, implementations, text_encoder_formats


def _csv(raw) -> tuple:
    if raw is None or not str(raw).strip():
        return ()
    return tuple(part.strip() for part in str(raw).split(",") if part.strip())


def _absolute_prefixes(prefixes, targets, high_roots) -> tuple:
    """Change the prefix patterns of a GEMM config into pipeline paths.

    A pattern is relative to each transformer target that the run does not hold high as a
    whole, such as ``3.`` for block 3 of ``transformer.blocks``. ``high_roots`` are the paths
    that the run holds high. A pattern that is already a path below a declared target stays as
    it is.
    """
    declared = [root for select in targets.components.values() for root in select.roots]
    low_roots = [root for root in targets.transformer.roots if not any(is_under(root, held) for held in high_roots)]
    found = []
    for prefix in prefixes:
        path = prefix.strip(".")
        if not path:
            continue
        if any(is_under(path, root) for root in declared):
            found.append(path)
        else:
            found.extend(f"{root}.{path}" for root in low_roots)
    return tuple(found)


def with_config_overrides(targets, config):
    """Apply the high-precision settings of the run to the targets of the model.

    The settings come from the ``--gemm_config`` file. They add to ``keep_high``.
    ``gemm_high_precision_targets: none`` first removes the entries of the model.
    The deprecated override options replace the block entries or the suffixes of the model.
    """
    declared = [root for select in targets.components.values() for root in select.roots]
    keep = targets.keep_high
    if getattr(config, "gemm_high_precision_targets", "model") == "none":
        keep = Select()
    roots, suffixes = keep.roots, keep.suffixes

    modules = _csv(getattr(config, "gemm_high_precision_module_patterns", None))
    unknown = sorted(set(modules) - set(declared))
    if unknown:
        raise ValueError(f"GEMM high-precision modules must exactly match declared model targets; unknown: {unknown}")
    prefixes = _csv(getattr(config, "gemm_high_precision_prefix_patterns", None))
    if getattr(config, "_gemm_prefix_patterns_replace", False):
        roots = tuple(root for root in roots if root in declared)
    added_suffixes = tuple(
        suffix.strip(".") for suffix in _csv(getattr(config, "gemm_high_precision_suffix_patterns", None))
    )
    if getattr(config, "_gemm_suffix_patterns_replace", False):
        suffixes = ()

    roots = roots + modules
    keep = Select(roots=roots + _absolute_prefixes(prefixes, targets, roots), suffixes=suffixes + added_suffixes)
    if keep == targets.keep_high:
        return targets
    return replace(targets, keep_high=keep)


class QuantizationPlan:
    """The plan that binds the targets of a model to the formats of a run.

    ``ModelLoader`` owns one instance. The plan is made one time, on first use: each load route
    must get the same answer, and a runner changes its targets only in ``_customize_settings``,
    before the loader exists.
    """

    def __init__(self, model, loader=None) -> None:
        self.model = model
        self.loader = loader

    @functools.cached_property
    def gemm_plan(self):
        """The plan of this run, or None for a model that declares no targets."""
        targets = getattr(self.model.settings, "gemm_targets", None)
        if targets is None:
            return None
        config = self.model.config
        spec = getattr(config, "gemm_quantization_spec", None) or GemmQuantizationSpec()
        enable = ["transformer"]
        if getattr(config, "quantize_text_encoder", False):
            enable.append("text_encoder")
        return resolve(
            with_config_overrides(targets, config),
            spec,
            enable=tuple(enable),
            # The text-encoder loaders place only some formats. The plan pins the encoder to one
            # of them, so that each load route gives the encoder the same format.
            component_formats={"text_encoder": text_encoder_formats()},
            short_sequence_formats=self._short_sequence_formats(targets, spec),
            hybrid=bool(getattr(config, "use_hybrid_gemm_schedule", False)),
        )

    def _short_sequence_formats(self, targets, spec) -> tuple:
        """The formats of the run whose implementation cannot quantize a short-sequence target."""
        config = self.model.config
        sp_world_size = (getattr(config, "ulysses_degree", 1) or 1) * (getattr(config, "ring_degree", 1) or 1)
        if sp_world_size <= 1 or not targets.short_sequence or not spec.enabled:
            return ()
        backends = getattr(self.loader, "backends", None)

        def needs_long_sequences(format_name) -> bool:
            if backends is not None:
                selected = backends.adapter_class_for(format_name)
                return selected is not None and selected.needs_long_sequences
            # Without a selection, a format is unsafe if one of its implementations is.
            return any(adapter_class(format_name, impl).needs_long_sequences for impl in implementations(format_name))

        return tuple(name for name in spec.formats if needs_long_sequences(name))

    def component_format(self, component_name: str) -> Optional[str]:
        """The first format that the targets of one pipeline component take, or None."""
        plan = self.gemm_plan
        formats = plan.formats_under(component_name) if plan is not None else ()
        return formats[0] if formats else None

    def log_gemm_plan(self) -> None:
        """Log the format that each declared target takes."""
        plan = self.gemm_plan
        if plan is None or not plan.quantizes:
            return

        # The high-precision entries of a component that this run does not quantize have no effect.
        held = tuple(root for root in plan.keep_high.roots if any(is_under(root, target) for target in plan.roots()))
        if plan.high is not None and (held or plan.keep_high.suffixes or plan.hybrid):
            log(f"GEMM high-precision tier: format={plan.high}, modules={held}, suffixes={plan.keep_high.suffixes}")
        for kind in plan.targeted:
            pin = plan.pinned.get(kind)
            for root in plan.roots(kind):
                formats = plan.formats_under(root)
                if pin is not None:
                    detail = f"{pin.upper()} (the {kind} loader cannot place the format that the run gives it)"
                elif len(formats) == 1:
                    detail = formats[0].upper()
                elif plan.hybrid:
                    detail = f"{plan.high.upper()} endpoints / {plan.low.upper()} middle"
                    if plan.keep_high.suffixes or any(is_under(entry, root) for entry in held):
                        detail += f"; selected high-tier layers -> {plan.high.upper()}"
                else:
                    detail = f"{plan.low.upper()}; selected high-tier layers -> {plan.high.upper()}"
                log(f"GEMM quantization: {root} -> {detail}")
