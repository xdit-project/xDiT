"""Deciding how each text encoder is quantized and materialized.

``plan_text_encoders`` answers one question per encoder the runner declares targets for: is it
quantized on the way in from disk, streamed by the framework's own quantizer, or converted
after it lands. The answer follows from the materialization the run asked for, which is why the
decision sits beside the loader that made it.

It returns ``(pipe_component_kwargs, te_quant_config)``. On a meta path the kwargs carry meta
modules for the pipeline's ``from_pretrained`` to adopt instead of loading those components, and
the config is None: the meta module, quantized where targeted and bf16 otherwise, is filled by
the sharded or broadcast load and then wrapped. The transformer is unaffected either way and keeps
its own route.
"""

from xfuser.core.utils.runner_utils import log
from xfuser.model_executor.quant.targets import relative_to
from .blockwise_ownership import record_blockwise_ownership
from .quant_adapter import prepare_text_encoder_load


def _declared_components(model):
    """The pipeline components that have declared text-encoder targets, in declaration order."""

    targets = model.settings.gemm_targets
    entries = targets.text_encoder.roots if targets is not None else ()
    return tuple(dict.fromkeys(entry.partition(".")[0] for entry in entries))


def plan_text_encoders(loader, existing_quantization_config=None):
    """Plan every declared text encoder, returning pipeline kwargs and a quantization config.

    Each encoder takes the format that the plan gives its targets. The framework-level config
    is assembled last and only if some encoder needs one, because constructing it registers the
    Transformers quantizer process-globally and the meta paths have no use for that.
    """
    model = loader.model
    ledger = loader.quantization_ledger
    plan = loader.quantization_plan.gemm_plan
    replicated_meta = loader.replicated_broadcast_load()
    fsdp_meta = False if replicated_meta else loader.fsdp_meta_load()

    component_configs = {}

    for component_name in _declared_components(model):
        # Empty when the run does not quantize the text encoder.
        targets = relative_to(component_name, plan.roots("text_encoder")) if plan is not None else ()
        if not targets:
            continue
        encoder_format = loader.quantization_plan.component_format(component_name)
        adapter = loader.backends.adapter_for(encoder_format)
        if adapter is None:
            continue
        # A blockwise-filled encoder is quantized per block on the way in from disk, before
        # FSDP wraps that block, so it needs neither a streaming config nor a post-load walk.
        # That is what lets a tensor-subclass backend quantize a text encoder on the FSDP meta
        # path at all: the objection below is to converting a layout after wrapping, which this
        # never does.
        if fsdp_meta and loader.will_fill_blockwise(component_name):
            wrap_attrs = tuple(model.settings.fsdp_strategy.get(component_name, {}).get("wrap_attrs", ()))
            record_blockwise_ownership(ledger, adapter, component_name, targets, wrap_attrs)
            continue

        def pipeline_path(name, component_name=component_name):
            return f"{component_name}.{name}" if name else component_name

        prepared = prepare_text_encoder_load(
            adapter,
            component_name=component_name,
            roots=targets,
            leaf_format=lambda name: plan.format_for(pipeline_path(name)),
            whole=all(plan.whole_format(pipeline_path(target)) == encoder_format for target in targets),
            # A meta component has only the layout of a backend that packs in place. A backend
            # that stores a tensor subclass converts after the broadcast, which the
            # memory-efficient FSDP path refuses.
            stream_quant=not (replicated_meta or fsdp_meta) or adapter.meta_layout_matches_storage,
            supports_post_load=not fsdp_meta,
            model_factory=lambda name=component_name: loader.build_meta_component(name, storage_layout=False),
        )
        log(prepared.descriptor.log_message())
        ledger.describe(component_name, format_name=encoder_format)
        if prepared.descriptor.materialization_mode == "streaming":
            ledger.record_streamed(component_name, prepared.streamed_targets, format_name=encoder_format)
        if prepared.quantization_config is not None:
            component_configs[component_name] = prepared.quantization_config

    model._text_encoder_quantization_configs = dict(component_configs)

    pipeline_config = existing_quantization_config
    if component_configs:
        from .text_encoder_adapter import TextEncoderFrameworkAdapter

        pipeline_config = TextEncoderFrameworkAdapter().pipeline_quantization_config(
            component_configs, existing=existing_quantization_config
        )

    if replicated_meta:
        return loader.meta_te_kwargs_replicated(pipeline_config)
    if fsdp_meta:
        meta_kwargs = loader.meta_te_kwargs()
        if meta_kwargs is not None:
            return meta_kwargs
    return {}, pipeline_config
