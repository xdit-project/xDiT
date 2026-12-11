"""Routing a transformer's weights onto the device.

One entry point, ``load_transformer``, which picks between the meta paths this package
implements and an ordinary ``from_pretrained``, and prepares whatever quantization the chosen
route needs. A runner asks for a transformer and gets one, knowing nothing about how the
weights arrive.

The order of the checks matters. A sharded or replicated meta build wins over native
quantize-on-load, because those paths quantize per block during the fill and a native
quantization config would ask ``from_pretrained`` to do it again. Below them sits the local
blockwise fallback, for a single-rank load whose checkpoint the standard loader cannot stream.
"""

from contextlib import ExitStack

import torch

from xfuser.core.distributed.parallel_state import get_world_group
from xfuser.core.utils.runner_utils import log
from .blockwise_ownership import record_blockwise_ownership
from .checkpoint import CheckpointManifest, CheckpointRequest
from .contracts import UnsupportedLoadContract, uses_pipeline_stage_meta
from .quant_adapter import prepare_native_load


def build_transformer_structure(wrapper_cls, request: CheckpointRequest, init_kwargs):
    """Build only meta tensors so FP8 target prefixes can be mapped safely."""

    from accelerate import init_empty_weights

    config = wrapper_cls.load_config(request.model_name_or_path, **request.config_kwargs())
    with ExitStack() as stack:
        try:
            stack.enter_context(init_empty_weights(include_buffers=True))
        except TypeError as exc:
            raise RuntimeError(
                "accelerate.init_empty_weights(include_buffers=True) is required for bounded structure inspection"
            ) from exc
        return wrapper_cls.from_config(config, **(init_kwargs or {}))


def native_quantization_device_map(model, adapter):
    """Choose where a quantize-on-load leaves each weight after the conversion.

    The conversion runs on the local accelerator. With CPU offload, a backend that can leave each
    converted weight on the host gets the CPU as the final placement, so the accelerator holds one
    layer at a time while the pipeline loads. The other backends keep their weights on the
    accelerator.
    """

    cpu_offload = any(
        getattr(model.config, flag, False)
        for flag in (
            "enable_model_cpu_offload",
            "enable_sequential_cpu_offload",
            "enable_group_cpu_offload",
        )
    )
    if cpu_offload and adapter.loads_to_host_under_offload:
        return {"": "cpu"}
    return {"": get_world_group().local_rank}


def _resolve_request(loader, subfolder, checkpoint_request):
    request = checkpoint_request or loader.checkpoint_request(subfolder or "transformer")
    if subfolder is not None and request.subfolder != subfolder:
        return request.with_subfolder(subfolder)
    if request.subfolder is None:
        return request.with_subfolder("transformer")
    return request


def _pipeline_path(component_name, name):
    return f"{component_name}.{name}" if name else component_name


def _prepare_native_load(loader, adapter, component_name, targets, stream_quant, model_factory):
    """Plan the quantize-on-load of an ordinary ``from_pretrained``, when the backend has one."""

    plan = loader.quantization_plan.gemm_plan
    return prepare_native_load(
        adapter,
        component_name=component_name,
        roots=targets,
        leaf_format=lambda name: plan.format_for(_pipeline_path(component_name, name)),
        whole=all(
            plan.whole_format(_pipeline_path(component_name, target)) == adapter.format_name for target in targets
        ),
        stream_quant=stream_quant,
        model_factory=model_factory,
        # A per-step schedule makes two layers from each weight of the low format.
        hybrid=plan.hybrid_high is not None and adapter.format_name == plan.low,
    )


def _record_blockwise(loader, adapter, component_name, targets, wrap_attrs):
    """Record that a block fill quantizes this component during the load."""

    record_blockwise_ownership(
        loader.quantization_ledger,
        adapter,
        component_name,
        targets,
        wrap_attrs,
        formats=loader.quantization_plan.gemm_plan.formats_under(component_name),
    )


def _record_native_quantization(ledger, adapter, component_name, prepared):
    """Record what the quantize-on-load converts, so that the later conversion leaves it."""

    log(prepared.descriptor.log_message())
    ledger.describe(component_name, format_name=adapter.format_name)
    if prepared.quantization_config is not None:
        ledger.record_streamed(component_name, prepared.streamed_targets, format_name=adapter.format_name)


def load_transformer(
    loader,
    wrapper_cls,
    subfolder: str | None = None,
    init_kwargs: dict | None = None,
    stream_quant: bool = True,
    checkpoint_request: CheckpointRequest | None = None,
    weight_source: CheckpointManifest | None = None,
    torch_dtype: torch.dtype = torch.bfloat16,
):
    """Load a transformer through whichever materialization the run asked for.

    The meta paths keep xDiT's own build and blockwise filler. An ordinary load is handed a
    native Diffusers quantization config only where the format's exact semantics permit it,
    which is what ``stream_quant`` gates; the meta paths ignore it, since they always convert
    targeted blocks through the backend adapter.

    ``init_kwargs`` are extra wrapper ``__init__`` args (wan's attention kwargs, for one) and
    are forwarded on every route. ``weight_source`` names a resolved manifest for a checkpoint
    whose keys the standard loader cannot map, and is only honoured on a blockwise route.
    """
    model = loader.model
    ledger = loader.quantization_ledger
    request = _resolve_request(loader, subfolder, checkpoint_request)
    component_name = request.subfolder
    adapter, targets = loader.transformer_quantization_adapter(component_name)
    targets = tuple(targets)
    strategy = model.settings.fsdp_strategy.get(component_name, {})
    wrap_attrs = tuple(strategy.get("wrap_attrs", ()))
    build_kwargs = {"weight_source": weight_source} if weight_source is not None else {}

    requested_fsdp_components = getattr(getattr(model, "config", None), "fully_shard_components", None)
    fsdp_meta = loader.fsdp_meta_load() and (
        requested_fsdp_components is None or component_name in requested_fsdp_components
    )
    replicated_meta = False if fsdp_meta else loader.replicated_broadcast_load()
    pipeline_stage_meta = uses_pipeline_stage_meta(getattr(model, "config", None))
    if fsdp_meta or replicated_meta or pipeline_stage_meta:
        if adapter is not None:
            _record_blockwise(loader, adapter, component_name, targets, wrap_attrs)
        return loader.build_meta_transformer(
            wrapper_cls,
            request,
            init_kwargs,
            torch_dtype=torch_dtype,
            **build_kwargs,
        )

    quantization_config = None
    if adapter is not None:
        prepared = _prepare_native_load(
            loader,
            adapter,
            component_name,
            targets,
            stream_quant,
            lambda: build_transformer_structure(wrapper_cls, request, init_kwargs),
        )
        local_plan = loader.plan_eager_blockwise_fallback(prepared, targets, wrap_attrs)
        if local_plan is not None and local_plan.enabled:
            _record_blockwise(loader, adapter, component_name, targets, wrap_attrs)
            component = loader.build_meta_transformer(
                wrapper_cls,
                request,
                init_kwargs,
                torch_dtype=torch_dtype,
                **build_kwargs,
            )
            loader.mark_local_blockwise(component)
            return component
        if weight_source is not None:
            reason = local_plan.reason if local_plan is not None else "local blockwise loading is unavailable"
            raise UnsupportedLoadContract(
                f"{component_name} uses a mapped checkpoint source but cannot enter local blockwise loading: {reason}"
            )
        _record_native_quantization(ledger, adapter, component_name, prepared)
        quantization_config = prepared.quantization_config

    load_kwargs = request.from_pretrained_kwargs()
    if quantization_config is not None:
        load_kwargs.setdefault("device_map", native_quantization_device_map(model, adapter))
    return wrapper_cls.from_pretrained(
        request.model_name_or_path,
        torch_dtype=torch_dtype,
        quantization_config=quantization_config,
        **load_kwargs,
        **(init_kwargs or {}),
    )
