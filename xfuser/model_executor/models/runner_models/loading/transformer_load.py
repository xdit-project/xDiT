"""Routing a transformer's weights onto the device.

One entry point, ``load_transformer``, which picks between the meta paths this package
implements and an ordinary ``from_pretrained``, and prepares whatever quantization the chosen
route needs. A runner asks for a transformer and gets one, knowing nothing about how the
weights arrive.

The order of the checks matters. A sharded or replicated meta build wins over native
quantize-on-load, because those paths quantize per block during the fill and a native
quantization config would ask ``from_pretrained`` to do it again. Below them sits the local
blockwise fallback, for a load whose checkpoint the standard loader cannot stream: on one rank, or on
every rank for a backend that keeps BF16 weights out of host memory (``keeps_bf16_off_host``).
"""

from contextlib import ExitStack, nullcontext

import torch

from xfuser.core.distributed.parallel_state import get_world_group
from xfuser.core.utils.runner_utils import log
from .blockwise_ownership import (
    blockwise_transformer_descriptor,
    record_blockwise_ownership,
)
from .checkpoint import CheckpointManifest, CheckpointRequest
from .contracts import UnsupportedLoadContract, uses_pipeline_stage_meta
from .format_backends import TorchaoNvfp4BackendAdapter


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
    """Choose where a native quantizer leaves each weight after conversion.

    AITER FP8 still performs the conversion on the local accelerator, but its quantizer uses the
    device map as the final placement and immediately evicts each converted leaf when that target
    is CPU.  This keeps only one transient bf16/FP8 layer on the accelerator while a pipeline that
    will receive CPU-offload hooks is loading.  Other native quantizers retain their accelerator
    placement requirements.
    """

    if adapter.format.value == "fp8" and adapter.backend.value == "aiter" and _cpu_offload(model):
        return {"": "cpu"}
    return {"": get_world_group().local_rank}


def _cpu_offload(model) -> bool:
    return any(
        getattr(model.config, flag, False)
        for flag in (
            "enable_model_cpu_offload",
            "enable_sequential_cpu_offload",
            "enable_group_cpu_offload",
        )
    )


def _resolve_request(loader, subfolder, checkpoint_request):
    request = checkpoint_request or loader.checkpoint_request(subfolder or "transformer")
    if subfolder is not None and request.subfolder != subfolder:
        return request.with_subfolder(subfolder)
    if request.subfolder is None:
        return request.with_subfolder("transformer")
    return request


def _prepare_native_load(model, adapter, component_name, targets, stream_quant, model_factory):
    """The quantization config an ordinary ``from_pretrained`` should carry, if any."""

    if adapter.format.value == "fp8":
        from .fp8_backends import prepare_native_transformer_fp8_load

        return prepare_native_transformer_fp8_load(
            adapter,
            component_name=component_name,
            targets=targets,
            # Native FP8 configs quantize every linear under each target. A suffix-restricted
            # policy must remain a post-load/blockwise conversion so the ledger does not claim
            # broader coverage than was requested.
            stream_quant=(stream_quant and not getattr(model.settings, "fp8_gemm_include_suffixes", None)),
            model_factory=model_factory,
        )
    from .format_backends import prepare_native_transformer_format_load

    is_fp4 = adapter.format.value in {
        "fp4",
        "fp8_fp4",
        "fp4_fp6",
        "fp4_a6w4",
    }
    return prepare_native_transformer_format_load(
        adapter,
        component_name=component_name,
        targets=targets,
        stream_quant=stream_quant,
        precision_prefixes=((model.settings.fp8_precision_overrides or ()) if is_fp4 else ()),
        precision_suffixes=((model.settings.fp8_precision_override_suffixes or ()) if is_fp4 else ()),
        hybrid=(model.config.use_hybrid_gemm_schedule if is_fp4 else False),
        model_factory=model_factory,
    )


def _fp4_remainder(loader, component_name):
    """Tell an FP4 block fill which higher-precision remainder it also owns."""

    if not loader.model.config.use_fp4_gemms:
        return {}
    remainder_key = (
        "mxfp6_targets"
        if (
            getattr(loader.model.config, "use_fp6_gemms", False)
            or getattr(loader.model.config, "use_a6w4_gemms", False)
        )
        else "fp8_targets"
    )
    return {
        "fp4_gemms": True,
        remainder_key: tuple(loader.quantization_plan.targets_for(component_name)),
    }


def _record_native_quantization(ledger, adapter, component_name, prepared, targets):
    """Note what the native config will have quantized, so the post-load walk skips it."""

    log(prepared.descriptor.log_message())
    is_fp8 = adapter.format.value == "fp8"
    ledger.describe(component_name, fp8=is_fp8)
    if prepared.quantization_config is None:
        return
    # Only a format load narrows the streamed set; an FP8 one has no such field and owns
    # everything it was given.
    streamed = getattr(prepared, "streamed_targets", ()) or targets
    ledger.record_streamed(component_name, streamed, fp8=is_fp8)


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
            record_blockwise_ownership(
                ledger,
                adapter,
                component_name,
                targets,
                wrap_attrs,
                blockwise_transformer_descriptor(adapter, component_name, targets, wrap_attrs),
                **_fp4_remainder(loader, component_name),
            )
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
            model,
            adapter,
            component_name,
            targets,
            stream_quant,
            lambda: build_transformer_structure(wrapper_cls, request, init_kwargs),
        )
        local_plan = loader.plan_eager_blockwise_fallback(
            prepared, targets, wrap_attrs, keeps_bf16_off_host=adapter.keeps_bf16_off_host
        )
        if local_plan is not None and local_plan.enabled:
            record_blockwise_ownership(
                ledger,
                adapter,
                component_name,
                targets,
                wrap_attrs,
                blockwise_transformer_descriptor(adapter, component_name, targets, wrap_attrs, local=True),
                **_fp4_remainder(loader, component_name),
            )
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
        _record_native_quantization(ledger, adapter, component_name, prepared, targets)
        quantization_config = prepared.quantization_config

    load_kwargs = request.from_pretrained_kwargs()
    if quantization_config is not None:
        load_kwargs.setdefault("device_map", native_quantization_device_map(model, adapter))
    elif adapter is not None and adapter.keeps_bf16_off_host and not _cpu_offload(model):
        # Neither quantize-on-load nor the per-block fill: the BF16 weights land on this rank's device,
        # as TorchAO's quantize-on-load places them, and the post-load walk converts them there. Loaded
        # to the host instead, every rank would hold the whole BF16 transformer in host memory.
        load_kwargs.setdefault("device_map", {"": get_world_group().local_rank})
    # Diffusers places the loaded model with Module.to, which cannot move torchao NVFP4 weights
    # under inference mode: it raises, or leaves a weight that still reports its old device.
    nvfp4_load = quantization_config is not None and isinstance(adapter, TorchaoNvfp4BackendAdapter)
    with torch.inference_mode(False) if nvfp4_load else nullcontext():
        return wrapper_cls.from_pretrained(
            request.model_name_or_path,
            torch_dtype=torch_dtype,
            quantization_config=quantization_config,
            **load_kwargs,
            **(init_kwargs or {}),
        )
