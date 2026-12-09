"""Place a loaded pipeline on the local device, and quantize what the load left in full precision.

The non-sharded counterpart to ``shard``: one rank owns the whole pipeline, so placement is a
``pipe.to`` rather than a collective. The conversion leaves the modules that the load already
quantized.

The conversion runs one time before the device move and one time after it. Each backend states
the side that it converts on: a backend that packs each weight on the device converts while the
pipeline is on the host, so that the device never holds the full-precision pipeline, and a
backend that stores tensor-subclass weights converts on the final device.
"""

import torch

from xfuser.core.distributed import get_world_group
from xfuser.core.utils.runner_utils import (
    log,
    module_has_nvfp4_weights,
    move_module_to_device,
    rgetattr,
)
from xfuser.envs import get_device
from .quant_adapter import descriptor_for


def place_pipeline_components(loader) -> None:
    """Fill, quantize and move an unsharded pipeline to this rank's device."""

    model = loader.model
    device = get_device(get_world_group().local_rank)
    offload_requested = (
        model.config.enable_model_cpu_offload
        or model.config.enable_sequential_cpu_offload
        or model.config.enable_group_cpu_offload
    )

    loader.fill_eager_transformers()
    # Rank 0's real bf16 weights land on the peers' meta components over GPU->GPU and are
    # quantized per component in place, so VRAM holds one bf16 component rather than the pipeline.
    if loader.replicated_broadcast_load():
        loader.broadcast_fill_replicated(offload_requested)

    quantize_pipeline(loader, device, offload=offload_requested, before_device_move=True)
    if not offload_requested:
        modules = [c for c in model.pipe.components.values() if isinstance(c, torch.nn.Module)]
        # The replicated fill can leave torchao NVFP4 weights, which pipe.to (Module.to) rejects.
        if any(module_has_nvfp4_weights(module) for module in modules):
            for module in modules:
                move_module_to_device(module, device)
        else:
            model.pipe = model.pipe.to(device)
    else:
        # The conversion after the move quantizes a resident component where it is, so the
        # components that stay on the device with offload move there first.
        for name in model._offload_resident_components():
            move_module_to_device(getattr(model.pipe, name), device)
    quantize_pipeline(loader, device, offload=offload_requested, before_device_move=False)


def quantize_pipeline(loader, device, *, offload: bool, before_device_move: bool) -> None:
    """Quantize each declared target with the backends that convert on this side of the device move."""

    plan = loader.quantization_plan.gemm_plan
    if plan is None or not plan.quantizes:
        return
    ledger = loader.quantization_ledger
    for root in plan.roots():
        counts = loader.backends.quantize(
            rgetattr(loader.model.pipe, root),
            root,
            device=device,
            offload=offload,
            before_device_move=before_device_move,
        )
        component_name = root.partition(".")[0]
        for format_name, count in counts.items():
            adapter = loader.backends.adapter_for(format_name)
            if ledger.claim_description(component_name, format_name=format_name):
                log(descriptor_for(adapter, component_name, "post_load", "converted after the load").log_message())
            log(f"Quantized {count} layers in {root} to {format_name.upper()} ({adapter.storage_semantics}).")
