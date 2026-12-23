# SPDX-License-Identifier: Apache-2.0
"""FlashInfer routed experts for a loaded MAGI-2 Preview pipeline."""

from types import MethodType

import torch
from torch import nn


class PackedBank(nn.Module):
    """Register kernel-layout tensors so upstream device moves and offload see them."""

    def __init__(self, prepared):
        super().__init__()
        self._type = type(prepared)
        self.backend = prepared.backend
        self.inter = prepared.inter
        self.count = len(prepared.experts)
        self.register_buffer("router3", prepared.router3)
        for index, tensor in enumerate(prepared.experts):
            self.register_buffer(f"expert_{index}", tensor)
        self._view = None

    def view(self):
        if self._view is None:
            self._view = self._type(
                backend=self.backend,
                inter=self.inter,
                router3=self.router3,
                experts=tuple(getattr(self, f"expert_{idx}") for idx in range(self.count)),
            )
        return self._view

    def _apply(self, fn, recurse=True):
        self._view = None
        return super()._apply(fn, recurse=recurse)


def _call_local(core, heads, kernel):
    return kernel(
        heads,
        core.flashinfer_bank.view(),
        core.router.expert_bias.view(core.local_num_heads, core.num_experts),
        top_k=core.topk,
        route_scale=core.config.route_scale,
        norm_eps=1e-12,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    )


def _install_core(core, prepare, kernel, dispatch, undispatch, group):
    """Bind the fused implementation to the layer behind the upstream custom op."""
    if core.config.params_dtype != torch.bfloat16 or core.config.score_func != "sigmoid" or not core.config.route_norm:
        raise ValueError("FlashInfer requires BF16 experts and normalized sigmoid routing")
    if core.has_real_moe_heads:
        heads = core.gate.view(core.local_num_heads, core.num_experts, core.d_head)
        bank = PackedBank(prepare(core.W_gate, core.W_up, core.W_down, heads, backend="auto"))
        core.add_module("flashinfer_bank", bank)

    def forward_impl(self, x):
        heads = x.view(-1, self.num_heads, self.d_head)
        if self.ep_pad_heads:
            heads = torch.cat((heads, self._ep_pad_zeros.expand(heads.size(0), -1, -1)), dim=1)
        if group is not None:
            heads = dispatch(heads, ep_group=group)
        if heads.numel() and self.has_real_moe_heads:
            result = _call_local(self, heads, kernel)
        else:
            result = torch.zeros_like(heads)
        if group is not None:
            result = undispatch(result, ep_group=group)
        return result[:, : self.num_heads, :].reshape(x.shape)

    core._forward_impl = MethodType(forward_impl, core)
    # The strict upstream checkpoint load has completed. Retain one runtime
    # layout per layer; never write these inference-only instances back to disk.
    for key in ("W_gate", "W_up", "W_down", "gate"):
        core.register_parameter(key, None)


def install_flashinfer_moe(pipeline):
    """Pack each loaded expert layer once, retaining the upstream EP collectives."""

    try:
        from flashinfer.fused_moe import multi_head_latent_moe, prepare_multi_head_latent_moe_weights
    except ImportError as exc:
        raise ImportError(
            "FlashInfer MoE for MAGI-2 requires a FlashInfer build with multi_head_latent_moe. "
            "See the MAGI-2 Preview runner example for the tested revision."
        ) from exc
    from inference.infra.distributed import psm
    from inference.model.magi2_preview import (
        CoreMultiHeadMoE,
        ep_dispatch,
        ep_undispatch,
    )

    model = pipeline.model
    layers = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, CoreMultiHeadMoE)]
    if not layers:
        raise ValueError("No MAGI-2 Preview CoreMultiHeadMoE layers found")
    compute = torch.device("cuda", torch.cuda.current_device())
    backup = getattr(model, "_roundtrip_cpu_backup", None)
    for name, core in layers:
        if core.gate is None:
            raise ValueError("Install the FlashInfer backend once on a freshly loaded pipeline")
        source_device = core.gate.device
        core.to(compute)
        group = psm.get_parallel_group("ep") if core.ep_size > 1 else None
        if core.ep_size > 1 and group is None:
            raise RuntimeError("Missing upstream expert parallel group")
        _install_core(
            core,
            prepare_multi_head_latent_moe_weights,
            multi_head_latent_moe,
            ep_dispatch,
            ep_undispatch,
            group,
        )
        core.to(source_device)
        if backup is not None:
            params, buffers, _ = backup
            # Replace each layer's old CPU backup immediately to bound peak
            # memory. Upstream restores by named parameter/buffer references.
            for key in ("W_gate", "W_up", "W_down", "gate"):
                params.pop(f"{name}.{key}", None)
            for key, buffer in core.named_buffers():
                buffers[f"{name}.{key}"] = buffer.data
