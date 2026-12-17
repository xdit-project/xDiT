"""Two-rank FSDP sharding on accelerators: pinned fp32 modules and MXFP4 packed weights."""

import sys
from types import SimpleNamespace

import pytest
import torch

from _spawn import spawn_accelerator_ranks

pytestmark = pytest.mark.multi_gpu


def _init_nccl(rank, world_size, init_method):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", init_method=init_method, rank=rank, world_size=world_size)
    return dist


def _pinned_fp32_component():
    """A two-block stand-in for a diffusers transformer that pins a norm to fp32."""

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(32, 32, bias=False)
            self.norm2 = torch.nn.LayerNorm(32)

        def forward(self, hidden):
            return self.norm2(self.proj(hidden).float()).to(hidden.dtype)

    class Component(torch.nn.Module):
        _keep_in_fp32_modules = ["norm2"]

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])

        def forward(self, hidden):
            for block in self.blocks:
                hidden = block(hidden)
            return hidden

    return Component()


def _pinned_fp32_sharding_worker(rank, world_size, init_method):
    dist = _init_nccl(rank, world_size, init_method)
    from xfuser.core.distributed.sharding import shard_component

    for label, kwargs in (("fsdp2", {"memory_efficient_init": True}), ("fsdp1", {})):
        sharded = shard_component(
            _pinned_fp32_component(),
            ["blocks"],
            dist.group.WORLD,
            rank,
            torch.bfloat16,
            sync_module_states=False,
            **kwargs,
        )
        output = sharded(torch.randn(2, 32, device=f"cuda:{rank}", dtype=torch.bfloat16))
        # FSDP1 prefixes wrapped names, so match on the leaf rather than the full path.
        named = dict(sharded.named_parameters())
        pinned = next(value for name, value in named.items() if name.endswith("norm2.weight"))
        projected = next(value for name, value in named.items() if name.endswith("proj.weight"))
        assert output.dtype == torch.bfloat16, label
        assert pinned.dtype == torch.float32, label
        assert type(pinned).__name__ == "Parameter", label
        # Replicated, so every rank holds all 32 elements rather than a shard of them.
        assert pinned.numel() == 32, label
        assert projected.dtype == torch.bfloat16, label
        if label == "fsdp2":
            assert type(projected).__name__ == "DTensor"


def test_sharding_keeps_the_models_fp32_modules_out_of_the_shards(tmp_path):
    """A unit is one flat allocation, so FSDP rejects a mixture of dtypes inside it. The pinned norm
    therefore has to stay a plain replicated fp32 parameter while the block's weights shard, or
    xFuser has to demote it and load a lower-precision model than an ordinary load."""
    spawn_accelerator_ranks(_pinned_fp32_sharding_worker, tmp_path, world_size=2)


def _fake_aiter():
    quant_type = SimpleNamespace(per_1x32=object())

    def get_hip_quant(_):
        def quantize(weight, shuffle=True):
            return (
                torch.zeros((weight.shape[0], weight.shape[1] // 2), dtype=torch.uint8),
                torch.ones((weight.shape[0], 1), dtype=torch.float32),
            )

        return quantize

    return SimpleNamespace(QuantType=quant_type, get_hip_quant=get_hip_quant)


def _mxfp4_fsdp2_worker(rank, world_size, init_method):
    with pytest.MonkeyPatch.context() as patches:
        # A pool rank runs later test bodies, so the fake AITER modules go away after this body.
        patches.setitem(sys.modules, "aiter", _fake_aiter())
        patches.setitem(sys.modules, "aiter.ops.shuffle", SimpleNamespace(shuffle_weight=lambda weight, layout: weight))
        _check_mxfp4_fsdp2(rank, world_size, init_method)


def _check_mxfp4_fsdp2(rank, world_size, init_method):
    dist = _init_nccl(rank, world_size, init_method)
    from torch.distributed._composable.fsdp import fully_shard
    from torch.distributed.device_mesh import DeviceMesh

    from xfuser.model_executor.layers import mxfp4_linear

    full_precision_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in mxfp4_linear.xFuserMXFP4Linear(8, 4, bias=False).state_dict().items()
    }
    layer = mxfp4_linear.xFuserMXFP4Linear(8, 4, bias=False)
    layer._quantize_weights()
    packed_state = {name: tensor.detach().cpu().clone() for name, tensor in layer.state_dict().items()}
    full_numel = layer.weight_shuffle.numel()
    layer.to(f"cuda:{rank}")
    fully_shard(layer, mesh=DeviceMesh.from_group(dist.group.WORLD, "cuda"))

    packed = layer.weight_shuffle
    assert type(packed).__name__ == "DTensor"
    assert packed.to_local().numel() < full_numel
    with pytest.raises(RuntimeError, match="packed state cannot be loaded after FSDP"):
        layer.load_state_dict(packed_state)
    with pytest.raises(RuntimeError, match="full-precision state cannot replace an FSDP-managed packed parameter"):
        layer.load_state_dict(full_precision_state)


def test_mxfp4_packed_weight_is_sharded_by_fsdp2(tmp_path):
    import inspect

    try:
        from torch.distributed._composable.fsdp import fully_shard
        from torch.distributed.device_mesh import DeviceMesh
    except ImportError:
        pytest.skip("this PyTorch build does not provide composable FSDP2")
    if "mesh" not in inspect.signature(fully_shard).parameters or not hasattr(DeviceMesh, "from_group"):
        pytest.skip("this PyTorch build lacks the FSDP2 device-mesh API used by xDiT")
    from xfuser.model_executor.models.runner_models.loading.backend_capabilities import (
        probe_fsdp_non_float_parameters,
    )

    non_float_ok, non_float_reason = probe_fsdp_non_float_parameters()
    if not non_float_ok:
        # The same probe gates the load contract, so a run on this PyTorch is
        # rejected in preflight rather than reaching the sharding path below.
        pytest.skip(non_float_reason)

    spawn_accelerator_ranks(_mxfp4_fsdp2_worker, tmp_path, world_size=2)
