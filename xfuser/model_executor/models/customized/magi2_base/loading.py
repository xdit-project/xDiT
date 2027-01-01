# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the MAGI Model Community License Agreement v1.0 (LICENSE in this directory), not under the
# license of the xDiT repository.
# Modified for xDiT: expert weights are transposed into the MoE kernel's layout on the GPU while loading, and tensors
# the model does not expect are an error.

"""Building the MAGI-2 transformer from the released checkpoint.

The checkpoint holds every tensor whole, under the model's parameter names, with an index from name to shard. The MoE
expert tensors hold every head, head-major ([num_heads * num_experts, ...]); each rank reads only its heads' rows, and
heads padded for expert parallelism are zeros.
"""

import json
import os
from collections import defaultdict

import torch
from safetensors import safe_open

from .config import ModelConfig
from .transformer import Magi2Transformer, MultiHeadMoE

INDEX_FILE = "model.safetensors.index.json"
_MOE = ".moe_mlp."


def _checkpoint_index(ckpt_dir: str) -> dict[str, str]:
    path = os.path.join(ckpt_dir, INDEX_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no {INDEX_FILE} under {ckpt_dir}")
    with open(path) as f:
        weight_map = json.load(f)["weight_map"]
    return {name: os.path.join(ckpt_dir, shard) for name, shard in weight_map.items()}


def _checkpoint_name(name: str) -> str:
    """The checkpoint tensor a parameter is read from: gate and up expert weights share one."""
    for part in ("W_gate", "W_up"):
        if name.endswith(_MOE + part):
            return name[: -len(part)] + "W_gate_up"
    return name


def _copy(target: torch.Tensor, value: torch.Tensor, name: str) -> None:
    if value.shape != target.shape or value.dtype != target.dtype:
        raise ValueError(
            f"{name}: checkpoint {tuple(value.shape)} {value.dtype}, model {tuple(target.shape)} {target.dtype}"
        )
    target.copy_(value)


def _check_shape(shape: list[int], expected: tuple[int, ...], name: str) -> None:
    if tuple(shape) != expected:
        raise ValueError(f"{name}: checkpoint {tuple(shape)}, model {expected}")


def _load_moe(f, name: str, moe: MultiHeadMoE, device: torch.device) -> None:
    """Fill the parameters of ``moe`` that checkpoint tensor ``name`` holds."""
    local, E = name.partition(_MOE)[2], moe.num_experts
    rows = f.get_slice(name)
    # The whole tensor's shape: a rank reads only some rows, and would not notice missing or extra ones elsewhere.
    whole, d, inner = moe.num_heads * E, moe.d_head, moe.d_expert
    expected = {
        "router.weight": (whole, d),
        "router.expert_bias": (whole,),
        "W_gate_up": (whole, 2 * inner, d),
        "W_down": (whole, d, inner),
    }
    _check_shape(rows.get_shape(), expected[local], name)
    if local in ("router.weight", "router.expert_bias"):  # every head, on every rank
        target = getattr(moe.router, local.rpartition(".")[2])
        real = moe.num_heads * E
        _copy(target[:real], rows[:real].to(device), name)
        target[real:].zero_()
        return
    first, last = moe.head_start, min(moe.head_start + moe.local_heads, moe.num_heads)
    heads = max(last - first, 0)
    targets = (moe.W_gate, moe.W_up) if local == "W_gate_up" else (moe.W_down,)
    # One head at a time: the transposes below need a device copy of what they read.
    for h in range(heads):
        value = rows[(first + h) * E : (first + h + 1) * E].to(device)
        for target, part in zip(targets, value.chunk(len(targets), dim=1)):
            _copy(target[h * E : (h + 1) * E], part.transpose(1, 2), name)
    for target in targets:
        target[heads * E :].zero_()


@torch.no_grad()
def load_model(config: ModelConfig, ckpt_dir: str, device: torch.device) -> Magi2Transformer:
    """Build the transformer on ``device`` and fill it from ``ckpt_dir``. Every tensor must match."""
    with torch.device("meta"):
        model = Magi2Transformer(config)
    index = _checkpoint_index(ckpt_dir)
    wanted = {_checkpoint_name(name) for name in model.state_dict()}
    missing, unexpected = sorted(wanted - set(index)), sorted(set(index) - wanted)
    if missing or unexpected:
        raise ValueError(
            f"{ckpt_dir} does not match the model: {len(missing)} tensors missing (e.g. {missing[:3]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:3]})"
        )
    model.to_empty(device=device)
    model.reset_buffers()
    targets = model.state_dict()
    by_file = defaultdict(list)
    for name in wanted:
        by_file[index[name]].append(name)
    for path, names in sorted(by_file.items()):
        with safe_open(path, framework="pt") as f:
            for name in sorted(names):
                prefix, moe, _ = name.partition(_MOE)
                if moe:
                    _load_moe(f, name, model.get_submodule(prefix + ".moe_mlp"), device)
                else:
                    _copy(targets[name], f.get_tensor(name), name)
    return model.eval().requires_grad_(False)


def load_video_decoder(model_dir: str, device: torch.device) -> torch.nn.Module:
    """The Turbo-VAED decoder of ``model_dir`` (``config.json``, ``model.safetensors``), in bf16."""
    from safetensors.torch import load_file

    from xfuser.model_executor.models.magi2.model.turbo_vaed import TurboVAED

    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        decoder = TurboVAED.from_config(json.load(f))
    decoder.load_state_dict(load_file(os.path.join(model_dir, "model.safetensors")))
    return decoder.to(device, dtype=torch.bfloat16).eval().requires_grad_(False)
