"""Restore an Optimist Orbax policy and map it onto ``OptimistPolicy``.

Checkpoint leaves are flattened with ``/``. A trailing NNX ``value`` and a leading
``critic/params/`` are removed, so a trunk weight arrives as
``backbone/blocks/0/attn1/to_q/kernel`` and the distilled head as ``pdd_heads/kernel``.

Mapping onto ``state_dict``:

- ``kernel`` of a linear (2-D) becomes ``weight`` and is transposed from JAX ``[in, out]``
  to torch ``[out, in]``. This includes square matrices.
- ``pdd_heads/kernel`` stays ``kernel`` and is not transposed.
- ``scale`` becomes ``weight`` (RMSNorm and ``layer_norm``).
- ``bias`` stays ``bias``.
- Tables and embeddings (``scale_shift_table``, ``modulation_table``,
  ``learnable_registers``, ``keyframes_abs_pos_embedding``) keep their names.

Every mapped tensor is checked against ``model.state_dict()``. ``load_state_dict`` is the
caller's job and runs only when this function returns.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

_CHECKPOINT_MARKERS = ("_METADATA", "checkpoint", "_sharding", "manifest.ocdbt", "orbax.checkpoint")
_VALUE_SUFFIX = "value"
_PARAMS_PREFIX = "critic/params/"


class OptimistWeightError(RuntimeError):
    """The checkpoint leaves do not match the torch module."""

    def __init__(self, mismatches: list[str]):
        shown = mismatches[:30]
        extra = len(mismatches) - len(shown)
        tail = f"\n... and {extra} more" if extra else ""
        super().__init__("Optimist checkpoint does not match the policy module:\n" + "\n".join(shown) + tail)
        self.mismatches = mismatches


def _is_orbax_checkpoint(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        names = {child.name for child in path.iterdir()}
    except OSError:
        return False
    if any(name in names for name in _CHECKPOINT_MARKERS):
        return True
    return any(name.startswith("ocdbt") for name in names)


def resolve_params_dir(root: str | Path) -> Path:
    """Locate ``policy/99999/params`` (or the checkpoint directory itself) under ``root``."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(
            f"Optimist checkpoint path does not exist: {root_path}. Expected an Orbax directory policy/99999/params."
        )
    candidates = [root_path]
    if root_path.is_dir():
        candidates = [
            root_path / "policy" / "99999" / "params",
            root_path / "99999" / "params",
            root_path / "policy" / "99999",
            root_path / "params",
            root_path,
        ]
    for candidate in candidates:
        if _is_orbax_checkpoint(candidate):
            return candidate
    raise FileNotFoundError(
        f"No Orbax policy/99999 checkpoint under {root_path}. "
        "Looked for policy/99999/params, 99999/params, and params."
    )


def resolve_optimist_checkpoint(config: object, revision: str) -> Path:
    """Find the local policy tree. ``download_dir``, when set, is the only place that is searched.

    This does not download weights. A missing tree raises ``FileNotFoundError`` before the
    caller constructs the trunk.
    """
    download_dir = getattr(config, "download_dir", None)
    if download_dir:
        return resolve_params_dir(download_dir)
    env_path = os.environ.get("OPTIMIST_CHECKPOINT")
    if env_path:
        return resolve_params_dir(env_path)
    model = getattr(config, "model", None)
    if model and Path(str(model)).exists():
        return resolve_params_dir(model)
    snapshot = _local_hub_snapshot("CMU-AIRe/Optimist", revision)
    if snapshot is not None:
        return resolve_params_dir(snapshot)
    raise FileNotFoundError(
        "Optimist weights were not found. Pass download_dir or OPTIMIST_CHECKPOINT pointing at "
        f"the Orbax tree policy/99999 (CMU-AIRe/Optimist @ {revision}). "
        "This runner does not download the checkpoint and does not load LTX2Pipeline."
    )


def _local_hub_snapshot(repo_id: str, revision: str) -> Path | None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return None
    try:
        path = snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True)
    except Exception:
        return None
    return Path(path)


def _as_torch(value: object) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    array = np.asarray(value)
    if getattr(array.dtype, "name", "") == "bfloat16" or str(array.dtype) == "bfloat16":
        raw = np.ascontiguousarray(array).view(np.uint16)
        return torch.from_numpy(raw).view(torch.bfloat16)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    return torch.from_numpy(array)


def _flatten(tree: object, prefix: str = "") -> list[tuple[str, object]]:
    if isinstance(tree, dict):
        leaves: list[tuple[str, object]] = []
        for key, value in tree.items():
            path = f"{prefix}/{key}" if prefix else str(key)
            leaves.extend(_flatten(value, path))
        return leaves
    if isinstance(tree, (list, tuple)):
        leaves = []
        for index, value in enumerate(tree):
            path = f"{prefix}/{index}" if prefix else str(index)
            leaves.extend(_flatten(value, path))
        return leaves
    return [(prefix, tree)]


def _normalize_key(key: str) -> str:
    parts = [part for part in key.split("/") if part]
    if parts and parts[-1] == _VALUE_SUFFIX:
        parts = parts[:-1]
    normalized = "/".join(parts)
    if normalized.startswith(_PARAMS_PREFIX):
        normalized = normalized[len(_PARAMS_PREFIX) :]
    return normalized


def _policy_tree(restored: object) -> object:
    node = restored
    if isinstance(node, dict) and "params" in node and not any(key in node for key in ("backbone", "critic", "pdd_heads")):
        node = node["params"]
    if isinstance(node, dict) and isinstance(node.get("critic"), dict) and "params" in node["critic"]:
        return node["critic"]["params"]
    return node


def load_orbax_policy_params(path: str | Path) -> dict[str, torch.Tensor]:
    """Restore ``policy/99999`` on the host and return flat ``/`` keys to CPU tensors."""
    params_dir = resolve_params_dir(path)
    try:
        import orbax.checkpoint as ocp
    except ImportError as exc:
        raise ImportError(
            "orbax-checkpoint is required to restore Optimist policy/99999. " f"Checkpoint directory: {params_dir}"
        ) from exc
    checkpointer = ocp.PyTreeCheckpointer()
    try:
        restored = checkpointer.restore(params_dir)
    finally:
        close = getattr(checkpointer, "close", None)
        if close is not None:
            close()
    flat: dict[str, torch.Tensor] = {}
    for key, value in _flatten(_policy_tree(restored)):
        normalized = _normalize_key(key)
        if not normalized:
            raise OptimistWeightError([f"empty parameter path from checkpoint leaf {key!r}"])
        if normalized in flat:
            raise OptimistWeightError([f"duplicate checkpoint leaf {normalized}"])
        flat[normalized] = _as_torch(value)
    if not flat:
        raise OptimistWeightError([f"Orbax restore of {params_dir} produced no parameter leaves"])
    return flat


def _torch_names(parts: list[str]) -> list[str]:
    dotted = ".".join(parts)
    names = [dotted]
    if dotted.startswith("backbone."):
        names.append(dotted[len("backbone.") :])
    else:
        names.append("backbone." + dotted)
    unique: list[str] = []
    for name in names:
        if name not in unique:
            unique.append(name)
    return unique


def _first_present(names: list[str], target: dict[str, torch.Tensor]) -> str | None:
    for name in names:
        if name in target:
            return name
    return None


def map_orbax_to_torch_state_dict(model: nn.Module, flat: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename and transpose ``flat`` into ``model.state_dict()``. Raises when any shape disagrees."""
    target = model.state_dict()
    mapped: dict[str, torch.Tensor] = {}
    mismatches: list[str] = []
    consumed: set[str] = set()
    for raw_key, value in flat.items():
        key = _normalize_key(raw_key.replace(".", "/") if "/" not in raw_key else raw_key)
        parts = [part for part in key.split("/") if part]
        if not parts:
            mismatches.append(f"empty key {raw_key!r}")
            continue
        leaf = parts[-1]
        if leaf == "kernel":
            renamed = "weight"
            transpose = True
            fallback = "kernel"
        elif leaf == "scale":
            renamed = "weight"
            transpose = False
            fallback = None
        else:
            renamed = leaf
            transpose = False
            fallback = None
        torch_key = _first_present(_torch_names(parts[:-1] + [renamed]), target)
        used_transpose = transpose
        if torch_key is None and fallback is not None:
            torch_key = _first_present(_torch_names(parts[:-1] + [fallback]), target)
            used_transpose = False
        if torch_key is None:
            mismatches.append(f"unmapped checkpoint key {key}")
            continue
        if torch_key in mapped:
            mismatches.append(f"{key} and another leaf both map to {torch_key}")
            continue
        tensor = value if isinstance(value, torch.Tensor) else _as_torch(value)
        if used_transpose:
            if tensor.ndim != 2:
                mismatches.append(f"{key} -> {torch_key}: expected a 2-D kernel, got {tuple(tensor.shape)}")
                continue
            tensor = tensor.transpose(0, 1).contiguous()
        if tuple(tensor.shape) != tuple(target[torch_key].shape):
            mismatches.append(
                f"{key} -> {torch_key}: checkpoint {tuple(tensor.shape)} != model {tuple(target[torch_key].shape)}"
            )
            continue
        mapped[torch_key] = tensor
        consumed.add(key)
    for name, param in target.items():
        if name not in mapped:
            mismatches.append(f"missing model key {name} shape {tuple(param.shape)}")
    unused = [key for key in (_normalize_key(raw.replace(".", "/") if "/" not in raw else raw) for raw in flat) if key not in consumed]
    for key in unused:
        if not any(item.startswith(f"unmapped checkpoint key {key}") or item.startswith(f"{key} ->") for item in mismatches):
            mismatches.append(f"unmapped checkpoint key {key}")
    if mismatches:
        raise OptimistWeightError(mismatches)
    return mapped


def validate_torch_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Accept a torch state dict whose keys and shapes already match ``model``."""
    target = model.state_dict()
    mismatches: list[str] = []
    ready: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        tensor = value if isinstance(value, torch.Tensor) else _as_torch(value)
        if key not in target:
            mismatches.append(f"unexpected key {key} shape {tuple(tensor.shape)}")
            continue
        if tuple(tensor.shape) != tuple(target[key].shape):
            mismatches.append(f"{key}: checkpoint {tuple(tensor.shape)} != model {tuple(target[key].shape)}")
            continue
        ready[key] = tensor
    for key, param in target.items():
        if key not in ready:
            mismatches.append(f"missing model key {key} shape {tuple(param.shape)}")
    if mismatches:
        raise OptimistWeightError(mismatches)
    return ready
