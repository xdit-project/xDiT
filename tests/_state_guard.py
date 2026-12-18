"""Detect and restore leaked process-global state across tests.

Both the main pytest process (``tests/conftest.py``) and the persistent rank
pool (``tests/integration/_rank_pool.py``) call this module. Keep top-level
imports minimal so collection does not load ``torch`` or optional packages.
"""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field
from typing import Any

# New environment variables with these prefixes or names are controlled test or
# runtime settings and must not leak between tests. Other new variables, such as
# AITER_ASM_DIR set once on library import, stay untouched.
CONTROLLED_ENV_PREFIXES = (
    "XDIT_",
    "XFUSER_",
    "TORCH",
    "TRITON",
    "CUDA_",
    "HIP_",
    "ROCR_",
    "NCCL_",
    "RCCL_",
    "CUBLAS_",
    "MASTER_",
)
CONTROLLED_ENV_NAMES = frozenset({"RANK", "LOCAL_RANK", "WORLD_SIZE"})
# Variables pytest itself manages across setup/call/teardown.
_IGNORED_ENV_NAMES = frozenset({"PYTEST_CURRENT_TEST"})
# Variables under controlled prefixes that libraries lazily initialize once from unset
# (for example TorchInductor sets TRITON_CACHE_DIR on first Triton compile).
_LAZY_LIBRARY_ENV_NAMES = frozenset({"TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"})

# Config keys that libraries legitimately extend on first import.
_IGNORED_CONFIG_KEYS: dict[str, frozenset[str]] = {
    "torch._dynamo.config": frozenset({"reorderable_logging_functions", "ignore_logging_functions"}),
    "torch._inductor.config": frozenset(),
}

_PARALLEL_STATE_ATTRS = (
    "_WORLD",
    "_MODEL_REPLICA",
    "_DP",
    "_CFG",
    "_SP",
    "_TP",
    "_PP",
    "_FS",
    "_VAE",
)


def is_controlled_env_var(name: str) -> bool:
    """Return True when ``name`` is a test or runtime variable that must not leak."""
    if name in _LAZY_LIBRARY_ENV_NAMES or name in _IGNORED_ENV_NAMES:
        return False
    return name in CONTROLLED_ENV_NAMES or name.startswith(CONTROLLED_ENV_PREFIXES)


@dataclass
class StateSnapshot:
    """Process-global state captured before a test or rank worker runs."""

    include_process_state: bool
    include_xfuser_state: bool
    env: dict[str, str] | None = None
    cwd: str | None = None
    torch_loaded: bool = False
    torch_flags: dict[str, Any] = field(default_factory=dict)
    config_modules: dict[str, tuple[Any, dict[str, Any]] | None] = field(default_factory=dict)
    xfuser_state: dict[str, Any] = field(default_factory=dict)


def snapshot_state(*, include_process_state: bool = True, include_xfuser_state: bool = True) -> StateSnapshot:
    """Capture process-global state without importing unloaded libraries."""
    snap = StateSnapshot(
        include_process_state=include_process_state,
        include_xfuser_state=include_xfuser_state,
    )
    if include_process_state:
        snap.env = dict(os.environ)
        snap.cwd = os.getcwd()

    torch = sys.modules.get("torch")
    if torch is not None:
        snap.torch_loaded = True
        snap.torch_flags = _capture_torch_flags(torch)

    for mod_name in _IGNORED_CONFIG_KEYS:
        snap.config_modules[mod_name] = _capture_config_module(mod_name)

    if include_xfuser_state:
        snap.xfuser_state = _capture_xfuser_state()

    return snap


def check_and_restore_state(snapshot: StateSnapshot) -> list[str]:
    """Compare current state against ``snapshot``, restore each leak, and return descriptions."""
    leaks: list[str] = []

    if snapshot.include_process_state:
        _check_and_restore_process_state(snapshot, leaks)

    _check_and_restore_torch_flags(snapshot, leaks)
    _check_and_restore_config_modules(snapshot, leaks)

    if snapshot.include_xfuser_state:
        _check_and_restore_xfuser_state(snapshot, leaks)

    return leaks


def format_leak_report(owner: str, leaks: list[str]) -> str:
    """Format a readable failure message listing each leaked state entry."""
    lines = [f"{owner} leaked process-global state ({len(leaks)} item(s)):"]
    lines.extend(f"  - {entry}" for entry in leaks)
    return "\n".join(lines)


def _values_differ(old: Any, new: Any) -> bool:
    if old is new:
        return False
    try:
        equal = old == new
        return not bool(equal)
    except Exception:
        return True


def _short_repr(value: Any, limit: int = 120) -> str:
    text = repr(value)
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _check_and_restore_process_state(snapshot: StateSnapshot, leaks: list[str]) -> None:
    if snapshot.cwd is not None:
        try:
            current_cwd = os.getcwd()
        except FileNotFoundError:
            current_cwd = None
        if current_cwd != snapshot.cwd:
            leaks.append(f"os.getcwd(): {snapshot.cwd!r} -> {current_cwd!r}")
            try:
                os.chdir(snapshot.cwd)
            except OSError:
                pass

    if snapshot.env is not None:
        saved = snapshot.env
        for key, old_val in saved.items():
            if key in _IGNORED_ENV_NAMES:
                continue
            if key not in os.environ:
                leaks.append(f"os.environ[{key!r}]: {_short_repr(old_val)} -> <deleted>")
                os.environ[key] = old_val
            elif os.environ[key] != old_val:
                leaks.append(f"os.environ[{key!r}]: {_short_repr(old_val)} -> {_short_repr(os.environ[key])}")
                os.environ[key] = old_val
        for key in sorted(set(os.environ) - set(saved)):
            if is_controlled_env_var(key):
                leaks.append(f"os.environ[{key!r}]: <unset> -> {_short_repr(os.environ[key])}")
                os.environ.pop(key, None)


def _capture_torch_flags(torch: Any) -> dict[str, Any]:
    flags: dict[str, Any] = {
        "grad_enabled": torch.is_grad_enabled(),
        "inference_mode": torch.is_inference_mode_enabled(),
        "default_dtype": torch.get_default_dtype(),
        "group_norm": getattr(getattr(torch, "nn", None), "GroupNorm", None),
    }
    if hasattr(torch, "get_default_device"):
        flags["default_device"] = torch.get_default_device()
    if hasattr(torch, "get_float32_matmul_precision"):
        flags["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    if hasattr(torch, "are_deterministic_algorithms_enabled"):
        flags["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
        flags["deterministic_algorithms_warn_only"] = torch.is_deterministic_algorithms_warn_only_enabled()

    backends = getattr(torch, "backends", None)
    cuda_matmul = getattr(getattr(backends, "cuda", None), "matmul", None)
    if cuda_matmul is not None and hasattr(cuda_matmul, "allow_tf32"):
        flags["cuda_matmul_allow_tf32"] = cuda_matmul.allow_tf32
    cudnn = getattr(backends, "cudnn", None)
    if cudnn is not None:
        for attr in ("allow_tf32", "deterministic", "benchmark", "enabled"):
            if hasattr(cudnn, attr):
                flags[f"cudnn_{attr}"] = getattr(cudnn, attr)
    return flags


def _check_and_restore_torch_flags(snapshot: StateSnapshot, leaks: list[str]) -> None:
    torch = sys.modules.get("torch")
    if torch is None:
        return

    current = _capture_torch_flags(torch)
    if snapshot.torch_loaded:
        baseline = snapshot.torch_flags
    else:
        # torch was imported during the test: check invariants that do not
        # depend on host or environment defaults.
        baseline = {
            "grad_enabled": True,
            "inference_mode": False,
            "default_dtype": torch.float32,
            "group_norm": getattr(getattr(getattr(torch, "nn", None), "modules", None), "normalization", None),
        }
        if baseline["group_norm"] is not None:
            baseline["group_norm"] = getattr(baseline["group_norm"], "GroupNorm", None)
        if "default_device" in current:
            baseline["default_device"] = torch.device("cpu")

    changed: dict[str, tuple[Any, Any]] = {}
    for key, old_val in baseline.items():
        if key not in current:
            continue
        new_val = current[key]
        if _values_differ(old_val, new_val):
            changed[key] = (old_val, new_val)

    if not changed:
        return

    for key, (old_val, new_val) in changed.items():
        leaks.append(f"torch.{key}: {_short_repr(old_val)} -> {_short_repr(new_val)}")

    if "grad_enabled" in changed:
        torch.set_grad_enabled(changed["grad_enabled"][0])
    if "default_dtype" in changed:
        torch.set_default_dtype(changed["default_dtype"][0])
    if "default_device" in changed and hasattr(torch, "set_default_device"):
        torch.set_default_device(changed["default_device"][0])
    if "group_norm" in changed and changed["group_norm"][0] is not None:
        torch.nn.GroupNorm = changed["group_norm"][0]
    if "float32_matmul_precision" in changed and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(changed["float32_matmul_precision"][0])
    if "deterministic_algorithms" in changed or "deterministic_algorithms_warn_only" in changed:
        det_old = baseline.get("deterministic_algorithms", False)
        warn_old = baseline.get("deterministic_algorithms_warn_only", False)
        torch.use_deterministic_algorithms(det_old, warn_only=warn_old)
    if "cuda_matmul_allow_tf32" in changed:
        torch.backends.cuda.matmul.allow_tf32 = changed["cuda_matmul_allow_tf32"][0]
    for attr in ("allow_tf32", "deterministic", "benchmark", "enabled"):
        flag_key = f"cudnn_{attr}"
        if flag_key in changed:
            setattr(torch.backends.cudnn, attr, changed[flag_key][0])


def _config_copy(cfg: Any) -> dict[str, Any]:
    if hasattr(cfg, "get_config_copy"):
        return cfg.get_config_copy()
    return cfg.shallow_copy_dict()


def _is_config_module(obj: Any) -> bool:
    return (
        obj is not None
        and hasattr(obj, "_config")
        and (hasattr(obj, "get_config_copy") or hasattr(obj, "shallow_copy_dict"))
    )


def _parent_and_attr(mod_name: str) -> tuple[Any, str]:
    parent_name, attr = mod_name.rsplit(".", 1)
    return sys.modules.get(parent_name), attr


def _capture_config_module(mod_name: str) -> tuple[Any, dict[str, Any]] | None:
    cfg = sys.modules.get(mod_name)
    if not _is_config_module(cfg):
        return None
    ignored = _IGNORED_CONFIG_KEYS[mod_name]
    copied = _config_copy(cfg)
    for key in ignored:
        copied.pop(key, None)
    return (cfg, copied)


def _read_user_override(entry: Any) -> Any:
    override = entry.user_override
    if hasattr(override, "get"):
        return override.get()
    return override


def _check_and_restore_config_modules(snapshot: StateSnapshot, leaks: list[str]) -> None:
    for mod_name, ignored in _IGNORED_CONFIG_KEYS.items():
        prev = snapshot.config_modules.get(mod_name)
        parent, attr = _parent_and_attr(mod_name)
        current_attr = getattr(parent, attr, None) if parent is not None else None
        current_mod = sys.modules.get(mod_name)

        if prev is not None:
            saved_mod, saved_values = prev
            if current_mod is not saved_mod:
                leaks.append(f"sys.modules[{mod_name!r}]: replaced with {_short_repr(current_mod)}")
                sys.modules[mod_name] = saved_mod
            if parent is not None and current_attr is not saved_mod:
                leaks.append(f"{mod_name}: attribute replaced with {_short_repr(current_attr)}")
                setattr(parent, attr, saved_mod)
            if not _is_config_module(saved_mod):
                continue
            current_values = _config_copy(saved_mod)
            for key in ignored:
                current_values.pop(key, None)
            for key, old_val in saved_values.items():
                if key not in current_values:
                    leaks.append(f"{mod_name}.{key}: {_short_repr(old_val)} -> <missing>")
                    setattr(saved_mod, key, copy.deepcopy(old_val))
                elif _values_differ(old_val, current_values[key]):
                    leaks.append(f"{mod_name}.{key}: {_short_repr(old_val)} -> {_short_repr(current_values[key])}")
                    setattr(saved_mod, key, copy.deepcopy(old_val))
            continue

        # Module was imported for the first time during the test. Check for
        # explicit user overrides that differ from the import-time baseline.
        if not _is_config_module(current_mod):
            continue
        config_mod_helpers = sys.modules.get("torch.utils._config_module")
        unset = getattr(config_mod_helpers, "_UNSET_SENTINEL", None)
        if unset is None:
            continue
        for key, entry in current_mod._config.items():
            if key in ignored or getattr(entry, "alias", None) is not None:
                continue
            override = _read_user_override(entry)
            if override is unset:
                continue
            if getattr(entry, "env_value_force", unset) is not unset:
                baseline_val = entry.env_value_force
            elif getattr(entry, "env_value_default", unset) is not unset:
                baseline_val = entry.env_value_default
            else:
                baseline_val = entry.default
            if _values_differ(baseline_val, override):
                leaks.append(f"{mod_name}.{key}: {_short_repr(baseline_val)} -> {_short_repr(override)}")
                setattr(current_mod, key, copy.deepcopy(baseline_val))


def _attention_a2a_is_active(mod: Any) -> bool:
    return bool(
        getattr(mod, "_OP_CACHE", None)
        or getattr(mod, "_OUTPUT_OP_CACHE", None)
        or getattr(mod, "_INPUT_SIDE_STREAMS", None)
        or getattr(mod, "_INPUT_PENDING", None)
        or getattr(mod, "_MORI_CPU_GROUP", None) is not None
        or getattr(mod, "_MORI_GROUP_KEY", None) is not None
    )


def _capture_xfuser_state() -> dict[str, Any]:
    state: dict[str, Any] = {}

    dist = sys.modules.get("torch.distributed")
    if dist is not None and dist.is_available():
        state["dist_initialized"] = dist.is_initialized()

    rt = sys.modules.get("xfuser.core.distributed.runtime_state")
    if rt is not None:
        state["runtime"] = getattr(rt, "_RUNTIME", None)

    ps = sys.modules.get("xfuser.core.distributed.parallel_state")
    if ps is not None:
        state["parallel_groups"] = {attr: getattr(ps, attr, None) for attr in _PARALLEL_STATE_ATTRS}

    cm = sys.modules.get("xfuser.core.cache_manager.cache_manager")
    if cm is not None and hasattr(cm, "get_cache_manager"):
        state["cache_manager_keys"] = set(cm.get_cache_manager().cache.keys())

    a2a = sys.modules.get("xfuser.core.distributed.attention_a2a")
    if a2a is not None:
        state["attention_a2a_active"] = _attention_a2a_is_active(a2a)

    yg = sys.modules.get("yunchang.globals")
    if yg is not None and hasattr(yg, "PROCESS_GROUP"):
        pg = yg.PROCESS_GROUP
        state["yunchang_pg"] = (
            getattr(pg, "ULYSSES_PG", None),
            getattr(pg, "RING_PG", None),
        )

    return state


def _check_and_restore_xfuser_state(snapshot: StateSnapshot, leaks: list[str]) -> None:
    saved = snapshot.xfuser_state

    # Shut down attention_a2a before destroying parallel state / process groups.
    a2a = sys.modules.get("xfuser.core.distributed.attention_a2a")
    if a2a is not None:
        was_active = saved.get("attention_a2a_active", False)
        if not was_active and _attention_a2a_is_active(a2a):
            leaks.append("xfuser.core.distributed.attention_a2a: active MoRI state was not shut down")
            a2a.shutdown_attention_a2a()

    cm = sys.modules.get("xfuser.core.cache_manager.cache_manager")
    if cm is not None and hasattr(cm, "get_cache_manager"):
        cache = cm.get_cache_manager().cache
        saved_keys = saved.get("cache_manager_keys", set())
        new_keys = set(cache.keys()) - saved_keys
        if new_keys:
            leaks.append(f"xfuser.core.cache_manager: {len(new_keys)} uncleaned cache entry(ies)")
            for key in list(new_keys):
                cache.pop(key, None)

    ps = sys.modules.get("xfuser.core.distributed.parallel_state")
    if ps is not None:
        saved_groups = saved.get("parallel_groups", {attr: None for attr in _PARALLEL_STATE_ATTRS})
        leaked_attrs = [
            attr
            for attr in _PARALLEL_STATE_ATTRS
            if saved_groups.get(attr) is None and getattr(ps, attr, None) is not None
        ]
        if leaked_attrs:
            leaks.append(f"xfuser.core.distributed.parallel_state: {', '.join(leaked_attrs)} left initialized")
            ps.destroy_model_parallel()
            if "_WORLD" in leaked_attrs:
                ps.destroy_distributed_environment()

    dist = sys.modules.get("torch.distributed")
    if dist is not None and dist.is_available():
        was_init = saved.get("dist_initialized", False)
        if not was_init and dist.is_initialized():
            leaks.append("torch.distributed: process group was left initialized")
            dist.destroy_process_group()

    rt = sys.modules.get("xfuser.core.distributed.runtime_state")
    if rt is not None:
        saved_rt = saved.get("runtime", None)
        current_rt = getattr(rt, "_RUNTIME", None)
        if current_rt is not saved_rt:
            leaks.append(
                f"xfuser.core.distributed.runtime_state._RUNTIME: {_short_repr(saved_rt)} -> {_short_repr(current_rt)}"
            )
            rt._RUNTIME = saved_rt

    yg = sys.modules.get("yunchang.globals")
    if yg is not None and hasattr(yg, "PROCESS_GROUP"):
        pg = yg.PROCESS_GROUP
        saved_u, saved_r = saved.get("yunchang_pg", (None, None))
        cur_u = getattr(pg, "ULYSSES_PG", None)
        cur_r = getattr(pg, "RING_PG", None)
        if cur_u is not saved_u:
            leaks.append(f"yunchang.globals.PROCESS_GROUP.ULYSSES_PG: {_short_repr(saved_u)} -> {_short_repr(cur_u)}")
            pg.ULYSSES_PG = saved_u
        if cur_r is not saved_r:
            leaks.append(f"yunchang.globals.PROCESS_GROUP.RING_PG: {_short_repr(saved_r)} -> {_short_repr(cur_r)}")
            pg.RING_PG = saved_r
