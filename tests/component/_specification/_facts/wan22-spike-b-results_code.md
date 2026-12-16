# Code of the spike B run (wan22-spike-b-results.md)

The script `harness/_temp/spike_wan22.py` as it ran with `--instance b`. Its A mode is the spike A script of
[wan22-spike-a-results_code.md](wan22-spike-a-results_code.md), refactored without a change of behavior; B mode adds
`BLOCKED_PACKAGES`, `cast_weights()`, `DtypeAudit`, `SpikeB` and `_run_b()`.

```python
"""Spikes A and B on Wan2.2: intercept, dump, read back and replay component calls.

Throwaway script of plan Steps 03 and 04 (`_specification/plan/step_03.md`, `step_04.md`). It uses no harness code.
Start it in `xDiT/tests/component/` with torchrun on 8 ranks: `--instance a` (the default; the command of Step
03.4.1) runs spike A, `--instance b` runs spike B.

Each rank of spike A:

1. builds the flags of `wan2_2.default.gfx950` with `num_inference_steps: 5` and the forced settings of TD90, and
   builds and initializes the xDiT runner (Q03.3);
2. hooks the elements of `ELEMENTS` (Q03.1) and calls `run()` once; each hooked call writes
   `<seq>_<element>_<n>.in.pt` (args, kwargs, RNG states) before the call and `<seq>_<element>_<n>.out.pt` (the
   output) after it, into `data/spike/rank<r>/`;
3. reads each call back, replays it in the start order of the calls with the hooks inactive, and compares the result
   with the dumped output bitwise (Q03.5);
4. writes `report.json` with the answers of Step 03.5 into its directory.

Each rank of spike B (Q04.1-Q04.5):

1. blocks the vendor packages before the first `import torch`, sets the fp32 matrix precision of IB10.1, and builds
   and initializes the runner with the flags of A, `attention_backend: sdpa_efficient` and no
   `cross_attention_backend`;
2. casts the weights of `pipe.components` and of the modules outside them to fp32 and calls `run()` once, without
   hooks and without dumps, under the dtype audit of IB30 (`DtypeAudit`);
3. replays the dumped calls of A of its rank, with the inputs cast to fp32, the RNG states of A and the dtype audit
   around each call, and records the deviations of its results from the outputs of A;
4. writes `report_b.json` into the directory of A's dumps of its rank; it changes no file of A.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import hashlib
import inspect
import json
import math
import os
import platform
import re
import resource
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

# Q04.1. The vendor packages of B (IB10.4). A `None` entry in `sys.modules` makes each import of the package, and of
# its submodules, raise `ModuleNotFoundError`, and makes `importlib.util.find_spec()` of the top-level name return
# `None`; `importlib.metadata` still finds the installed distribution (_facts/sys-modules-none-block.md). The block
# must precede the first `import torch`, because torch and the packages that it imports can import these packages.
BLOCKED_PACKAGES = (
    "aiter", "flash_attn", "flash_attn_interface", "flex_block_attn", "sageattention", "sol_attn",
    "transformer_engine", "spas_sage_attn", "flashinfer", "flydsl",
)


def _parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spike A or spike B on Wan2.2 (plan Steps 03 and 04).")
    parser.add_argument("--instance", choices=("a", "b"), default="a")
    return parser.parse_args()


CLI = _parse_cli()
if CLI.instance == "b":
    for _name in BLOCKED_PACKAGES:
        sys.modules[_name] = None

import torch  # noqa: E402  (after the block of the vendor packages)
import torch.distributed as dist  # noqa: E402
import yaml  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_flatten  # noqa: E402

YAML_PATH = Path("/app/.ci/benchmark_configs/wan2_2.yaml")
ENTRY = "wan2_2.default.gfx950"
OVERRIDE_ARGS = {"num_inference_steps": 5}
# TD90 (test_definition.md, section 3.2.2).
FORCED_ARGS = {"warmup_calls": 0, "num_iterations": 1, "use_torch_compile": False}
ELEMENTS = [
    "pipe.transformer",
    "pipe.transformer.blocks[0]",
    "pipe.transformer.blocks[0].attn1",
    "pipe.transformer.blocks[0].attn2",
    "pipe.transformer.blocks[-1]",
    "pipe.transformer_2",
    "pipe.transformer_2.blocks[0]",
    "pipe.transformer_2.blocks[0].attn1",
    "pipe.transformer_2.blocks[0].attn2",
    "pipe.transformer_2.blocks[-1]",
    "pipe.vae.decode",
]
# test_definition.md, section 3.3.4: 4 calls of `transformer`, 6 of `transformer_2`; each block and attention module
# runs once per transformer call. The pipeline decodes once.
EXPECTED_CALLS = {e: {"transformer": 4, "transformer_2": 6, "vae": 1}[e.split(".")[1]] for e in ELEMENTS}
# component_paths.md, section 5.6.3. Elements that the section does not list get "not listed".
EXPECTED_MECHANISM = {
    "pipe": "class_swap",
    "pipe.transformer": "hooks",
    "pipe.transformer.blocks[0]": "hooks",
    "pipe.transformer_2": "hooks",
    "pipe.vae": "hooks",
    "pipe.vae.decode": "attribute_wrapper",
}

# Q04.2: the settings of B that replace (`B_ARGS`) or remove (`B_REMOVED_ARGS`) settings of A (IB80).
B_ARGS = {"attention_backend": "sdpa_efficient"}
B_REMOVED_ARGS = ("cross_attention_backend",)

DATA_ROOT = Path(__file__).resolve().parent / "data" / "spike"
# Step 03.4.1 and Step 04.4 (the user set 20 minutes for this run of B); recorded in the report, because `sys.argv`
# of a worker holds only the script path and its options.
COMMANDS = {
    "a": ("/opt/brr/brr run --gpus 8 -- env HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout --kill-after=60s 20m "
          "torchrun --standalone --nproc_per_node=8 harness/_temp/spike_wan22.py"),
    "b": ("/opt/brr/brr run --gpus 8 -- env HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout --kill-after=60s 20m "
          "torchrun --standalone --nproc_per_node=8 harness/_temp/spike_wan22.py --instance b"),
}


def _exc_text(exc: BaseException) -> str:
    # Keep text, not the exception object: a kept exception keeps the frames and their device tensors alive
    # (_facts/stored-exception-keeps-locals.md).
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def _qualname(obj: object) -> str:
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def _json_float(x: float) -> float | str:
    # Strict JSON (HL160 style): non-finite floats become strings.
    return x if math.isfinite(x) else repr(x)


# ----------------------------------------------------------------------------------------------------------------
# Flags and runner (Q03.3)


def build_flags(instance: str) -> list[str]:
    """Flags of the entry with the override, TD90 and, in B, the settings of B (test_definition.md, section 3.2), by
    the CI rules (test_definition.md, section 3.1.6)."""
    entries = yaml.safe_load(YAML_PATH.read_text())
    entry = next(e for e in entries if isinstance(e, dict) and e.get("name") == ENTRY)
    args = copy.deepcopy(entry.get("args") or {})
    args.update(OVERRIDE_ARGS)
    args.update(FORCED_ARGS)
    if instance == "b":
        args.update(B_ARGS)
        for key in B_REMOVED_ARGS:
            args.pop(key, None)
    flags = ["--model", entry["model"]]
    for key, value in args.items():
        flag = f"--{key}"
        if isinstance(value, bool):
            if value:
                flags.append(flag)
        elif isinstance(value, list):
            if value:
                flags.extend([flag, *(str(v) for v in value)])
        elif isinstance(value, dict):
            if value:
                flags.extend([flag, json.dumps(value)])
        else:
            flags.extend([flag, str(value)])
    return flags


def parse_flags(flags: list[str], instance: str):
    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs

    ns = xFuserArgs.add_runner_args(FlexibleArgumentParser(description="xFuser Arguments")).parse_args(flags)
    # Check after the parse (test_definition.md, sections 3.2.4.1 and 3.2.4.2). `None` is the parser default of a
    # removed setting.
    expected = dict(FORCED_ARGS)
    if instance == "b":
        expected.update(B_ARGS)
        expected.update(dict.fromkeys(B_REMOVED_ARGS))
    for key, value in expected.items():
        if getattr(ns, key) != value:
            raise RuntimeError(f"setting {key}={value!r} did not take effect: {getattr(ns, key)!r}")
    return ns


# ----------------------------------------------------------------------------------------------------------------
# Type descriptions and byte views (Step 03.5.2, Q03.5)


def byte_view(t: torch.Tensor) -> torch.Tensor:
    # Bitwise view of the values in element order (_facts/torch-bitwise-equality.md, fact 2). `.contiguous()` is
    # not enough: a one-element tensor with a stride other than 1 counts as contiguous, and `.view(torch.uint8)`
    # then raises (_facts/byte-view-one-element-stride.md). Wan passes such a `timestep` (`t.expand(1)`).
    x = t.detach().resolve_conj().resolve_neg().reshape(-1)
    if x.stride(0) != 1:
        x = x.clone(memory_format=torch.contiguous_format)
    return x.view(torch.uint8)


def describe(obj: object, groups: dict[int, int], hashes: bool = True) -> dict:
    """Describe the containers and leaves of `obj`.

    `groups` maps the data pointer of each storage met so far to a group number, so that storage sharing between
    the tensors of one call shows as equal `storage_group` values, independent of the addresses. `hashes=False`
    omits the sha256 values, which copy each whole storage to the host; the layout records of B need no values.
    """
    d: dict = {"type": _qualname(obj)}
    if isinstance(obj, torch.Tensor):
        d.update(
            dtype=str(obj.dtype),
            device=str(obj.device),
            layout=str(obj.layout),
            is_nested=obj.is_nested,
            is_quantized=obj.is_quantized,
            shape=list(obj.shape),
            requires_grad=obj.requires_grad,
            is_inference=obj.is_inference(),
            attrs=sorted(vars(obj)) if hasattr(obj, "__dict__") else [],
        )
        if obj.layout == torch.strided and not obj.is_nested and not obj.is_quantized:
            storage = obj.untyped_storage()
            d.update(
                stride=list(obj.stride()),
                storage_offset=obj.storage_offset(),
                storage_nbytes=storage.nbytes(),
                storage_group=groups.setdefault(storage.data_ptr(), len(groups)),
            )
            if hashes:
                d.update(
                    sha256=hashlib.sha256(byte_view(obj).cpu().numpy()).hexdigest(),
                    # FD30.1 requires the whole storage, not only the viewed bytes, to be restored.
                    storage_sha256=hashlib.sha256(
                        torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage).cpu().numpy()
                    ).hexdigest(),
                )
    elif isinstance(obj, torch.nn.Module):
        d["module"] = True
    elif isinstance(obj, (list, tuple)):
        d["items"] = [describe(v, groups, hashes) for v in obj]
    elif isinstance(obj, dict):
        d["items"] = {repr(k): describe(v, groups, hashes) for k, v in obj.items()}
    else:
        text = repr(obj)
        d["repr"] = text if len(text) <= 120 else text[:117] + "..."
    return d


def contains_module(obj: object) -> bool:
    if isinstance(obj, torch.nn.Module):
        return True
    if isinstance(obj, (list, tuple)):
        return any(contains_module(v) for v in obj)
    if isinstance(obj, dict):
        return any(contains_module(v) for v in obj.values())
    return False


def readback_diffs(before: dict, after: dict, path: str = "") -> list[str]:
    """Differences between two `describe()` nodes, recursively."""
    keys = (set(before) | set(after)) - {"items"}
    diffs = [f"{path or '<root>'}: {k}: {before.get(k)!r} != {after.get(k)!r}" for k in sorted(keys)
             if before.get(k) != after.get(k)]
    b_items, a_items = before.get("items"), after.get("items")
    if isinstance(b_items, list) and isinstance(a_items, list) and len(b_items) == len(a_items):
        for i, (b, a) in enumerate(zip(b_items, a_items)):
            diffs += readback_diffs(b, a, f"{path}[{i}]")
    elif isinstance(b_items, dict) and isinstance(a_items, dict) and b_items.keys() == a_items.keys():
        for k in b_items:
            diffs += readback_diffs(b_items[k], a_items[k], f"{path}[{k}]")
    elif b_items != a_items:
        diffs.append(f"{path or '<root>'}: container items differ")
    return diffs


def _walk_pair(expected: object, actual: object, path: str, on_tensor) -> list[dict]:
    """Walk the containers of `expected` and `actual` together and return the records of their differences.

    `on_tensor(expected, actual, where)` returns the records of two tensors of the same type; the walk itself records
    the differences of types, lengths, keys and non-tensor leaves (floats bitwise).
    """
    where = path or "<root>"
    if type(expected) is not type(actual):
        return [{"path": where, "what": f"type {_qualname(expected)} != {_qualname(actual)}"}]
    if isinstance(expected, torch.Tensor):
        return on_tensor(expected, actual, where)
    if isinstance(expected, (list, tuple)):
        if len(expected) != len(actual):
            return [{"path": where, "what": f"length {len(expected)} != {len(actual)}"}]
        return [d for i, (e, a) in enumerate(zip(expected, actual))
                for d in _walk_pair(e, a, f"{path}[{i}]", on_tensor)]
    if isinstance(expected, dict):
        if list(expected) != list(actual):
            return [{"path": where, "what": "keys differ"}]
        return [d for k in expected for d in _walk_pair(expected[k], actual[k], f"{path}[{k!r}]", on_tensor)]
    if isinstance(expected, float):
        same = struct.pack("<d", expected) == struct.pack("<d", actual)
    else:
        same = expected == actual
    return [] if same else [{"path": where, "what": f"{expected!r} != {actual!r}"}]


def _bitwise_tensor(expected: torch.Tensor, actual: torch.Tensor, where: str) -> list[dict]:
    if expected.is_quantized or actual.is_quantized:
        # The byte view of a quantized tensor kills the process (_facts/quantized-byte-view-crash.md).
        return [{"path": where, "what": "quantized tensor; not compared"}]
    if expected.dtype != actual.dtype or expected.shape != actual.shape:
        return [{"path": where, "what": f"{expected.dtype}{list(expected.shape)} != "
                                        f"{actual.dtype}{list(actual.shape)}"}]
    if torch.equal(byte_view(expected), byte_view(actual.to(expected.device))):
        return []
    dev = (expected.detach().double() - actual.detach().to(expected.device).double()).abs().max().item()
    return [{"path": where, "what": "values differ", "max_abs_dev_f64": _json_float(dev)}]


def compare(expected: object, actual: object, path: str = "") -> list[dict]:
    """Bitwise comparison of RL100.6; for each tensor that differs, its maximum absolute deviation in float64."""
    return _walk_pair(expected, actual, path, _bitwise_tensor)


# ----------------------------------------------------------------------------------------------------------------
# Casts, deviations, matrix precision and memory of B (Q04.2-Q04.5)


@functools.lru_cache(maxsize=None)  # The audit calls it for each tensor of each operation.
def less_precise_than_fp32(dtype: torch.dtype) -> bool:
    """The mantissa rule of IB18: floating and complex dtypes with fewer mantissa bits (a larger `eps`) than fp32.
    IB18 exempts only boolean and integer dtypes, so a complex dtype counts by its real part (`complex32`)."""
    if dtype.is_complex:
        dtype = dtype.to_real()
    if not dtype.is_floating_point:
        return False
    try:
        return torch.finfo(dtype).eps > torch.finfo(torch.float32).eps
    except (TypeError, NotImplementedError):
        # Sub-byte floats such as `float4_e2m1fn_x2` have no `finfo`; all of them have fewer bits than fp32.
        return True


def fp32_target(dtype: torch.dtype) -> torch.dtype:
    """The reference dtype for a tensor that `less_precise_than_fp32()` selects: a complex tensor keeps its imaginary
    part (`complex64`), any other becomes `float32`."""
    return torch.complex64 if dtype.is_complex else torch.float32


def cast_to_fp32(obj: object) -> object:
    """The plain cast of the inputs of A (Q04.5, IB18). It keeps neither strides nor storage sharing; the layout
    records of the replays show the effect."""
    if isinstance(obj, torch.Tensor):
        return obj.to(fp32_target(obj.dtype)) if less_precise_than_fp32(obj.dtype) else obj
    if isinstance(obj, tuple):
        return tuple(cast_to_fp32(v) for v in obj)
    if isinstance(obj, list):
        return [cast_to_fp32(v) for v in obj]
    if isinstance(obj, dict):
        return {k: cast_to_fp32(v) for k, v in obj.items()}
    return obj


def _deviation_tensor(expected: torch.Tensor, actual: torch.Tensor, where: str) -> list[dict]:
    rec = {"path": where, "dtype_a": str(expected.dtype), "dtype_b": str(actual.dtype),
           "shape_a": list(expected.shape), "shape_b": list(actual.shape)}
    if expected.shape != actual.shape or expected.numel() == 0:
        rec["what"] = "shapes differ" if expected.shape != actual.shape else "empty"
        return [rec]
    a = expected.detach().to(device=actual.device, dtype=torch.float64)
    b = actual.detach().to(torch.float64)
    a_norm, b_norm = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    diff = b - a
    rec.update(
        max_abs_dev=_json_float(diff.abs().max().item()),
        rel_l2=_json_float((torch.linalg.vector_norm(diff) / a_norm).item()),
        cosine=_json_float((torch.sum(a * b) / (a_norm * b_norm)).item()),
    )
    return [rec]


def deviations(expected: object, actual: object, path: str = "") -> list[dict]:
    """For each tensor of A's output `expected` and B's result `actual`: the dtypes, the sizes, and in float64 the
    maximum absolute deviation, the relative L2 deviation `|b - a|_2 / |a|_2` and the cosine similarity (Q04.5)."""
    return _walk_pair(expected, actual, path, _deviation_tensor)


def _dtype_counts(module: torch.nn.Module) -> dict:
    """Counts of the parameters and the buffers of `module` by dtype, and of those that are inference tensors."""
    counts: dict = {}
    for kind, tensors in (("parameters", module.parameters()), ("buffers", module.buffers())):
        by_dtype: dict[str, int] = {}
        inference = 0
        for t in tensors:
            by_dtype[str(t.dtype)] = by_dtype.get(str(t.dtype), 0) + 1
            inference += t.is_inference()
        counts[kind] = {"dtypes": by_dtype, "inference_tensors": inference}
    return counts


def _cast_module(module: torch.nn.Module, seen: set[int]) -> dict:
    """Cast the parameters and buffers less precise than fp32 of `module` to `fp32_target()` in place (Q04.3); return the
    record of the module. `seen` holds the ids of the tensors already met, so a shared tensor is cast once."""
    # "before_cast", not "after_load": a module outside the components can hold a component, cast already.
    entry = {"type": _qualname(module), "before_cast": _dtype_counts(module), "cast": 0}
    for t in [*module.parameters(), *module.buffers()]:
        if id(t) in seen:
            continue
        seen.add(id(t))
        if less_precise_than_fp32(t.dtype):
            # `initialize()` runs under `inference_mode()`, so the weights are inference tensors. A cast of an
            # inference tensor outside that mode succeeds, but the new tensor has no version counter, and each
            # later forward raises (_facts/inference-param-cast-outside.md). The cast thus keeps the mode of t.
            with torch.inference_mode(t.is_inference()):
                t.data = t.data.to(fp32_target(t.dtype))
            entry["cast"] += 1
    entry["after_cast"] = _dtype_counts(module)
    return entry


def _plain_attribute_tensors(name: str, module: torch.nn.Module, scanned: set[int]) -> list[dict]:
    """The tensors in `vars(m)` of the submodules `m` of `module` that are not in `scanned` (ids), which it extends."""
    # Parameters and buffers live in `_parameters` and `_buffers`, so each tensor in `vars(m)` is a plain attribute,
    # which the cast does not reach.
    found = []
    for module_name, m in module.named_modules():
        if id(m) in scanned:
            continue
        scanned.add(id(m))
        found += [{"where": f"{name}.{module_name}.{attr}" if module_name else f"{name}.{attr}",
                   "dtype": str(value.dtype), "shape": list(value.shape), "device": str(value.device)}
                  for attr, value in vars(m).items() if isinstance(value, torch.Tensor)]
    return found


def modules_outside_components(model: object, components: dict) -> list[tuple[str, torch.nn.Module]]:
    """The modules that the walk of Q04.3 (Step 04.8.3.2) finds and that no module of `components` reaches.

    The walk is that of `_set_eval_mode()` of the xDiT runner (base_model.py:608-640): the attributes of `model` and
    of its attribute objects, two levels deep. A module that holds a module of `components` stays in the list; the
    cast meets each tensor once, so the shared tensors are not cast twice.
    """
    reached = {id(m) for c in components.values() if isinstance(c, torch.nn.Module) for m in c.modules()}
    candidates = []
    for name, value in vars(model).items():
        if isinstance(value, torch.nn.Module):
            candidates.append((name, value))
        elif isinstance(getattr(value, "__dict__", None), dict):
            candidates.extend((f"{name}.{sub_name}", sub_value) for sub_name, sub_value in vars(value).items()
                              if isinstance(sub_value, torch.nn.Module))
    found, ids = [], set()
    for name, module in candidates:
        if id(module) not in reached and id(module) not in ids:
            ids.add(id(module))
            found.append((name, module))
    return found


def cast_weights(model: object) -> dict:
    """Q04.3: cast the weights of the modules of `model.pipe.components` and of the modules outside them to the
    reference dtype (`fp32_target()`) in place, and record their dtype counts and the tensors that are plain attributes."""
    seen: set[int] = set()
    scanned: set[int] = set()
    components = model.pipe.components
    rec: dict = {"components": {}, "outside_components": {}, "non_module_components": {},
                 "plain_attribute_tensors": []}
    for name, component in components.items():
        if not isinstance(component, torch.nn.Module):
            rec["non_module_components"][name] = _qualname(component)
            continue
        rec["components"][name] = _cast_module(component, seen)
        rec["plain_attribute_tensors"] += _plain_attribute_tensors(name, component, scanned)
    for name, module in modules_outside_components(model, components):
        rec["outside_components"][name] = _cast_module(module, seen)
        rec["plain_attribute_tensors"] += _plain_attribute_tensors(name, module, scanned)
    return rec


# The known limits of `DtypeAudit` (known_limitations.md, section "The dtype audit of B is partial and never fails a
# case"); the report and the summary carry them, so that an empty audit result is not read as a full proof.
AUDIT_LIMITS = (
    "kernels that bypass the PyTorch dispatcher (for example Triton kernels launched from Python) are not seen",
    "under torch.inference_mode() a composite operation (for example aten::linear) is seen as one operation, "
    "not the operations inside it",
    "operations that the code under test runs in its own threads are not seen (the audit is thread-local)",
)


class DtypeAudit(TorchDispatchMode):
    """The dtype audit of IB30 (Q04.7) for one scope: the run of B or one replay call.

    It records, and does not stop anything: the count of all operations (so that an empty result shows that the
    audit was active), each operation with a floating tensor less precise than fp32 among its inputs and outputs,
    and each operation outside the `aten` namespace. Only operations that go through the dispatcher are seen.
    """

    def __init__(self) -> None:
        super().__init__()
        self.operations = 0
        self.imprecise: dict[str, dict] = {}
        self.non_aten: dict[str, int] = {}
        self.errors: list[str] = []
        self.error_count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        self.operations += 1
        try:  # The audit records and never stops the code under test (Q04.7).
            name = func.name() if hasattr(func, "name") else str(func)
            if getattr(func, "namespace", None) != "aten":
                self.non_aten[name] = self.non_aten.get(name, 0) + 1
            low = {str(t.dtype) for t in tree_flatten((args, kwargs, out))[0]
                   if isinstance(t, torch.Tensor) and less_precise_than_fp32(t.dtype)}
            if low:
                entry = self.imprecise.setdefault(name, {"count": 0, "dtypes": []})
                entry["count"] += 1
                entry["dtypes"] = sorted(set(entry["dtypes"]) | low)
        except Exception as exc:
            self.error_count += 1
            if len(self.errors) < 10:  # Text only (_facts/stored-exception-keeps-locals.md); bounded.
                self.errors.append(f"{func}: {type(exc).__name__}: {exc}")
        return out

    def record(self) -> dict:
        return {"operations": self.operations, "imprecise": self.imprecise, "non_aten": self.non_aten,
                "error_count": self.error_count, "errors": self.errors}


def set_fp32_matrix_precision() -> None:
    """IB10.1 (Q04.2): full fp32 matrix precision, before the build of the runner."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def matrix_precision() -> dict:
    # Recorded at several points, because xDiT code could change the settings that `set_fp32_matrix_precision()` set.
    return {"cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def memory_point() -> dict:
    """Q04.4: the device peaks since the last point, and the free and total device memory; resets the peaks."""
    free, total = torch.cuda.mem_get_info()
    point = {"max_memory_allocated": torch.cuda.max_memory_allocated(),
             "max_memory_reserved": torch.cuda.max_memory_reserved(), "free": free, "total": total}
    torch.cuda.reset_peak_memory_stats()
    return point


# ----------------------------------------------------------------------------------------------------------------
# Interception (Q03.3.5, Q03.6)


class Spike:
    """Hooks, dumps and replays of one rank."""

    def __init__(self, rank: int, out_dir: Path) -> None:
        self.rank = rank
        self.out_dir = out_dir
        # The hooks count and dump only while `active` is true: during `run()`, not during the replays.
        self.active = False
        self.seq = 0
        self.counts = {e: 0 for e in ELEMENTS}
        self.calls: list[dict] = []
        self.hook_errors: list[dict] = []
        self.elements: list[dict] = []
        self.replay_targets: dict[str, object] = {}
        # Pre-hook -> forward-hook pairing per module (component_paths.md, section 5.2.3).
        self.stacks: dict[str, list[tuple[dict, BaseException | None]]] = {e: [] for e in ELEMENTS}

    # -- resolution and installation ------------------------------------------------------------------------------

    @staticmethod
    def resolve(root: object, path: str) -> tuple[object, object, str]:
        """Return the owner, the object and the last name of `path`, starting at the runner model `root`."""
        owner, obj, last = None, root, ""
        for name, index in re.findall(r"\.?([A-Za-z_]\w*)|\[(-?\d+)\]", path):
            owner = obj
            if name:
                obj, last = getattr(obj, name), name
            else:
                obj, last = obj[int(index)], ""
        return owner, obj, last

    @staticmethod
    def class_swap_test(obj: object) -> str:
        """Try the class swap of component_paths.md, section 5.3, and undo it at once (section 3.2.2)."""
        cls = type(obj)
        try:
            sub = type(cls)(cls.__name__, (cls,), {"__slots__": (), "__qualname__": cls.__qualname__,
                                                     "__module__": cls.__module__})
            obj.__class__ = sub
        except Exception as exc:
            return f"fails: {type(exc).__name__}: {exc}"
        obj.__class__ = cls
        return "works"

    def install(self, model: object) -> None:
        pipe = model.pipe
        self.elements.append({
            "element": "pipe",
            "type": _qualname(pipe),
            "is_module": isinstance(pipe, torch.nn.Module),
            "mechanism_5_6_3": EXPECTED_MECHANISM["pipe"],
            "class_swap_test": self.class_swap_test(pipe),
            "note": "not hooked (Q03.1); recorded for the rule of component_paths.md, section 3.2",
        })
        _, vae, _ = self.resolve(model, "pipe.vae")
        self.elements.append({
            "element": "pipe.vae",
            "type": _qualname(vae),
            "is_module": isinstance(vae, torch.nn.Module),
            "mechanism_5_6_3": EXPECTED_MECHANISM["pipe.vae"],
            "note": "not hooked (Q03.1)",
        })
        for element in ELEMENTS:
            owner, obj, last = self.resolve(model, element)
            rec = {"element": element, "type": _qualname(obj), "is_module": isinstance(obj, torch.nn.Module),
                   "mechanism_5_6_3": EXPECTED_MECHANISM.get(element, "not listed")}
            if isinstance(obj, torch.nn.Module):
                rec.update(call_rule="object", mechanism="hooks")
                obj.register_forward_pre_hook(self._pre_hook(element), prepend=True, with_kwargs=True)
                obj.register_forward_hook(self._post_hook(element), with_kwargs=True, always_call=True)
                self.replay_targets[element] = obj
            else:
                # Attribute rule (component_paths.md, section 3.2): owner is `__self__` of a bound method,
                # otherwise the object before the element.
                rec["class_swap_test"] = self.class_swap_test(obj)
                if inspect.ismethod(obj):
                    owner = obj.__self__
                wrapped, chain = obj, []
                while wrapped is not None:
                    chain.append(getattr(wrapped, "__qualname__", repr(wrapped)))
                    wrapped = getattr(wrapped, "__wrapped__", None)
                rec.update(call_rule="attribute", mechanism="attribute_wrapper", owner_type=_qualname(owner),
                           in_owner_dict=last in vars(owner), wrapped_chain=chain,
                           signature=str(inspect.signature(obj)))
                wrapper = self._attribute_wrapper(element, obj)
                setattr(owner, last, wrapper)
                rec["wrapper_installed"] = getattr(owner, last) is wrapper
                rec["wrapper_signature_same"] = str(inspect.signature(wrapper)) == rec["signature"]
                # The replay calls the original value, not the attribute (component_paths.md, section 5.7.3).
                self.replay_targets[element] = obj
            rec["agrees_with_5_6_3"] = (rec["mechanism_5_6_3"] == "not listed"
                                        or rec["mechanism_5_6_3"] == rec["mechanism"])
            self.elements.append(rec)

    # -- call start and end ---------------------------------------------------------------------------------------

    def _start(self, element: str, args: tuple, kwargs: dict) -> dict:
        n = self.counts[element]
        self.counts[element] += 1
        seq = self.seq
        self.seq += 1
        stem = f"{seq:03d}_{re.sub(r'[^A-Za-z0-9_.-]', '_', element)}_{n}"
        print(f"rank {self.rank}: call {stem}", flush=True)
        call = {"seq": seq, "element": element, "n": n, "stem": stem, "dumped": False}
        self.calls.append(call)
        try:
            # RL65.3: the inputs are complete only after the device work that writes them ends.
            torch.cuda.synchronize()
        except Exception as exc:
            call["sync_error"] = f"{type(exc).__name__}: {exc}"
            self.hook_errors.append({"stem": stem, "where": "start_sync", "error": _exc_text(exc)})
        try:
            groups: dict[int, int] = {}
            call["inputs"] = {"args": describe(args, groups), "kwargs": describe(kwargs, groups)}
        except Exception as exc:  # Q03.6: the types stay unknown; the dump is still tried.
            call["describe_error"] = f"{type(exc).__name__}: {exc}"
            self.hook_errors.append({"stem": stem, "where": "describe_inputs", "error": _exc_text(exc)})
        try:
            if contains_module((args, kwargs)):
                call["not_dumped"] = "inputs contain an nn.Module (Q03.6)"
                return call
            payload = {
                "element": element,
                "n": n,
                "args": args,
                "kwargs": kwargs,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            }
            path = self.out_dir / f"{stem}.in.pt"
            torch.save(payload, path)
            call["in_file_bytes"] = path.stat().st_size
            call["dumped"] = True
        except Exception as exc:  # Q03.6: record and continue.
            call["dumped"] = False
            call["not_dumped"] = f"{self.out_dir / (stem + '.in.pt')}: {type(exc).__name__}: {exc}"
            self.hook_errors.append({"stem": stem, "where": "start", "error": _exc_text(exc)})
        return call

    def _end(self, call: dict, output: object, raised: BaseException | None) -> None:
        try:
            if raised is not None:
                # RL80.4: a call that raised is not replayed.
                call["raised"] = f"{type(raised).__name__}: {raised}"
                call["dumped"] = False
                return
            torch.cuda.synchronize()  # RL65.1
        except Exception as exc:
            self.hook_errors.append({"stem": call["stem"], "where": "end_sync", "error": _exc_text(exc)})
        try:
            call["output"] = describe(output, {})
        except Exception as exc:  # Q03.6: the types stay unknown; the dump is still tried.
            call["describe_error_output"] = f"{type(exc).__name__}: {exc}"
            self.hook_errors.append({"stem": call["stem"], "where": "describe_output", "error": _exc_text(exc)})
        try:
            if not call["dumped"]:
                return
            path = self.out_dir / f"{call['stem']}.out.pt"
            torch.save({"output": output}, path)
            call["out_file_bytes"] = path.stat().st_size
        except Exception as exc:  # Q03.6: record and continue.
            call["dumped"] = False
            call["not_dumped"] = f"{self.out_dir / (call['stem'] + '.out.pt')}: {type(exc).__name__}: {exc}"
            self.hook_errors.append({"stem": call["stem"], "where": "end", "error": _exc_text(exc)})

    def _pre_hook(self, element: str):
        def hook(module, args, kwargs):
            if not self.active:
                return None
            prior = sys.exc_info()[1]
            try:
                call = self._start(element, args, kwargs)
            except Exception as exc:
                self.hook_errors.append({"element": element, "where": "pre_hook", "error": _exc_text(exc)})
                call = {"element": element, "broken": True}
            self.stacks[element].append((call, prior))
            return None

        return hook

    def _post_hook(self, element: str):
        def hook(module, args, kwargs, output):
            if not self.active or not self.stacks[element]:
                return None
            call, prior = self.stacks[element].pop()
            current = sys.exc_info()[1]
            # torch calls an always_call hook inside its except block when the call raised (section 5.2.4).
            raised = current if current is not None and current is not prior else None
            try:
                if not call.get("broken"):
                    self._end(call, output, raised)
            except Exception as exc:
                self.hook_errors.append({"element": element, "where": "post_hook", "error": _exc_text(exc)})
            return None

        return hook

    def _attribute_wrapper(self, element: str, original):
        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            if not self.active:
                return original(*args, **kwargs)
            try:
                call = self._start(element, args, kwargs)
            except Exception as exc:
                self.hook_errors.append({"element": element, "where": "wrapper_start", "error": _exc_text(exc)})
                call = None
            try:
                result = original(*args, **kwargs)
            except Exception as exc:
                if call is not None:
                    self._end(call, None, exc)
                raise
            if call is not None:
                self._end(call, result, None)
            return result

        return wrapper

    # -- replay (Q03.5, RL100) ------------------------------------------------------------------------------------

    @staticmethod
    def _sync_barrier() -> None:
        torch.cuda.synchronize()
        dist.barrier()

    def replay_all(self, after_each) -> None:
        """Replay all calls in start order; `after_each()` runs after each call, so a later crash keeps results."""
        order = [(c["element"], c["n"]) for c in self.calls]
        gathered: list = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, order)
        self.same_order_on_all_ranks = all(g == order for g in gathered)
        if not self.same_order_on_all_ranks:
            # Lock-step replays of calls with collectives would hang; stop instead.
            raise RuntimeError("the call order differs between ranks; replays skipped")
        for call in self.calls:
            self._replay_one(call)
            after_each()

    def _read_files(self, call: dict, rep: dict):
        """Read the files of a call; return (inputs, outputs) or (None, None) with `not_replayed` set."""
        if not call.get("dumped"):
            rep["not_replayed"] = f"not dumped: {call.get('not_dumped') or call.get('raised')}"
            return None, None
        loaded = []
        for suffix in ("in", "out"):
            path = self.out_dir / f"{call['stem']}.{suffix}.pt"
            try:
                # Under inference mode, as the reads of RL90, so the loaded tensors are inference tensors as in the run.
                with torch.inference_mode():
                    loaded.append(torch.load(path, weights_only=False))
            except Exception as exc:  # Q03.6
                rep["not_replayed"] = f"{path}: {type(exc).__name__}: {exc}"
                return None, None
        return loaded[0], loaded[1]

    def _load(self, call: dict, rep: dict):
        """Read the files of a call back and check them against the descriptions of the run."""
        inputs, outputs = self._read_files(call, rep)
        if inputs is None:
            return None, None
        # Separate tries, so that a failure for the inputs keeps the result for the output.
        try:
            groups: dict[int, int] = {}
            with torch.inference_mode():
                args_desc = describe(inputs["args"], groups)
                kwargs_desc = describe(inputs["kwargs"], groups)
            if "inputs" in call:
                rep["inputs_readback_diffs"] = (readback_diffs(call["inputs"]["args"], args_desc, "args")
                                                + readback_diffs(call["inputs"]["kwargs"], kwargs_desc, "kwargs"))
        except Exception as exc:
            rep["inputs_readback_error"] = f"{type(exc).__name__}: {exc}"
        try:
            with torch.inference_mode():
                out_desc = describe(outputs["output"], {})
            if "output" in call:
                rep["output_readback_diffs"] = readback_diffs(call["output"], out_desc, "output")
        except Exception as exc:
            rep["output_readback_error"] = f"{type(exc).__name__}: {exc}"
        return inputs, outputs

    def _replay_one(self, call: dict) -> None:
        rep: dict = {}
        call["replay"] = rep
        print(f"rank {self.rank}: replay {call['stem']}", flush=True)
        inputs, outputs = self._load(call, rep)
        # A call that some ranks cannot replay is skipped on all ranks: otherwise the ranks that replay it wait in
        # its collectives until the NCCL watchdog ends them.
        ready: list = [None] * dist.get_world_size()
        dist.all_gather_object(ready, inputs is not None)
        if not all(ready):
            rep["skipped_on_all_ranks"] = f"not ready on ranks {[r for r, ok in enumerate(ready) if not ok]}"
            inputs = outputs = None
        # RL100.3: synchronization and barrier also for a call that this rank does not replay.
        self._sync_barrier()
        result = None
        if inputs is not None:
            cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()
            try:
                torch.set_rng_state(inputs["cpu_rng"])
                torch.cuda.set_rng_state(inputs["cuda_rng"])
                start = time.monotonic()
                with torch.inference_mode(), self._audit(rep):
                    result = self.replay_targets[call["element"]](*inputs["args"], **inputs["kwargs"])
                torch.cuda.synchronize()
                rep["seconds"] = round(time.monotonic() - start, 3)
            except Exception as exc:
                rep["exception"] = f"{type(exc).__name__}: {exc}"
                self.hook_errors.append({"stem": call["stem"], "where": "replay", "error": _exc_text(exc)})
                result = None
            finally:
                torch.set_rng_state(cpu_state)
                torch.cuda.set_rng_state(cuda_state)
        self._sync_barrier()
        if inputs is not None and "exception" not in rep:
            try:
                with torch.inference_mode():
                    self._compare(rep, outputs["output"], result)
            except Exception as exc:
                rep["compare_error"] = f"{type(exc).__name__}: {exc}"
                self.hook_errors.append({"stem": call["stem"], "where": "compare", "error": _exc_text(exc)})
        del inputs, outputs, result

    @staticmethod
    def _audit(rep: dict):
        """The context of a replay call: none in A; the dtype audit in B (`SpikeB._audit`)."""
        return contextlib.nullcontext()

    @staticmethod
    def _compare(rep: dict, expected: object, result: object) -> None:
        diffs = compare(expected, result)
        rep["bitwise_equal"] = not diffs
        rep["diffs"] = diffs


class SpikeB(Spike):
    """The replays of the dumps of A in B (Q04.5). B installs no hooks and writes no dumps.

    `calls` holds the calls of A's `report.json` of the same rank, in start order, so `replay_all()` replays them in
    the order of spike A, with its lock step. Each replay reads the files of A, casts the inputs to fp32, uses the
    RNG states of A, and records the deviations of the result of B from the output of A.

    The hook state that `Spike` sets up (`active`, `counts`, `stacks`, `elements`) stays unused, and `hook_errors`
    holds the errors of the replays, so that the replay loop of `Spike` works unchanged.
    """

    def __init__(self, rank: int, out_dir: Path, a_calls: list[dict]) -> None:
        super().__init__(rank, out_dir)
        # The fields that the replay loop reads; the descriptions of A's run stay in A's report.
        keys = ("seq", "element", "n", "stem", "dumped", "not_dumped", "raised")
        self.calls = [{k: c[k] for k in keys if k in c} for c in sorted(a_calls, key=lambda c: c["seq"])]

    def resolve_targets(self, model: object) -> None:
        # Without wrappers in B, the attribute `pipe.vae.decode` is the original value, the replay target of A.
        for element in ELEMENTS:
            self.replay_targets[element] = self.resolve(model, element)[1]

    def _load(self, call: dict, rep: dict):
        # Spike A checked the read-back of these files against the descriptions of its run; B does not repeat it.
        inputs, outputs = self._read_files(call, rep)
        if inputs is None:
            return None, None
        try:
            with torch.inference_mode():
                layouts = {"before_cast": describe({"args": inputs["args"], "kwargs": inputs["kwargs"]}, {},
                                                   hashes=False)}
                inputs = {**inputs, "args": cast_to_fp32(inputs["args"]), "kwargs": cast_to_fp32(inputs["kwargs"])}
                layouts["after_cast"] = describe({"args": inputs["args"], "kwargs": inputs["kwargs"]}, {},
                                                 hashes=False)
            rep["input_layouts"] = layouts
        except Exception as exc:
            rep["not_replayed"] = f"cast of the inputs: {type(exc).__name__}: {exc}"
            self.hook_errors.append({"stem": call["stem"], "where": "cast_inputs", "error": _exc_text(exc)})
            return None, None
        return inputs, outputs

    @staticmethod
    @contextlib.contextmanager
    def _audit(rep: dict):
        audit = DtypeAudit()
        try:
            with audit:
                yield
        finally:
            rep["audit"] = audit.record()

    @staticmethod
    def _compare(rep: dict, expected: object, result: object) -> None:
        rep["deviations"] = deviations(expected, result)


# ----------------------------------------------------------------------------------------------------------------


def _git(directory: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True, text=True, check=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        ).stdout.strip()
    except Exception as exc:
        return f"unknown: {exc}"


def _replay_phase(spike: Spike, report: dict, write_report) -> None:
    dist.barrier()
    start = time.monotonic()
    spike.replay_all(write_report)
    report["same_order_on_all_ranks"] = spike.same_order_on_all_ranks
    report["phases"]["replay_s"] = round(time.monotonic() - start, 1)
    write_report()


def _run_a(runner, input_args: dict, spike: Spike, report: dict, write_report) -> dict:
    """Spike A after `initialize()`: hooked run with dumps, then the replays; returns the summary of the rank."""
    spike.install(runner.model)
    t1 = time.monotonic()
    spike.active = True
    try:
        with torch.inference_mode():
            runner.run(input_args)
    finally:
        spike.active = False
    report["phases"]["run_s"] = round(time.monotonic() - t1, 1)
    write_report()

    _replay_phase(spike, report, write_report)
    return {
        "counts": spike.counts,
        "dumped": sum(bool(c.get("dumped")) for c in spike.calls),
        "bitwise_equal": sum(bool(c.get("replay", {}).get("bitwise_equal")) for c in spike.calls),
        "replayed": sum("bitwise_equal" in c.get("replay", {}) for c in spike.calls),
    }


def _run_b(runner, input_args: dict, spike: SpikeB, report: dict, write_report) -> dict:
    """Spike B after `initialize()` (Q04.3-Q04.5): weight cast, run without hooks, replays of the dumps of A, with
    the memory points of Q04.4; returns the summary of the rank."""
    from xfuser.core.distributed.runtime_state import get_runtime_state

    # The backends that xDiT uses after the build, as evidence for IB80 (Step 04.5.1); `str()`, because a backend is
    # an `AttentionBackendType` member.
    state = get_runtime_state()
    report["attention_backends"] = {"self": str(state.attention_backend),
                                    "cross": str(state.get_cross_attention_backend())}
    memory = report["memory"]
    memory["after_initialize"] = memory_point()
    report["matrix_precision"]["after_initialize"] = matrix_precision()
    t1 = time.monotonic()
    report["weight_cast"] = cast_weights(runner.model)
    torch.cuda.synchronize()  # The time of the cast includes its device work, not only the launches.
    report["phases"]["cast_s"] = round(time.monotonic() - t1, 1)
    memory["after_cast"] = memory_point()
    write_report()

    t2 = time.monotonic()
    audit = DtypeAudit()
    try:
        # Only the run is audited: the work of the script before and after it is not code under test (Q04.7).
        with torch.inference_mode(), audit:
            runner.run(input_args)
    finally:
        report["audit_run"] = audit.record()
    report["phases"]["run_s"] = round(time.monotonic() - t2, 1)
    memory["after_run"] = memory_point()
    report["matrix_precision"]["after_run"] = matrix_precision()
    write_report()

    spike.resolve_targets(runner.model)
    _replay_phase(spike, report, write_report)
    memory["after_replays"] = memory_point()
    write_report()
    replay_audits = [c["replay"]["audit"] for c in spike.calls if "audit" in c.get("replay", {})]
    return {
        "calls_of_a": len(spike.calls),
        "replayed": sum("deviations" in c.get("replay", {}) for c in spike.calls),
        "max_abs_dev": {c["stem"]: [d.get("max_abs_dev") for d in c["replay"]["deviations"]]
                        for c in spike.calls if "deviations" in c.get("replay", {})},
        # IB30 warnings (Q04.7): the imprecise and the non-`aten` operations of the run and of the replays.
        "audit_run": {"operations": report["audit_run"]["operations"],
                      "imprecise": sorted(report["audit_run"]["imprecise"]),
                      "non_aten": sorted(report["audit_run"]["non_aten"]),
                      "error_count": report["audit_run"]["error_count"]},
        "audit_replays": {
            "audited": len(replay_audits),
            "operations": sum(a["operations"] for a in replay_audits),
            "imprecise": sorted({op for a in replay_audits for op in a["imprecise"]}),
            "non_aten": sorted({op for a in replay_audits for op in a["non_aten"]}),
            "error_count": sum(a["error_count"] for a in replay_audits),
        },
    }


def main() -> int:
    rank = int(os.environ["RANK"])
    instance = CLI.instance
    out_dir = DATA_ROOT / f"rank{rank}"
    if instance == "a":
        if out_dir.exists() and any(out_dir.iterdir()):
            # Dumps of two runs must not mix; no script deletes a data directory (harness_tests.md, section 4.5).
            print(f"rank {rank}: {out_dir} is not empty; remove it first", file=sys.stderr)
            return 2
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "report.json"
        spike: Spike = Spike(rank, out_dir)
    else:
        # B replays only the dumps of a complete run of A. It writes its own report and no other file (Step 04.3.3).
        # The report of an earlier run of B goes first, so that a refusal below leaves no old result in place.
        report_path = out_dir / "report_b.json"
        report_path.unlink(missing_ok=True)
        try:
            a_report = json.loads((out_dir / "report.json").read_text())
        except (OSError, ValueError) as exc:
            print(f"rank {rank}: no readable report of A in {out_dir}: {exc}", file=sys.stderr)
            return 2
        if a_report.get("finished") is not True:
            print(f"rank {rank}: the run of A in {out_dir} did not finish", file=sys.stderr)
            return 2
        spike = SpikeB(rank, out_dir, a_report["calls"])
        set_fp32_matrix_precision()

    report: dict = {
        "rank": rank,
        "instance": instance,
        "command": COMMANDS[instance],
        "xdit_commit": _git(Path(__file__).resolve().parent, "rev-parse", "HEAD"),
        "xdit_dirty_xfuser": _git(Path(__file__).resolve().parent, "status", "--porcelain", "--", "../../../../xfuser"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "python": platform.python_version(),
        "TORCH_FORCE_WEIGHTS_ONLY_LOAD": os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD"),
        "phases": {},
    }
    if instance == "b":
        report.update(blocked_packages=list(BLOCKED_PACKAGES), audit_limits=list(AUDIT_LIMITS), memory={},
                      matrix_precision={"before_build": matrix_precision()})

    def write_report() -> None:
        if instance == "a":
            report.update(elements=spike.elements, counts=spike.counts, expected_counts=EXPECTED_CALLS)
        report.update(calls=spike.calls, hook_errors=spike.hook_errors)
        report_path.write_text(json.dumps(report, indent=1, allow_nan=False, default=str))

    try:
        # Inside the `try`, so that the report records an import that the block of B breaks (Step 04.5.1).
        from xfuser.runner import setup_logging, xFuserModelRunner
        import diffusers

        setup_logging()
        report.update(diffusers=diffusers.__version__,
                      diffusers_commit=_git(Path(diffusers.__file__).resolve().parent, "rev-parse", "HEAD"))
        t0 = time.monotonic()  # After the imports and the `git` call, as in spike A, so that the phase times compare.
        flags = build_flags(instance)
        report["flags"] = flags
        ns = parse_flags(flags, instance)
        runner = xFuserModelRunner(vars(ns))
        runner.print_args(vars(ns))
        input_args = runner.preprocess_args(vars(ns))
        runner.initialize(input_args)
        report["phases"]["initialize_s"] = round(time.monotonic() - t0, 1)

        run_phases = _run_a if instance == "a" else _run_b
        summary = {"rank": rank, **run_phases(runner, input_args, spike, report, write_report),
                   "hook_errors": len(spike.hook_errors)}
        gathered: list = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, summary)
        if rank == 0:
            print("SPIKE SUMMARY " + json.dumps(gathered, default=str), flush=True)
            if instance == "b":
                print("AUDIT LIMITS " + json.dumps(AUDIT_LIMITS), flush=True)

        dist.barrier()
        runner.cleanup()
        report["phases"]["total_s"] = round(time.monotonic() - t0, 1)
        report["finished"] = True
    except BaseException as exc:
        report["error"] = _exc_text(exc)
        raise
    finally:
        if instance == "b":
            # Q04.4: the host peak, in KiB on Linux. The block holds if no code replaced the `None` entries (Q04.1).
            report["ru_maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            report["blocked_still_none"] = {name: name in sys.modules and sys.modules[name] is None
                                            for name in BLOCKED_PACKAGES}
        write_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
```
