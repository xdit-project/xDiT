# Script of wan22-spike-a-results.md

The script `harness/_temp/spike_wan22.py` as it ran ([harness_tests.md](../harness_tests.md): 4.1, deletes `harness/_temp/` when the harness is complete).

```python
"""Spike A on Wan2.2: intercept, dump, read back and replay component calls.

Throwaway script of plan Step 03 (`_specification/plan/step_03.md`). It uses no harness code. Start it in
`xDiT/tests/component/` with the command of plan/step_03.md: 4.1 (torchrun, 8 ranks).

Each rank:

1. builds the flags of `wan2_2.default.gfx950` with `num_inference_steps: 5` and the forced settings of TD90, and
   builds and initializes the xDiT runner (Q03.3);
2. hooks the elements of `ELEMENTS` (Q03.1) and calls `run()` once; each hooked call writes
   `<seq>_<element>_<n>.in.pt` (args, kwargs, RNG states) before the call and `<seq>_<element>_<n>.out.pt` (the
   output) after it, into `data/spike/rank<r>/`;
3. reads each call back, replays it in the start order of the calls with the hooks inactive, and compares the result
   with the dumped output bitwise (Q03.5);
4. writes `report.json` with the answers of plan/step_03.md: 5 into its directory.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

YAML_PATH = Path("/app/.ci/benchmark_configs/wan2_2.yaml")
ENTRY = "wan2_2.default.gfx950"
OVERRIDE_ARGS = {"num_inference_steps": 5}
# TD90 (test_definition_3_2.md: 3.2.2).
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
# test_definition_3_3.md: 3.3.4: 4 calls of `transformer`, 6 of `transformer_2`; each block and attention module
# runs once per transformer call. The pipeline decodes once.
EXPECTED_CALLS = {e: {"transformer": 4, "transformer_2": 6, "vae": 1}[e.split(".")[1]] for e in ELEMENTS}
# component_paths_5.md: 5.6.3. Elements that the section does not list get "not listed".
EXPECTED_MECHANISM = {
    "pipe": "class_swap",
    "pipe.transformer": "hooks",
    "pipe.transformer.blocks[0]": "hooks",
    "pipe.transformer_2": "hooks",
    "pipe.vae": "hooks",
    "pipe.vae.decode": "attribute_wrapper",
}

DATA_ROOT = Path(__file__).resolve().parent / "data" / "spike"
# plan/step_03.md: 4.1; recorded in the report because `sys.argv` of a worker holds only the script path.
COMMAND = ("/opt/brr/brr run --gpus 8 -- env HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout --kill-after=60s 20m "
           "torchrun --standalone --nproc_per_node=8 harness/_temp/spike_wan22.py")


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


def build_flags() -> list[str]:
    """Flags of the entry with the override and TD90, by the CI rules (test_definition_3_1.md: 3.1.6)."""
    entries = yaml.safe_load(YAML_PATH.read_text())
    entry = next(e for e in entries if isinstance(e, dict) and e.get("name") == ENTRY)
    args = copy.deepcopy(entry.get("args") or {})
    args.update(OVERRIDE_ARGS)
    args.update(FORCED_ARGS)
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


def parse_flags(flags: list[str]):
    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs

    ns = xFuserArgs.add_runner_args(FlexibleArgumentParser(description="xFuser Arguments")).parse_args(flags)
    # Check after the parse (test_definition_3_2.md: 3.2.4.1).
    for key, value in FORCED_ARGS.items():
        if getattr(ns, key) != value:
            raise RuntimeError(f"forced setting {key}={value!r} did not take effect: {getattr(ns, key)!r}")
    return ns


# ----------------------------------------------------------------------------------------------------------------
# Type descriptions and byte views (plan/step_03.md: 5.2, Q03.5)


def byte_view(t: torch.Tensor) -> torch.Tensor:
    # Bitwise view of the values in element order (torch-bitwise-equality.md: fact 2). `.contiguous()` is
    # not enough: a one-element tensor with a stride other than 1 counts as contiguous, and `.view(torch.uint8)`
    # then raises (_facts/byte-view-one-element-stride.md). Wan passes such a `timestep` (`t.expand(1)`).
    x = t.detach().resolve_conj().resolve_neg().reshape(-1)
    if x.stride(0) != 1:
        x = x.clone(memory_format=torch.contiguous_format)
    return x.view(torch.uint8)


def describe(obj: object, groups: dict[int, int]) -> dict:
    """Describe the containers and leaves of `obj`.

    `groups` maps the data pointer of each storage met so far to a group number, so that storage sharing between
    the tensors of one call shows as equal `storage_group` values, independent of the addresses.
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
                sha256=hashlib.sha256(byte_view(obj).cpu().numpy()).hexdigest(),
                # FD30.1 requires the whole storage, not only the viewed bytes, to be restored.
                storage_sha256=hashlib.sha256(
                    torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage).cpu().numpy()
                ).hexdigest(),
            )
    elif isinstance(obj, torch.nn.Module):
        d["module"] = True
    elif isinstance(obj, (list, tuple)):
        d["items"] = [describe(v, groups) for v in obj]
    elif isinstance(obj, dict):
        d["items"] = {repr(k): describe(v, groups) for k, v in obj.items()}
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


def compare(expected: object, actual: object, path: str = "") -> list[dict]:
    """Bitwise comparison of RL100.6; for each tensor that differs, its maximum absolute deviation in float64."""
    where = path or "<root>"
    if type(expected) is not type(actual):
        return [{"path": where, "what": f"type {_qualname(expected)} != {_qualname(actual)}"}]
    if isinstance(expected, torch.Tensor):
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
    if isinstance(expected, (list, tuple)):
        if len(expected) != len(actual):
            return [{"path": where, "what": f"length {len(expected)} != {len(actual)}"}]
        return [d for i, (e, a) in enumerate(zip(expected, actual)) for d in compare(e, a, f"{path}[{i}]")]
    if isinstance(expected, dict):
        if list(expected) != list(actual):
            return [{"path": where, "what": "keys differ"}]
        return [d for k in expected for d in compare(expected[k], actual[k], f"{path}[{k!r}]")]
    if isinstance(expected, float):
        same = struct.pack("<d", expected) == struct.pack("<d", actual)
    else:
        same = expected == actual
    return [] if same else [{"path": where, "what": f"{expected!r} != {actual!r}"}]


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
        # Pre-hook -> forward-hook pairing per module (component_paths_5.md: 5.2.3).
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
        """Try the class swap of component_paths_5.md: 5.3, and undo it at once (component_paths_3.md: 3.2."Which rule applies".2)."""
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
            "note": "not hooked (Q03.1); recorded for the rule of component_paths_3.md: 3.2",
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
                # Attribute rule (component_paths_3.md: 3.2): owner is `__self__` of a bound method,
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
                # The replay calls the original value, not the attribute (component_paths_5.md: 5.7.3).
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
            # torch calls an always_call hook inside its except block when the call raised (component_paths_5.md: 5.2.4).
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

    def _load(self, call: dict, rep: dict):
        """Read the files of a call back; return (inputs, outputs) or (None, None) with `not_replayed` set."""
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
        inputs, outputs = loaded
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
                with torch.inference_mode():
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
                    diffs = compare(outputs["output"], result)
                rep["bitwise_equal"] = not diffs
                rep["diffs"] = diffs
            except Exception as exc:
                rep["compare_error"] = f"{type(exc).__name__}: {exc}"
                self.hook_errors.append({"stem": call["stem"], "where": "compare", "error": _exc_text(exc)})
        del inputs, outputs, result


# ----------------------------------------------------------------------------------------------------------------


def _git(directory: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True, text=True, check=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        ).stdout.strip()
    except Exception as exc:
        return f"unknown: {exc}"


def main() -> int:
    rank = int(os.environ["RANK"])
    out_dir = DATA_ROOT / f"rank{rank}"
    if out_dir.exists() and any(out_dir.iterdir()):
        # Dumps of two runs must not mix; no script deletes a data directory (harness_tests.md: 4.5).
        print(f"rank {rank}: {out_dir} is not empty; remove it first", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    from xfuser.runner import setup_logging, xFuserModelRunner
    import diffusers

    setup_logging()
    report: dict = {
        "rank": rank,
        "command": COMMAND,
        "xdit_commit": _git(Path(__file__).resolve().parent, "rev-parse", "HEAD"),
        "xdit_dirty_xfuser": _git(Path(__file__).resolve().parent, "status", "--porcelain", "--", "../../../../xfuser"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "diffusers": diffusers.__version__,
        "diffusers_commit": _git(Path(diffusers.__file__).resolve().parent, "rev-parse", "HEAD"),
        "python": platform.python_version(),
        "TORCH_FORCE_WEIGHTS_ONLY_LOAD": os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD"),
        "phases": {},
    }
    spike = Spike(rank, out_dir)

    def write_report() -> None:
        report.update(elements=spike.elements, counts=spike.counts,
                      expected_counts=EXPECTED_CALLS, calls=spike.calls, hook_errors=spike.hook_errors)
        (out_dir / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False, default=str))

    t0 = time.monotonic()
    try:
        flags = build_flags()
        report["flags"] = flags
        ns = parse_flags(flags)
        runner = xFuserModelRunner(vars(ns))
        runner.print_args(vars(ns))
        input_args = runner.preprocess_args(vars(ns))
        runner.initialize(input_args)
        report["phases"]["initialize_s"] = round(time.monotonic() - t0, 1)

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

        dist.barrier()
        t2 = time.monotonic()
        spike.replay_all(write_report)
        report["same_order_on_all_ranks"] = spike.same_order_on_all_ranks
        report["phases"]["replay_s"] = round(time.monotonic() - t2, 1)
        write_report()

        summary = {
            "rank": rank,
            "counts": spike.counts,
            "dumped": sum(bool(c.get("dumped")) for c in spike.calls),
            "bitwise_equal": sum(bool(c.get("replay", {}).get("bitwise_equal")) for c in spike.calls),
            "replayed": sum("bitwise_equal" in c.get("replay", {}) for c in spike.calls),
            "hook_errors": len(spike.hook_errors),
        }
        gathered: list = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, summary)
        if rank == 0:
            print("SPIKE SUMMARY " + json.dumps(gathered), flush=True)

        dist.barrier()
        runner.cleanup()
        report["phases"]["total_s"] = round(time.monotonic() - t0, 1)
        report["finished"] = True
    except BaseException as exc:
        report["error"] = _exc_text(exc)
        raise
    finally:
        write_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
```
