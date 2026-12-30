"""Write a torch state dict for the Optimist policy from its Orbax checkpoint.

The Hub repo ``CMU-AIRe/Optimist`` stores ``policy/99999`` as an Orbax tree
(JAX layout). ``xdit run`` on a PyTorch image loads one ``.pt`` file whose
keys match ``OptimistPolicy``. This script is that conversion. It runs on
CPU. It does not download unless ``--download`` is set, and it does not put
the ``.pt`` in the git checkout.

Run it on a machine that has torch, numpy, jax, and orbax-checkpoint. The
xDiT GPU image does not need those packages; point ``model_options.checkpoint``
at the file this script writes.

See ``scripts/optimist/README.md``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

# Orbax imports JAX. Stay off the GPU unless the caller already chose a platform.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

REPO_ID = "CMU-AIRe/Optimist"
REVISION = "6670ff0ff292b6f6ed653d32a97a7099605aa971"
_RUNNER_MODULES = (
    "optimist_blockwise",
    "optimist_modules",
    "optimist_orbax",
    "optimist_joint",
)


def _repo_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
    else:
        root = Path(__file__).resolve().parents[2]
    marker = root / "xfuser" / "model_executor" / "models" / "runner_models" / "optimist_orbax.py"
    if not marker.is_file():
        raise SystemExit(
            f"No Optimist runner modules under {root}. Pass --xdit as the xDiT checkout "
            "that contains xfuser/model_executor/models/runner_models/optimist_orbax.py."
        )
    return root


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _bootstrap(root: Path) -> None:
    """Load the Optimist modules without importing xfuser/__init__.py (that pulls AITER)."""
    packages = [
        "xfuser",
        "xfuser.model_executor",
        "xfuser.model_executor.models",
        "xfuser.model_executor.models.runner_models",
    ]
    for name in packages:
        if name in sys.modules:
            continue
        package = types.ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split(".")))]  # type: ignore[attr-defined]
        sys.modules[name] = package
    runner = root / "xfuser" / "model_executor" / "models" / "runner_models"
    for module_name in _RUNNER_MODULES:
        qualified = f"xfuser.model_executor.models.runner_models.{module_name}"
        if qualified not in sys.modules:
            _load(qualified, runner / f"{module_name}.py")


def _download(cache_dir: Path, revision: str) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required for --download") from exc
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading {REPO_ID}@{revision} into {cache_dir}", flush=True)
    path = snapshot_download(
        REPO_ID,
        revision=revision,
        cache_dir=str(cache_dir),
    )
    print(f"snapshot {path}", flush=True)
    return Path(path)


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint",
        help="Orbax directory. A snapshot root, policy/99999, or policy/99999/params all work.",
    )
    source.add_argument(
        "--download",
        action="store_true",
        help=f"Download {REPO_ID} at --revision into --cache-dir, then convert policy/99999.",
    )
    parser.add_argument("--revision", default=REVISION, help="Hub revision used with --download.")
    parser.add_argument(
        "--cache-dir",
        help="Hub cache directory for --download (the node's shared hub, not a home directory).",
    )
    parser.add_argument("--out", required=True, help="Destination .pt. A sibling .manifest.json is written too.")
    parser.add_argument("--xdit", help="xDiT checkout. Default: two directories above this script.")
    parser.add_argument("--force", action="store_true", help="Replace an existing --out file.")
    args = parser.parse_args()
    if args.download and not args.cache_dir:
        parser.error("--download requires --cache-dir")
    out = Path(args.out).expanduser()
    if out.suffix != ".pt":
        parser.error("--out must end in .pt")
    if out.exists() and not args.force:
        parser.error(f"{out} exists. Pass --force to replace it.")
    return args


def main() -> None:
    args = _parse()
    import torch

    root = _repo_root(args.xdit)
    _bootstrap(root)
    from xfuser.model_executor.models.runner_models.optimist_joint import OptimistArch, build_optimist_policy
    from xfuser.model_executor.models.runner_models.optimist_orbax import (
        load_orbax_policy_params,
        map_orbax_to_torch_state_dict,
        resolve_params_dir,
        validate_torch_state_dict,
    )

    if args.download:
        checkpoint = _download(Path(args.cache_dir).expanduser(), args.revision)
    else:
        checkpoint = Path(args.checkpoint).expanduser()
    params = resolve_params_dir(checkpoint)
    print(f"JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')} restoring {params}", flush=True)
    flat = load_orbax_policy_params(params)
    print(f"leaves={len(flat)}", flush=True)
    with torch.device("meta"):
        policy = build_optimist_policy(OptimistArch())
    mapped = validate_torch_state_dict(policy, map_orbax_to_torch_state_dict(policy, flat))
    cpu = {
        key: value.detach().to(device="cpu") if isinstance(value, torch.Tensor) else value
        for key, value in mapped.items()
    }
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    print(f"writing {partial}", flush=True)
    torch.save(cpu, partial)
    os.replace(partial, out)
    dtypes = sorted({str(value.dtype) for value in cpu.values() if isinstance(value, torch.Tensor)})
    manifest = {
        "repo_id": REPO_ID,
        "revision": args.revision if args.download else None,
        "orbax_params": str(params),
        "leaves": len(flat),
        "keys": len(cpu),
        "dtypes": dtypes,
        "bytes": out.stat().st_size,
        "out": str(out),
        "layout": (
            "Torch state dict of policy/99999 for OptimistPolicy. "
            "Linear kernels are transposed from JAX (in, out) to torch (out, in). "
            "pdd_heads/kernel is not transposed. Values are the Orbax leaves."
        ),
    }
    manifest_path = out.with_name(out.name + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out} keys={len(cpu)} bytes={out.stat().st_size}", flush=True)
    print(f"wrote {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
