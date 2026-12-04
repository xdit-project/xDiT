"""Run the existing runner and retain the sampler cells of each eligible base call for SPD calibration.

Run from the checkout with torchrun. Every call to the runner's primary pipeline
is observed on its native step boundary without SPD: the
prepared noise and the state after the last native step, both converted to integration cells
with the runner's SPD integration at its full grid. Refiners, upsamplers, decoders and audio stay
native and unobserved. Each call writes ``sampler_cells_dp<rank>_call<ordinal>.pt`` (representation
``sampler_cells``, read by analyze_spd_spectra.py) on the source rank of its model replica.
Capture adds device-to-CPU copies and serialization; these runs are not performance results.
"""

import subprocess
from contextlib import contextmanager
from pathlib import Path

import diffusers
import torch

import xfuser
from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
from xfuser.core.spectral_progressive_diffusion.hooks import observe_native_steps, override
from xfuser.runner import xFuserModelRunner, setup_logging

CHECKOUT = Path(__file__).resolve().parents[2]


def parse_arguments(argv=None):
    """Runner arguments and the frame exclusions; refuse runs whose calls are not one measured baseline call."""
    parser = xFuserArgs.add_runner_args(FlexibleArgumentParser(description=__doc__))
    parser.add_argument(
        "--exclude_frames",
        type=int,
        nargs="*",
        default=[],
        help="Diagnostic only: latent frame indices the analysis drops from cells and noise cells (default none).",
    )
    args = vars(parser.parse_args(argv))
    exclude_frames = args.pop("exclude_frames")
    refusals = {
        "use_spd": "captures the native baseline; drop --use_spd",
        "use_torch_compile": "does not support --use_torch_compile; its warmup calls are not samples",
        "warmup_calls": "needs --warmup_calls 0; warmup calls would be captured",
        "determinism_check": "does not support --determinism_check",
        "profile": "is a calibration run; profiling requires the normal runner",
        "profile_capture_phase": "is a calibration run; profiling requires the normal runner",
        "cache_method": "requires uncached generation; drop --cache_method",
        "use_teacache": "requires uncached generation; drop --use_teacache",
        "use_fbcache": "requires uncached generation; drop --use_fbcache",
        "batch_size": "requires one unbatched prompt per run",
    }
    for key, reason in refusals.items():
        if args[key]:
            parser.error(f"sampler-cell capture {reason}")
    if args["num_iterations"] != 1:
        parser.error("sampler-cell capture needs --num_iterations 1")
    if args["pipefusion_parallel_degree"] > 1:
        parser.error("sampler-cell capture does not support PipeFusion")
    if any(index < 0 for index in exclude_frames) or len(set(exclude_frames)) != len(exclude_frames):
        parser.error(f"--exclude_frames needs unique non-negative frame indices, got {exclude_frames}")
    return args, exclude_frames


def copy_to_cpu(tensor):
    """A CPU copy that later in-place updates of the native state cannot change."""
    return tensor.detach().to("cpu", copy=True)


def observe_call(model, pipe, kwargs, exclude_frames):
    """Call the native pipeline and return its output and the sampler-cell record.

    The runner's ``spd_integration`` supplies the full grid, cell conversion, divisors and native
    boundary (callbacks or modular blocks); its hooks are not entered and nothing is planned.
    Conversions run on every rank (some gather across ranks).
    """
    integration = model.spd_integration
    if integration is None:
        raise ValueError(f"{type(model).__name__} has no SPD integration; sampler-cell capture is not supported")
    if kwargs.get("latents") is not None:
        raise ValueError("sampler-cell capture records the native noise draw; pass no latents")
    full_grid = integration["full_grid"]
    to_cells = integration.get("to_cells", lambda target, latents, grid: latents)
    blocks = integration.get("blocks")
    seen = {"done": 0}

    def sigmas():
        return seen["target"].scheduler.sigmas

    def arguments(target, values):
        seen["target"] = target
        seen["grid"] = tuple(full_grid(target, values))
        seen["boundary"] = "modular_blocks" if blocks else "callback_on_step_end"

    def prepared(target, latents):
        seen["noise_cells"] = copy_to_cpu(to_cells(target, latents, seen["grid"]))

    def stepped(target, done, latents):
        seen["done"] = done
        if done == len(sigmas()) - 1:
            seen["cells"] = copy_to_cpu(to_cells(target, latents, seen["grid"]))

    with observe_native_steps(
        pipe,
        kwargs,
        arguments=arguments,
        prepared=prepared,
        stepped=stepped,
        blocks=blocks,
    ) as call_kwargs:
        output = pipe(**call_kwargs)

    schedule = copy_to_cpu(torch.as_tensor(sigmas()))
    if "cells" not in seen or seen["done"] != len(schedule) - 1:
        raise RuntimeError(
            f"sampler-cell capture saw {seen['done']} of {len(schedule) - 1} native steps; the call stopped early"
        )
    cells = seen["cells"]
    frames = cells.shape[2] if cells.dim() == 5 else 1
    if any(index >= frames for index in exclude_frames) or len(exclude_frames) >= frames:
        raise ValueError(f"--exclude_frames {exclude_frames} must leave some of the {frames} latent frames")
    target = seen["target"]
    scheduler = target.scheduler
    timesteps = getattr(scheduler, "timesteps", None)
    return output, {
        "representation": "sampler_cells",
        "cells": cells,
        "noise_cells": seen["noise_cells"],
        "grid": list(seen["grid"]),
        "divisors": list(integration.get("divisors", (2, 2))),
        "terminal_sigma": float(schedule[-1]),
        "excluded_frames": list(exclude_frames),
        "steps_observed": seen["done"],
        "boundary": seen["boundary"],
        "solver": integration["solver"],
        "sigmas": schedule,
        "timesteps": None if timesteps is None else copy_to_cpu(torch.as_tensor(timesteps)),
        "scheduler_class": type(getattr(scheduler, "module", scheduler)).__name__,
        "scheduler_config": dict(getattr(scheduler, "config", {})),
        "runner_class": type(model).__name__,
        "pipeline_class": type(target).__name__,
        "to_cells": f"{to_cells.__module__}.{to_cells.__qualname__}",
        "call_arguments": {
            key: value
            for key, value in kwargs.items()
            if isinstance(value, (str, int, float, bool, type(None)))
            or (key in ("prompt", "negative_prompt") and isinstance(value, list))
        },
    }


@contextmanager
def capture_base_calls(model, directory, exclude_frames, provenance):
    """Observe calls to the runner's primary pipeline, one record file each."""
    from xfuser.core.distributed import get_data_parallel_rank, get_model_replica_group, model_parallel_is_initialized

    pipe = model.pipe
    ordinal = 0

    class ObservedPipeline:
        def __getattr__(self, name):
            return getattr(pipe, name)

        def __call__(self, **kwargs):
            nonlocal ordinal
            output, record = observe_call(model, pipe, kwargs, exclude_frames)
            distributed = model_parallel_is_initialized()
            if not distributed or get_model_replica_group().rank_in_group == 0:
                rank = get_data_parallel_rank() if distributed else 0
                path = Path(directory) / f"sampler_cells_dp{rank}_call{ordinal}.pt"
                if path.exists():
                    raise FileExistsError(f"{path} exists; capture into an empty output directory")
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({**record, **provenance, "call_ordinal": ordinal, "dp_rank": rank}, path)
            ordinal += 1
            return output

    with override(model, "pipe", ObservedPipeline()):
        yield
    if ordinal == 0:
        raise RuntimeError(f"{type(model).__name__} made no eligible base call; no sampler cells captured")


def source_revision():
    """xfuser checkout commit and whether its tracked files differ; None when git cannot tell."""

    def git(*command):
        return subprocess.run(["git", "-C", CHECKOUT, *command], capture_output=True, text=True, check=True).stdout

    try:
        return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def main():
    setup_logging()
    args, exclude_frames = parse_arguments()
    imported_package = Path(xfuser.__file__).resolve().parent
    if imported_package != CHECKOUT / "xfuser":
        raise SystemExit(f"set PYTHONPATH={CHECKOUT}; imported xfuser from {imported_package}")
    print(f"SPD capture xfuser: {imported_package}", flush=True)
    runner = xFuserModelRunner(args)
    runner.print_args(args)
    input_args = runner.preprocess_args(args)
    runner.initialize(input_args)
    model = runner.model
    commit, dirty = source_revision()
    vae = getattr(model.pipe, "vae", None)
    provenance = {
        "model": args["model"],
        "checkpoint": model.settings.model_name,
        # The runner does not report the revision it loaded; record the gap instead of guessing one.
        "checkpoint_revision": None,
        "arguments": args,
        "resolved_arguments": {
            key: value
            for key, value in input_args.items()
            if isinstance(value, (str, int, float, bool, type(None))) or key == "prompt"
        },
        "vae_class": None if vae is None else type(vae).__name__,
        "vae_config": None if vae is None else dict(getattr(vae, "config", {})),
        "xfuser_commit": commit,
        "xfuser_dirty": dirty,
        "torch_version": str(torch.__version__),
        "diffusers_version": diffusers.__version__,
    }
    try:
        with capture_base_calls(model, args["output_directory"], exclude_frames, provenance):
            output, timings = runner.run(input_args)
        runner.save(output=output, timings=timings)
    finally:
        runner.cleanup()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
