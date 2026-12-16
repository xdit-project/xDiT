"""`xdit run`: run a request file through a v2 deployment and save outputs and timings."""

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from xfuser.config.v2.schema import DeploymentConfig
from xfuser.core.utils.runner_utils import log
from xfuser.engine.engine import InferenceEngine, StartProfiler, Step
from xfuser.engine.plan import Plan, fresh_session_ids, load_plan
from xfuser.interface.outputs import ModelOutput


def _summarize(timings: List[float]) -> str:
    values = np.asarray(timings)
    return (
        f"mean {values.mean():.4f}s, stdev {values.std():.4f}s, "
        f"p50 {np.percentile(values, 50):.4f}s, p90 {np.percentile(values, 90):.4f}s, "
        f"p99 {np.percentile(values, 99):.4f}s, max {values.max():.4f}s"
    )


def _run_pass(engine: InferenceEngine, plan: Plan, timed: bool) -> tuple:
    """Run every command of ``plan``; return the outputs with their names, and the call times."""
    outputs = []
    timings: List[float] = []
    call = 0
    for entry_index, entry in enumerate(plan.entries):
        commands = entry if isinstance(entry, list) else [entry]
        step_index = 0
        for command in commands:
            result = engine.submit(command)
            if not isinstance(result, ModelOutput):
                continue
            call += 1
            elapsed = result.metadata["time_s"]
            name = f"{entry_index:03d}"
            if isinstance(command, Step):
                name += f"_step{step_index:04d}"
                step_index += 1
            outputs.append((name, result))
            # A call that returns no outputs (for example a session step that only
            # collects history) does not run the model, so it is not timed.
            if timed and len(result):
                timings.append(elapsed)
                status = result.metadata.get("status")
                note = f" ({status})" if status else ""
                log(f"Request {call} processed in {elapsed:.4f} seconds{note}")
    return outputs, timings


def _profiler(engine: InferenceEngine) -> Optional[torch.profiler.profile]:
    """A profiler for this rank when the config asks for one; it starts after the warmup passes."""
    if not engine.config.run.profile:
        return None
    from xfuser.model_executor.models.runner_models.base_model import _profiler_device_activities

    activities = _profiler_device_activities()
    if not torch.cuda.is_available():
        activities = [activity for activity in activities if activity != torch.profiler.ProfilerActivity.CUDA]
    args = engine.args
    profiler = torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=args.profile_wait, warmup=args.profile_warmup, active=args.profile_active, repeat=1
        ),
        record_shapes=True,
        with_stack=args.profile_with_stack,
    )
    engine.attach_profiler(profiler)
    return profiler


def _save_profile(engine: InferenceEngine, profiler, output_directory: Path, keep_error: bool) -> None:
    """Stop the profiler and write its trace; with ``keep_error``, only log a failure to save it."""
    if not engine.profiling:
        return
    try:
        profiler.stop()
        output_directory.mkdir(parents=True, exist_ok=True)
        trace = output_directory / f"profile_trace_rank_{engine.rank}.json.gz"
        profiler.export_chrome_trace(str(trace))
        log(f"Profile trace saved to {trace}", log_from_all_processes=True)
    except Exception as e:
        if not keep_error:
            raise
        log(f"Cannot save the profile trace of rank {engine.rank}: {e}", log_from_all_processes=True)


def run_main(config: DeploymentConfig, request_path: str) -> None:
    engine = InferenceEngine(config)
    engine.initialize()
    output_directory = Path(engine.args.output_directory)
    profiler = _profiler(engine)
    try:
        if engine.rank != 0:
            engine.worker_loop()
        else:
            try:
                _drive(engine, load_plan(request_path, engine.interface), output_directory, profiler is not None)
            finally:
                engine.shutdown()
    except BaseException:
        # Save what the profiler recorded, but report the error of the run.
        _save_profile(engine, profiler, output_directory, keep_error=True)
        raise
    _save_profile(engine, profiler, output_directory, keep_error=False)
    engine.destroy()


def _drive(engine: InferenceEngine, plan: Plan, output_directory: Path, profiling: bool) -> None:
    args = engine.args
    log(f"Request file: {plan.calls()} model calls per pass")
    for warmup in range(args.warmup_calls):
        log(f"Warmup pass {warmup + 1}/{args.warmup_calls}")
        _run_pass(engine, fresh_session_ids(plan), timed=False)

    calls_needed = args.profile_wait + args.profile_warmup + args.profile_active if profiling else 0
    if profiling:
        # The profiler schedule counts the timed calls only, not the warmup passes.
        engine.submit(StartProfiler())
    timings: List[float] = []
    outputs = []
    iteration = 0
    while iteration < args.num_iterations or (profiling and len(timings) < calls_needed):
        iteration += 1
        log(
            f"Running iteration {iteration}/{args.num_iterations}"
            if not profiling
            else f"Running iteration {iteration}"
        )
        # Only the outputs of the last pass are saved; release the previous ones first.
        outputs = []
        outputs, pass_timings = _run_pass(engine, fresh_session_ids(plan), timed=True)
        timings += pass_timings
        if profiling and not pass_timings and iteration >= args.num_iterations:
            log("Stopping profiling passes: the request file produced no timed calls.")
            break

    output_directory.mkdir(parents=True, exist_ok=True)
    stem = engine.model.settings.output_name or "output"
    for name, output in outputs:
        output.save(output_directory, f"{stem}_{name}")
    log(f"Outputs of the last iteration saved to {output_directory}")
    (output_directory / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    if timings:
        log(f"Average time over {len(timings)} calls: {sum(timings) / len(timings):.4f}s")
        log(f"Call times: {_summarize(timings)}")
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 2**30
        log(f"Peak memory allocated on rank 0: {peak:.2f} GiB")
