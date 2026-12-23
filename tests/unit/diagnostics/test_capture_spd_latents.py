"""CLI refusals of scripts/diagnostics/capture_spd_latents.py: every captured call must be one measured baseline call."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "diagnostics" / "capture_spd_latents.py"
_spec = importlib.util.spec_from_file_location("capture_spd_latents", SCRIPT)
capture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(capture)


def test_a_plain_run_parses_with_its_frame_exclusions():
    args, exclude_frames = capture.parse_arguments(["--model", "m", "--exclude_frames", "0", "3"])
    assert exclude_frames == [0, 3] and "exclude_frames" not in args
    assert capture.parse_arguments(["--model", "m"])[1] == []


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--use_spd"], "drop --use_spd"),
        (["--use_torch_compile"], "use_torch_compile"),
        (["--warmup_calls", "1"], "warmup_calls 0"),
        (["--num_iterations", "2"], "num_iterations 1"),
        (["--determinism_check", "1"], "determinism_check"),
        (["--profile"], "profiling"),
        (["--profile_capture_phase"], "profiling"),
        (["--cache_method", "dbcache"], "uncached"),
        (["--use_teacache"], "uncached"),
        (["--use_fbcache"], "uncached"),
        (["--batch_size", "2"], "unbatched"),
        (["--pipefusion_parallel_degree", "2"], "PipeFusion"),
        (["--exclude_frames", "1", "1"], "unique non-negative"),
        (["--exclude_frames", "-1"], "unique non-negative"),
    ],
)
def test_runs_that_are_not_one_baseline_call_are_refused(flags, message, capsys):
    with pytest.raises(SystemExit):
        capture.parse_arguments(["--model", "m", *flags])
    assert message in capsys.readouterr().err
