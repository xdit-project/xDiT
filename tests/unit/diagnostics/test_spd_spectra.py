"""CPU tests for scripts/diagnostics/analyze_spd_spectra.py.

Expected spectra come from an explicit cosine-basis construction, not from the
production DCT.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from scripts.diagnostics import analyze_spd_spectra as spectra


def basis(n):
    """Orthonormal DCT-II basis, rows are frequencies."""
    k = torch.arange(n, dtype=torch.float64).view(-1, 1)
    m = torch.arange(n, dtype=torch.float64).view(1, -1)
    rows = torch.cos(math.pi * (2 * m + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    rows[0] /= math.sqrt(2.0)
    return rows


def mode(H, W, ky, kx):
    return torch.outer(basis(H)[ky], basis(W)[kx])


def freq(H, W, ky, kx):
    return math.hypot(ky / (2 * H), kx / (2 * W))


def bin_for(result, f):
    return next(b for b in result["profile"] if b["f_low"] <= f < b["f_high"])


def test_cutoff_band_on_rounded_wan_grid(tmp_path):
    # (0, 52) is the first excluded column of the 70x52 grid; (0, 51) is retained.
    excluded = save_cells(tmp_path, mode(138, 104, 0, 52).view(1, 1, 1, 138, 104), name="a.pt", divisors=[2, 2])
    retained = save_cells(tmp_path, mode(138, 104, 0, 51).view(1, 1, 1, 138, 104), name="b.pt", divisors=[2, 2])

    hit = spectra.analyze(excluded, [0.5], [0.01])["cutoffs"][0]
    miss = spectra.analyze(retained, [0.5], [0.01])["cutoffs"][0]

    assert hit["grid"] == [70, 52] and hit["cutoff"] == pytest.approx(0.25)
    assert hit["band"][1] == pytest.approx(0.25 + 1 / 104)
    assert hit["power"]["mean"] * hit["power"]["coefficients_per_field"] == pytest.approx(1.0, rel=1e-9)
    assert 0.0 < hit["transition_time"]["0.01"]["from_mean"] < 1.0
    assert miss["power"]["mean"] <= 1e-24


def test_zero_clean_power_reports_no_threshold(tmp_path):
    path = save_cells(tmp_path, torch.zeros(1, 2, 2, 16, 16, dtype=torch.float64))

    result = spectra.analyze(path, [0.5], [0.01])

    cutoff = result["cutoffs"][0]
    assert cutoff["power"]["mean"] == 0.0
    assert cutoff["transition_time"]["0.01"] == {"from_mean": None, "from_channel_max": None}


def assert_white(result, fields):
    # Unit white noise gives per-coefficient chi-square(1) power, so a mean over n
    # coefficients has standard deviation sqrt(2/n). |z| <= 5 on at most ~45
    # statistics with n >= 200 keeps the family-wise false-failure rate near 1e-5.
    stats = [b for b in result["profile"]] + [c["power"] for c in result["cutoffs"]]
    checked = 0
    for stat in stats:
        n = stat["coefficients_per_field"] * fields
        if n >= 200:
            assert abs(stat["mean"] - 1.0) <= 5 * math.sqrt(2 / n)
            checked += 1
    assert checked >= 5


def test_rounding_power_bounds_actual_bfloat16_rounding(tmp_path):
    exact = torch.randn(1, 2, 1, 16, 16, generator=torch.Generator().manual_seed(2))
    rounded = exact.to(torch.bfloat16)
    path = save_cells(tmp_path, rounded)

    rounding = spectra.analyze(path, [0.5], [0.01])["capture_rounding_power"]

    error = (rounded.double() - exact.double()).square().mean((0, 2, 3, 4))
    assert 0.0 < error.max().item() <= rounding["mean_coefficient_bound"]
    path = save_cells(tmp_path, exact, name="f32.pt")
    assert spectra.analyze(path, [0.5], [0.01])["capture_rounding_power"] is None


def test_analyze_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.pt"
    path.touch()

    with pytest.raises(SystemExit, match="missing or empty file"):
        spectra.analyze(path, [0.5], [0.01])


@pytest.mark.parametrize("capture", [[], {"representation": "unnormalized_vae_latents"}])
def test_analyze_requires_sampler_cells(tmp_path, capture):
    path = tmp_path / "capture.pt"
    torch.save(capture, path)

    with pytest.raises(SystemExit, match="expected a capture dict with representation 'sampler_cells'"):
        spectra.analyze(path, [0.5], [0.01])


def test_cli_rejects_invalid_tolerance(monkeypatch, tmp_path, capsys):
    argv = ["analyze", "--input", "x.pt", "--output", str(tmp_path / "out.json"), "--scales", "0.5"]
    monkeypatch.setattr("sys.argv", argv + ["--tolerance", "1.0"])

    with pytest.raises(SystemExit):
        spectra.main()
    assert "--tolerance values must be in (0, 1)" in capsys.readouterr().err


def save_cells(tmp_path, cells, noise=None, name="cells.pt", **overrides):
    capture = {
        "representation": "sampler_cells",
        "cells": cells,
        "noise_cells": torch.zeros_like(cells) if noise is None else noise,
        "grid": list(cells.shape[-2:]),
        "divisors": [1, 1],
        "terminal_sigma": 0.0,
        "excluded_frames": [],
        "runner_class": "Runner",
        "checkpoint": "test/checkpoint",
    }
    capture.update(overrides)
    path = tmp_path / name
    torch.save(capture, path)
    return path


def test_fit_rejects_a_discarded_peak_beyond_the_cutoff_band(tmp_path):
    def capture(size, seed, peak=None):
        coefficients = torch.ones((size, size), dtype=torch.float64)
        if peak is not None:
            coefficients[peak] = 100.0
        transform = basis(size)
        cells = (transform.T @ coefficients @ transform)[None, None]
        return save_cells(
            tmp_path,
            cells,
            name=f"capture-{seed}.pt",
            sigmas=torch.linspace(1.0, 0.0, 51),
            steps_observed=50,
            call_arguments={"prompt": f"synthetic {seed}"},
            resolved_arguments={"seed": seed},
        )

    train = [capture(size, seed=size) for size in (32, 48, 64)]
    retained_peak = capture(48, 1, (3, 3))
    discarded_peak = capture(48, 2, (47, 47))
    report = tmp_path / "fit.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.diagnostics.fit_spd_spectrum",
            "--train",
            *map(str, train),
            "--heldout",
            str(retained_peak),
            str(discarded_peak),
            "--scales",
            "0.5",
            "--loo-margin",
            "1.0",
            "--output",
            str(report),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(report.read_text())
    held = {Path(row["file"]): row for row in result["rows"] if row["split"] == "heldout"}
    assert held[retained_peak]["discarded_band_over_envelope"] == pytest.approx(1 / held[retained_peak]["envelope"])
    assert held[discarded_peak]["discarded_band_over_envelope"] > 1
    assert result["gates"]["candidate_passes_numerical_gates"]
    assert result["gates"]["joint_trigger_same_channel_2plus_captures_any_scale"] == {}
    assert not result["gates"]["discarded_bands"]["pass"]
    assert not result["gates"]["candidate_passes_all_gates"]


def test_sampler_cells_recover_planted_power_without_vae_mapping(tmp_path):
    H, W, ky, kx = 8, 12, 3, 5
    path = save_cells(tmp_path, 1.5 * mode(H, W, ky, kx).expand(2, 2, H, W).clone())

    result = spectra.analyze(path, [0.5], [0.01])

    target = bin_for(result, freq(H, W, ky, kx))
    assert target["mean"] * target["coefficients_per_field"] == pytest.approx(2.25, rel=1e-9)
    assert all(b["mean"] <= 1e-20 for b in result["profile"] if b is not target)
    assert result["retained_frames"] == [0]


@pytest.mark.parametrize("divisors, grid, cutoff", [([1, 1], [7, 9], 0.25), ([2, 2], [8, 10], 0.5 * 10 / 18)])
def test_sampler_cells_stage_grid_uses_recorded_divisors(tmp_path, divisors, grid, cutoff):
    # round(0.5 * 14) = 7 and round(0.5 * 18) = 9; multiples of 2 round the 3.5 and 4.5 ties up.
    path = save_cells(tmp_path, torch.zeros(1, 1, 14, 18), divisors=divisors)

    entry = spectra.analyze(path, [0.5], [0.01])["cutoffs"][0]

    assert entry["grid"] == grid and entry["cutoff"] == pytest.approx(cutoff)


def test_sampler_cells_odd_grid_needs_native_divisor(tmp_path):
    cells = torch.zeros(1, 1, 9, 10)

    assert spectra.analyze(save_cells(tmp_path, cells), [0.5], [0.01])["cutoffs"][0]["grid"] == [5, 5]
    with pytest.raises(SystemExit, match="divide"):
        spectra.analyze(save_cells(tmp_path, cells, name="even.pt", divisors=[2, 2]), [0.5], [0.01])


def test_sampler_cells_frame_exclusion_removes_only_chosen_frames(tmp_path):
    H, W, ky, kx = 6, 10, 2, 7
    amplitudes = torch.tensor([1.0, 30.0, 2.0, 3.0], dtype=torch.float64).view(1, 1, 4, 1, 1)
    cells = (amplitudes * mode(H, W, ky, kx)).expand(1, 2, 4, H, W).clone()
    path = save_cells(tmp_path, cells, noise=cells.clone(), excluded_frames=[1])

    result = spectra.analyze(path, [0.5], [0.01])

    target = bin_for(result, freq(H, W, ky, kx))
    count = target["coefficients_per_field"]
    assert result["excluded_frames"] == [1] and result["retained_frames"] == [0, 2, 3]
    assert target["sample_frame_min"] * count == pytest.approx(1.0, rel=1e-9)
    assert target["sample_frame_max"] * count == pytest.approx(9.0, rel=1e-9)
    assert target["mean"] * count == pytest.approx(14.0 / 3, rel=1e-9)
    assert result["noise_power"]["nonzero"]["sample_frame_max"] == pytest.approx(9.0 / (H * W - 1), rel=1e-9)


def test_sampler_cells_white_noise_band_statistics(tmp_path):
    generator = torch.Generator().manual_seed(3)
    shape = (2, 4, 2, 32, 32)
    cells = torch.randn(shape, dtype=torch.float64, generator=generator)
    noise = torch.randn(shape, dtype=torch.float64, generator=generator)

    result = spectra.analyze(save_cells(tmp_path, cells, noise=noise), [0.5], [0.01])

    assert_white(result, fields=2 * 4 * 2)
    measured = result["noise_power"]
    assert_white({"profile": measured["profile"], "cutoffs": []}, fields=2 * 4 * 2)
    n = 32 * 32 - 1
    assert abs(measured["nonzero"]["mean"] - 1.0) <= 5 * math.sqrt(2 / (n * 16))
    assert all(abs(p - 1.0) <= 5 * math.sqrt(2 / (n * 4)) for p in measured["channel_mean"])


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"cells": torch.zeros(2, 8, 8)}, "cells"),
        ({"cells": torch.zeros(1, 1, 8, 8).long()}, "cells"),
        ({"noise_cells": torch.zeros(1, 1, 8, 6)}, "noise_cells"),
        ({"noise_cells": torch.full((1, 1, 8, 8), math.nan)}, "noise_cells"),
        ({"grid": [8, 6]}, "grid"),
        ({"divisors": [0, 1]}, "divisors"),
        ({"divisors": [3, 1]}, "divide"),
        ({"divisors": [True, 1]}, "divisors"),
        ({"terminal_sigma": 0.03}, "terminal_sigma"),
        ({"terminal_sigma": math.nan}, "terminal_sigma"),
        ({"terminal_sigma": None}, "terminal_sigma"),
        ({"excluded_frames": None}, "excluded_frames"),
        ({"excluded_frames": [0]}, "every frame"),
        ({"runner_class": ""}, "runner_class"),
        ({"checkpoint": None}, "checkpoint"),
    ],
)
def test_sampler_cells_refuse_malformed_captures(tmp_path, overrides, match):
    path = save_cells(tmp_path, overrides.pop("cells", torch.zeros(1, 1, 8, 8)), **overrides)

    with pytest.raises(SystemExit, match=match):
        spectra.analyze(path, [0.5], [0.01])


@pytest.mark.parametrize("excluded", [[3], [-1], [1, 1], [True]])
def test_sampler_cells_refuse_invalid_frame_indices(tmp_path, excluded):
    path = save_cells(tmp_path, torch.zeros(1, 1, 3, 8, 8), excluded_frames=excluded)

    with pytest.raises(SystemExit, match="excluded_frames"):
        spectra.analyze(path, [0.5], [0.01])
