"""Regression coverage for cutoff and area scaling in the SPD calibration fit."""

import importlib.util
from pathlib import Path

import pytest

from xfuser.core.spectral_progressive_diffusion import numerics


SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "diagnostics" / "fit_spd_spectrum.py"
SPEC = importlib.util.spec_from_file_location("fit_spd_spectrum", SCRIPT)
fitter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fitter)


def test_cutoff_fit_covers_the_large_grid_without_applying_its_area_twice():
    captures = []
    for size, cutoff_power in ((128, 1.0), (256, 4.0)):
        captures.append(
            {
                "file": f"synthetic-{size}",
                "area": size**2,
                "analysis": {
                    "profile": [{"f_mean": f, "channel_max": 100 / f} for f in (0.1, 0.2, 0.3)],
                    "cutoffs": [
                        {
                            "cutoff": 0.25,
                            "band": [0.25, 0.25 + 1 / size],
                            "power": {"channel_max": cutoff_power},
                        }
                    ],
                },
            }
        )

    fit_band = (0.08, 0.45)
    envelope, _ = fitter.fit_envelope(numerics, captures, fit_band, 1.2, fitter.measured_domain(captures, fit_band))

    assert envelope(0.25, (256, 256)) == pytest.approx(4.8)
    assert 1.2 <= envelope(0.25, (128, 128)) < 4.8
