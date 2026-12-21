"""EmpiricalSpectrum: band-midpoint power law with refused, unmeasured inputs."""

import math

import pytest

from xfuser.core.spectral_progressive_diffusion import EmpiricalSpectrum

# P = f^-2 * (N / 100)^-1, with f = cutoff + 1 / (2 min(H, W)) cycles per cell.
LAW = dict(name="test", log_amplitude=math.log(100.0), beta=2.0, gamma=-1.0, frequency_range=(0.08, 0.45))


@pytest.mark.parametrize(
    "cutoff, full_hw, expected",
    [
        (0.15, (10, 10), 25.0),  # f = 0.2, N = 100: area factor 1
        (0.2, (10, 40), 4.0),  # f = 0.25 (midpoint uses the shorter axis), N = 400: factor 1/4
        (0.2, (40, 10), 4.0),
    ],
)
def test_power_follows_the_law_at_the_band_midpoint(cutoff, full_hw, expected):
    assert EmpiricalSpectrum(**LAW)(cutoff, full_hw) == pytest.approx(expected, rel=1e-12)


def test_amplitude_scales_power_and_floor_bounds_the_amplitude():
    plain = EmpiricalSpectrum(**LAW)
    lifted = EmpiricalSpectrum(**{**LAW, "log_amplitude": LAW["log_amplitude"] + math.log(1.5)})
    floored = EmpiricalSpectrum(**{**LAW, "log_amplitude_floor": 0.0})

    assert lifted(0.15, (20, 10)) == pytest.approx(1.5 * plain(0.15, (20, 10)), rel=1e-12)
    assert plain(0.15, (20, 10)) == pytest.approx(25.0 * 0.5, rel=1e-12)  # f = 0.2, N = 200: factor 1/2
    assert floored(0.15, (20, 10)) == pytest.approx(25.0, rel=1e-12)  # floor 1 replaces 1/2
    assert floored(0.15, (5, 10)) == pytest.approx(32.0, rel=1e-12)  # f = 0.25, N = 50: factor 2 stays


@pytest.mark.parametrize(
    "spectrum, cutoff, full_hw, match",
    [
        (LAW, 0.02, (10, 10), "0.08-0.45 cycles per cell"),  # f = 0.07
        (LAW, 0.41, (10, 10), "0.08-0.45 cycles per cell"),  # f = 0.46
        ({**LAW, "area_range": (100, 400)}, 0.15, (10, 9), "100-400 latent cells"),
        ({**LAW, "area_range": (100, 400)}, 0.15, (21, 20), "100-400 latent cells"),
        (LAW, math.nan, (10, 10), "cutoff"),
        (LAW, 0.15, (0, 10), "full_hw"),
        (LAW, 0.15, (10.5, 10), "full_hw"),
        (LAW, 0.15, (True, 10), "full_hw"),
    ],
)
def test_unmeasured_or_invalid_inputs_are_refused(spectrum, cutoff, full_hw, match):
    with pytest.raises(ValueError, match=match):
        EmpiricalSpectrum(**spectrum)(cutoff, full_hw)


@pytest.mark.parametrize(
    "change",
    [
        {"frequency_range": (0.45, 0.08)},
        {"frequency_range": (0.0, 0.45)},
        {"area_range": (400, 100)},
        {"log_amplitude": math.inf},
        {"log_amplitude_floor": math.nan},
    ],
)
def test_invalid_coefficients_are_refused_at_definition(change):
    with pytest.raises(ValueError):
        EmpiricalSpectrum(**{**LAW, **change})
