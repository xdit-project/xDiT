"""Fit the power law of a VAE's clean latents, which plans the stages of Spectral Progressive Diffusion.

Reads sampler cells from capture_spd_latents.py on CPU and prints the ``amplitude`` and ``beta`` of
``PowerLaw`` as JSON: the mean power per DCT coefficient is ``amplitude * f**-beta``, with ``f`` in
cycles per full-grid cell and unit noise variance. ``captures`` has the fit of every capture alone;
compare them to see how well one law covers the captured prompts, sizes and aspect ratios.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from xfuser.core.spectral_progressive_diffusion import dct_2d

LOWEST_FREQUENCY = 0.03  # cycles per cell; below it shells reflect composition rather than detail
LOWEST_CYCLES = 2.0  # also skip shells with fewer than two cycles across the short axis


def shell_power(cells):
    """Frequency (cycles per cell) and mean power of every shell of DCT coefficients up to 0.5."""
    h, w = cells.shape[-2:]
    power = dct_2d(cells.double()).square().flatten(0, -3).mean(0)
    # Coefficient k along an axis of length n has k / (2 * n) cycles per cell.
    frequency = torch.hypot(
        torch.arange(h).double()[:, None] / (2 * h),
        torch.arange(w).double()[None] / (2 * w),
    )
    bins = min(h, w)
    shells = (frequency * bins).round().long()
    lowest = max(LOWEST_FREQUENCY, LOWEST_CYCLES / bins)
    keep = (frequency >= lowest) & (frequency <= 0.5)
    count = torch.bincount(shells[keep])
    total = torch.bincount(shells[keep], power[keep])
    mean_frequency = torch.bincount(shells[keep], frequency[keep])
    used = count > 0
    return mean_frequency[used] / count[used], total[used] / count[used]


def fit(profiles):
    """Least-squares line through log power over log frequency; every capture and octave weighs the same."""
    xs, ys, weights = [], [], []
    for frequency, power in profiles:
        if frequency.numel() == 0:
            raise ValueError("capture has no frequency shells in the fitting range")
        if not (torch.isfinite(frequency).all() and (frequency > 0).all()):
            raise ValueError("capture has non-finite or non-positive shell frequencies")
        if not (torch.isfinite(power).all() and (power > 0).all()):
            raise ValueError("capture has non-finite or non-positive shell power")
        x, y = frequency.log(), power.log()
        weight = (-x).exp()  # shells are evenly spaced in frequency
        xs.append(x)
        ys.append(y)
        weights.append(weight / weight.sum())
    if not xs:
        raise ValueError("at least one capture profile is required to fit a power law")
    x, y, weight = torch.cat(xs), torch.cat(ys), torch.cat(weights)
    mean_x, mean_y = ((weight * v).sum() / weight.sum() for v in (x, y))
    denom = float((weight * (x - mean_x).square()).sum())
    if not math.isfinite(denom) or denom <= 0.0:
        raise ValueError("at least two distinct frequency shells are required to fit a power law")
    slope = (weight * (x - mean_x) * (y - mean_y)).sum() / denom
    error = y - mean_y - slope * (x - mean_x)
    return {
        "amplitude": math.exp(mean_y - slope * mean_x),
        "beta": -float(slope),
        "rms_log_error": float(((weight * error.square()).sum() / weight.sum()).sqrt()),
    }


def load_cells(path):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("representation") != "sampler_cells":
        raise ValueError(f"{path} holds no sampler cells of capture_spd_latents.py")
    if record["terminal_sigma"] != 0:
        raise ValueError(f"{path} ends at sigma {record['terminal_sigma']}; the fit needs clean latents")
    cells = record["cells"]
    if record["excluded_frames"]:
        keep = [frame for frame in range(cells.shape[2]) if frame not in record["excluded_frames"]]
        cells = cells[:, :, keep]
    return cells


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("captures", nargs="+", type=Path, help="sampler_cells_*.pt files of capture_spd_latents.py")
    args = parser.parse_args(argv)
    captures, profiles = [], []
    for path in args.captures:
        cells = load_cells(path)
        profiles.append(shell_power(cells))
        captures.append({"path": str(path), "grid": list(cells.shape[-2:]), **fit(profiles[-1:])})
    print(json.dumps({**fit(profiles), "captures": captures}, indent=2))


if __name__ == "__main__":
    main()
