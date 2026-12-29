"""Fit the power law of a VAE's clean latents, which plans the stages of Spectral Progressive Diffusion.

Reads sampler cells from capture_spd_latents.py on CPU and prints the ``amplitude`` and ``beta`` of
``PowerLaw`` as JSON: the mean power per DCT coefficient is ``amplitude * w**-beta``, with ``w`` in
cycles per image side and unit noise variance. ``captures`` has the fit of every capture alone;
compare them to see how well one law covers the captured prompts and sizes.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from xfuser.core.spectral_progressive_diffusion import dct_2d

LOWEST_CYCLES = 2.0  # below it a shell holds a few coefficients and shows the layout, not the detail


def shell_power(cells):
    """Frequency (cycles per side) and mean power of every shell of DCT coefficients up to the grid's limit."""
    h, w = cells.shape[-2:]
    power = dct_2d(cells.double()).square().flatten(0, -3).mean(0)
    # Coefficient k along an axis has k / 2 cycles per side.
    cycles = torch.hypot(torch.arange(h).double()[:, None], torch.arange(w).double()[None]) / 2
    shells = cycles.round().long()
    keep = (cycles >= LOWEST_CYCLES) & (cycles <= min(h, w) / 2)
    count = torch.bincount(shells[keep])
    total = torch.bincount(shells[keep], power[keep])
    mean_cycles = torch.bincount(shells[keep], cycles[keep])
    used = count > 0
    return mean_cycles[used] / count[used], total[used] / count[used]


def fit(profiles):
    """Least-squares line through log power over log frequency; every octave weighs the same."""
    x = torch.cat([cycles.log() for cycles, _ in profiles])
    y = torch.cat([power.log() for _, power in profiles])
    weight = (-x).exp()  # shells are evenly spaced in frequency
    mean_x, mean_y = ((weight * v).sum() / weight.sum() for v in (x, y))
    slope = (weight * (x - mean_x) * (y - mean_y)).sum() / (weight * (x - mean_x).square()).sum()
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
