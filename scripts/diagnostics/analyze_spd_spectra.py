"""Measure clean-latent DCT power from SPD capture files (CPU only, diagnostic).

Input: files written by capture_spd_latents.py. Each latent is mapped to the
scheduler's integration space (unit-variance white noise), transformed with the
orthonormal DCT-II of xfuser.core.spectral_progressive_diffusion, and reported in physical frequency
f = sqrt((k / 2H)^2 + (l / 2W)^2) cycles per full-grid latent cell.

representation "sampler_cells": ``cells`` (final sampler state at terminal sigma
0) and ``noise_cells`` (prepared sampler state) are already integration-space
cells on the SPD grid, so no VAE mapping applies. Stage grids use the recorded
``divisors``; recorded ``excluded_frames`` are removed from both tensors. The
noise power is reported as measured, without a whiteness verdict.

The DC coefficient is excluded (same as per-sample, per-channel centering).
The output is a measurement, not a shipped default. Example:

    python scripts/diagnostics/analyze_spd_spectra.py --input a.pt b.pt \
        --scales 0.5 --tolerance 0.01 --output spectra.json
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from xfuser.core.spectral_progressive_diffusion import dct_2d, retained_cutoff, stage_grids, transition_time

EDGES = np.geomspace(1 / 512, 0.75, 41)  # radial bins in cycles per cell
UNIT_ROUNDOFF = {torch.bfloat16: 2.0**-8, torch.float16: 2.0**-11}


def fail(path, message):
    raise SystemExit(f"{path}: {message}")


def plain(value):
    return list(value) if isinstance(value, (list, tuple)) else value


def int_pair(path, value, name):
    value = plain(value)
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in value)
    ):
        fail(path, f"{name} must be two positive integers, got {value!r}")
    return value


def sampler_cells(path, capture):
    """Return (cells, noise_cells) [B, C, F, H, W] with excluded frames removed, divisors and record fields."""
    cells, noise = capture.get("cells"), capture.get("noise_cells")
    for name, x in (("cells", cells), ("noise_cells", noise)):
        if (
            not isinstance(x, torch.Tensor)
            or not x.is_floating_point()
            or x.dim() not in (4, 5)
            or x.numel() == 0
            or not torch.isfinite(x).all()
        ):
            fail(path, f"{name} must be a non-empty finite floating tensor [B, C, H, W] or [B, C, F, H, W]")
    if noise.shape != cells.shape:
        fail(path, f"noise_cells shape {tuple(noise.shape)} differs from cells shape {tuple(cells.shape)}")
    grid = int_pair(path, capture.get("grid"), "grid")
    divisors = int_pair(path, capture.get("divisors"), "divisors")
    if grid != list(cells.shape[-2:]):
        fail(path, f"grid {grid} differs from cells spatial shape {list(cells.shape[-2:])}")
    if grid[0] % divisors[0] or grid[1] % divisors[1]:
        fail(path, f"divisors {divisors} do not divide grid {grid}")
    sigma = capture.get("terminal_sigma")
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not math.isfinite(sigma):
        fail(path, f"terminal_sigma must be a finite number, got {sigma!r}")
    if sigma != 0:
        fail(path, f"terminal_sigma {sigma} is not 0: the final state still holds noise, so it is not a clean spectrum")
    for key in ("runner_class", "checkpoint"):
        if not isinstance(capture.get(key), str) or not capture[key]:
            fail(path, f"{key} must be a non-empty string, got {capture.get(key)!r}")
    if cells.dim() == 4:
        cells, noise = cells.unsqueeze(2), noise.unsqueeze(2)
    frames = cells.shape[2]
    excluded = plain(capture.get("excluded_frames"))
    if (
        not isinstance(excluded, list)
        or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < frames for i in excluded)
        or len(set(excluded)) != len(excluded)
    ):
        fail(path, f"excluded_frames must be a list of unique frame indices in [0, {frames}), got {excluded!r}")
    retained = [i for i in range(frames) if i not in excluded]
    if not retained:
        fail(path, f"excluded_frames {excluded} remove every frame")
    index = torch.tensor(retained)
    record = {
        "representation": "sampler_cells",
        "runner_class": capture["runner_class"],
        "divisors": divisors,
        "excluded_frames": excluded,
        "retained_frames": retained,
    }
    return cells.index_select(2, index), noise.index_select(2, index), tuple(divisors), record


def rounding_power(cells):
    """Power in sampler units of the final rounding to a bf16/fp16 capture dtype.

    Round to nearest gives |cells - x| <= r |x| <= r |cells| / (1 - r) in the normal range
    (r = unit roundoff). By Parseval the mean rounding power over all DCT
    coefficients of a channel (all samples and frames) equals its mean squared
    cell error, so ``mean_coefficient_bound`` deterministically bounds that
    average for every channel. It does
    not bound single coefficients or single fields. ``white_estimate`` divides by
    3 for errors uniform within the rounding interval and independent across
    cells: an estimate of a flat floor, not a bound. Earlier roundings inside
    the pipeline are not covered.
    """
    roundoff = UNIT_ROUNDOFF.get(cells.dtype)
    if roundoff is None:
        return None
    channel_axes = [d for d in range(cells.dim()) if d != 1]
    second_moment = cells.double().square().mean(channel_axes)
    bound = float(second_moment.max()) * (roundoff / (1 - roundoff)) ** 2
    return {"unit_roundoff": roundoff, "mean_coefficient_bound": bound, "white_estimate": bound / 3}


def frequencies(H, W):
    fy = torch.arange(H, dtype=torch.float64).view(-1, 1) / (2 * H)
    fx = torch.arange(W, dtype=torch.float64).view(1, -1) / (2 * W)
    return torch.sqrt(fy**2 + fx**2)


def band_summary(power, mask):
    """Mean power over masked coefficients, with channel and (sample, frame) spread."""
    count = int(mask.sum())
    if count == 0:
        return None
    selected = power[..., mask]  # [B, C, T, n]
    per_channel = selected.mean((0, 2, 3))
    per_field = selected.mean((1, 3)).flatten()  # one value per sample and frame
    return {
        "coefficients_per_field": count,
        "mean": float(selected.mean()),
        "channel_min": float(per_channel.min()),
        "channel_max": float(per_channel.max()),
        "sample_frame_min": float(per_field.min()),
        "sample_frame_max": float(per_field.max()),
    }


def radial_profile(power, f):
    """band_summary per radial bin of EDGES, DC excluded."""
    profile = []
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        mask = (f > 0) & (f >= low) & (f < high)
        summary = band_summary(power, mask)
        if summary is not None:
            profile.append({"f_low": float(low), "f_high": float(high), "f_mean": float(f[mask].mean()), **summary})
    return profile


def analyze(path, scales, tolerances):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        fail(path, "missing or empty file")
    capture = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(capture, dict) or capture.get("representation") != "sampler_cells":
        fail(path, "expected a capture dict with representation 'sampler_cells'")
    cells, noise, divisors, metadata = sampler_cells(path, capture)
    z = cells.double()
    H, W = z.shape[-2:]
    power = dct_2d(z).square()  # float64; unit white noise -> unit power per coefficient
    f = frequencies(H, W)

    cutoffs = []
    width = 1.0 / min(H, W)  # two index steps on the shorter axis
    for scale in scales:
        try:
            grid = stage_grids((H, W), [scale, 1.0], divisors)[0]
        except ValueError as error:
            cutoffs.append({"scale": scale, "error": str(error)})
            continue
        f_c = retained_cutoff(grid, (H, W))
        excluded = torch.ones(H, W, dtype=torch.bool)
        excluded[: grid[0], : grid[1]] = False
        summary = band_summary(power, excluded & (f >= f_c) & (f < f_c + width))
        entry = {"scale": scale, "grid": list(grid), "cutoff": f_c, "band": [f_c, f_c + width], "power": summary}
        if summary is not None:
            # Zero clean power means the band never leaves noise dominance: no threshold.
            entry["transition_time"] = {
                str(tol): {
                    key: transition_time(summary[stat], tol) if summary[stat] > 0 else None
                    for key, stat in (("from_mean", "mean"), ("from_channel_max", "channel_max"))
                }
                for tol in tolerances
            }
            if summary["mean"] <= 0:
                entry["note"] = "zero clean power in the cutoff band"
        cutoffs.append(entry)

    resolved = capture.get("resolved_arguments", {})
    result = {
        "file": str(path),
        **metadata,
        "checkpoint": capture.get("checkpoint"),
        "model": capture.get("model"),
        "resolved_prompt": capture.get("resolved_prompt"),
        "resolved_arguments": {
            k: resolved.get(k)
            for k in ("height", "width", "num_frames", "num_inference_steps", "seed", "guidance_scale")
        },
        "latent_shape": list(capture["cells"].shape),
        "capture_dtype": str(cells.dtype),
        "capture_rounding_power": rounding_power(cells),
        "normalization": "none: sampler cells are the integration space (rounding in sampler units, sigma 1)",
        "centering": "DC coefficient excluded (equals per-sample, per-channel mean removal)",
        "dct": "orthonormal DCT-II over (H, W) per sample, channel and frame; power = coefficient^2",
        "frequency_unit": "cycles per full-grid latent cell, f = sqrt((k/2H)^2 + (l/2W)^2)",
        "cell_grid": [int(H), int(W)],
        "profile": radial_profile(power, f),
        "cutoffs": cutoffs,
    }
    noise_power = dct_2d(noise.double()).square()
    result["noise_power"] = {
        "nonzero": band_summary(noise_power, f > 0),
        "dc": band_summary(noise_power, f == 0),
        "channel_mean": noise_power.mean((0, 2, 3, 4)).tolist(),
        "profile": radial_profile(noise_power, f),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", required=True, help="capture .pt files")
    parser.add_argument("--output", required=True, help="JSON report path")
    parser.add_argument("--scales", nargs="+", type=float, required=True, help="reduced scales to evaluate")
    parser.add_argument("--tolerance", nargs="+", type=float, required=True, help="Eq. 9 tolerances")
    args = parser.parse_args()
    if any(not 0 < tol < 1 for tol in args.tolerance):
        parser.error("--tolerance values must be in (0, 1)")
    with torch.inference_mode():
        results = [analyze(path, args.scales, args.tolerance) for path in args.input]
    report = {
        "files": results,
        "bin_edges": EDGES.tolist(),
    }
    Path(args.output).write_text(json.dumps(report, indent=1))
    for r in results:
        for c in r["cutoffs"]:
            if c.get("power"):
                print(
                    f"{r['file']}: {r['runner_class']} grid {r['cell_grid']} "
                    f"scale {c['scale']} -> {c['grid']} "
                    f"f_c {c['cutoff']:.4f} P mean {c['power']['mean']:.4g} "
                    f"[channel {c['power']['channel_min']:.4g}..{c['power']['channel_max']:.4g}]"
                )
            else:
                print(f"{r['file']}: scale {c['scale']}: {c.get('error', 'empty band')}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
