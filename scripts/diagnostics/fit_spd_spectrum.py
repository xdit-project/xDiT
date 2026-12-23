"""Fit and validate an SPD spectrum envelope for one checkpoint (CPU only).

Reuses the spectrum analyzer (``analyze``, ``sampler_cells``, ``frequencies``) and core numerics
(``EmpiricalSpectrum``, ``transition_time``, ``plan_transitions``, ``dct_2d``), loaded by path with
empty package stubs so no diffusers chain is imported. The fit estimates spectrum coefficients from native sampler captures. Checkpoint weights stay fixed.

Envelope (sampler cells only):
  1. beta, a: least squares log P = a - beta log f on fitting-set channel-max radial profile bins inside --fit-band.
  2. logA0 is the maximum across fitting-set cutoffs of log(train_margin * P_chmax) + beta * log(f)
     minus the row's nonnegative resize correction. The lift uses only the cutoff bands.
     Training cutoff coverage is by construction; leave-one-out and held-out rows measure transfer.
  3. P(f, N) = exp(max(logA0, logA0 + g1 log(N / N_ref))) f**-beta, g1 = 1 - beta/2 (resize), crop g0 = 0,
     N_ref = geometric mean of distinct areas of the captures that were fitted. Expressed as
     EmpiricalSpectrum(log_amplitude = logA0 - g1 log N_ref, gamma = g1, log_amplitude_floor = logA0).
  4. Domain, fixed once from the complete fitting set before any fold, from dimensions only (no power):
     area_range = fitting-set area extremes; frequency_range = span of fitting-set profile-bin f_mean values in the fit
     band and fitting-set cutoff-band middles inside it. Each leave-one-out fold fits beta/amplitude/N_ref only on
     the other fitting captures and is evaluated inside this final domain (fold-only areas reported as
     provenance). Held-out captures add no fit or domain information. Outside the final domain
     EmpiricalSpectrum refuses; the row is "refused" (an unrestricted value is reported, labelled diagnostic).

Gates (empirical): envelope / direct channel-max cutoff power must meet train_margin on fitting-set rows,
loo_margin on leave-one-out rows and heldout_margin on held-out rows. Leave-one-out defaults to train_margin.
Require every radial band of discarded DCT coefficients to stay within the cutoff envelope.
Native indices come from the record sigmas through plan_transitions; report only.
Fit roundoff: a fitting-set cutoff that sets the lift on the floor branch has envelope ==
train_margin * P_chmax in exact maths, so the float margin lands within a few ulps either side of train_margin.
Only cutoffs used as fit constraints receive the bound and pass_by_construction label; other fitting-set rows stay
strict. Constrained fitting-set rows pass when margin >= train_margin * (1 - roundoff_bound_relative), the
per-row forward error bound of the lift and envelope arithmetic (training_roundoff_bound). Raw margin is kept.
Non-finite or non-positive operands, or a bound too large for the first-order model, fail. Leave-one-out and
held-out rows are empirical evidence and stay strict (no tolerance).
Joint frame x channel statistic: per (sample, channel, frame) fit log P = a - b log f over
4 adjacent excluded bands of width 1/min(H, W) from the cutoff, evaluated at the first band middle.
The joint power check blocks preset adoption if the same channel has fitted joint / final envelope > 1 on >= 2 distinct
captures at any tested scale.

    python scripts/diagnostics/fit_spd_spectrum.py --train A.pt B.pt C.pt --heldout D.pt --output fit.json
"""

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import sys
import types
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

import numpy as np
import torch

JOINT_FIT_BANDS = 4
NULL_DRAWS = 200
UNIT_ROUNDOFF = 2.0**-53  # binary64
# First-order forward error model is valid only while the accumulated error stays far below 1; above this many
# unit roundoffs the bound is not trusted and the training row fails instead of being granted a pass.
MAX_ROUNDOFF_UNITS = 2.0**26


def load_modules(checkout):
    for package in ("xfuser", "xfuser.core", "scripts", "scripts.diagnostics"):
        sys.modules.setdefault(package, types.ModuleType(package))
    loaded = []
    for name, rel in (
        ("xfuser.core.spectral_progressive_diffusion", "xfuser/core/spectral_progressive_diffusion/numerics.py"),
        ("scripts.diagnostics.analyze_spd_spectra", "scripts/diagnostics/analyze_spd_spectra.py"),
    ):
        spec = importlib.util.spec_from_file_location(name, Path(checkout) / rel)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        loaded.append(module)
    return loaded


def cell_fit(x, y, x_eval):
    xc = x - x.mean()
    slope = ((y - y.mean(-1, keepdim=True)) * xc).sum(-1) / (xc**2).sum()
    return torch.exp(y.mean(-1) + slope * (x_eval - x.mean()))


def null_ratio(x, pooled_bands, counts, cells, x_eval):
    """Equal-power null: each cell band mean ~ P_k * chi2(n_k)/n_k (Gaussian coefficients); max fitted / pooled."""
    gen = torch.Generator().manual_seed(0)
    n = torch.tensor(counts, dtype=torch.float64)
    draws = (
        torch._standard_gamma((n / 2).expand(NULL_DRAWS, cells, JOINT_FIT_BANDS).contiguous(), generator=gen) * 2 / n
    )
    ratios = cell_fit(x, torch.log(draws * pooled_bands), x_eval).amax(-1) / float(
        cell_fit(x, torch.log(pooled_bands), x_eval)
    )
    q = torch.quantile(ratios, torch.tensor([0.5, 0.95], dtype=torch.float64))
    return {
        "draws": NULL_DRAWS,
        "median": float(q[0]),
        "q95": float(q[1]),
        "note": "estimation-noise inflation only; does not prove absence of real structure",
    }


def read_capture(path, analyzer, numerics, scales, tolerance):
    """Analyzer result plus record facts, sigmas and the joint frame and channel statistic per scale."""
    result = analyzer.analyze(path, scales, [tolerance])
    capture = torch.load(path, map_location="cpu", weights_only=True)
    sigmas = capture.get("sigmas")
    steps = capture.get("steps_observed")
    if not isinstance(sigmas, torch.Tensor) or not isinstance(steps, int) or sigmas.numel() != steps + 1:
        raise SystemExit(f"{path}: record sigmas must hold steps_observed + 1 values")
    cells, _, _, _ = analyzer.sampler_cells(path, capture)  # excluded frames removed
    power = numerics.dct_2d(cells.double()).square()
    H, W = result["cell_grid"]
    f = analyzer.frequencies(H, W)
    width = 1.0 / min(H, W)
    joint = {}
    for cut in result["cutoffs"]:
        if not cut.get("power"):
            continue
        excluded = torch.ones(H, W, dtype=torch.bool)
        excluded[: cut["grid"][0], : cut["grid"][1]] = False
        covered = torch.zeros_like(excluded)
        discarded_powers = []
        for low, high in zip(analyzer.EDGES[:-1], analyzer.EDGES[1:]):
            mask = excluded & (f >= low) & (f < high)
            covered |= mask
            if (band := analyzer.band_summary(power, mask)) is not None:
                discarded_powers.append(band["channel_max"])
        if not torch.equal(covered, excluded) or not discarded_powers:
            raise ValueError(f"{path}: radial bins did not cover the discarded coefficients")
        cut["discarded_band_channel_max"] = max(discarded_powers)
        masks = [
            excluded & (f >= cut["cutoff"] + k * width) & (f < cut["cutoff"] + (k + 1) * width)
            for k in range(JOINT_FIT_BANDS)
        ]
        counts = [int(m.sum()) for m in masks]
        if min(counts) == 0:
            joint[str(cut["scale"])] = {"error": f"empty joint band, counts {counts}"}
            continue
        x = torch.stack([torch.log(f[m].mean()) for m in masks])
        y = torch.log(torch.stack([power[..., m].mean(-1) for m in masks], -1))  # [B, C, T, JOINT_FIT_BANDS]
        x_eval = math.log(cut["cutoff"] + width / 2)
        fitted = cell_fit(x, y, x_eval)  # [B, C, T]
        flat = int(fitted.flatten().argmax())
        _, c, t = (int(v) for v in torch.unravel_index(torch.tensor(flat), fitted.shape))
        channel, frame = fitted.mean((0, 2)), fitted.mean((0, 1))
        pooled_bands = torch.stack([power[..., m].mean() for m in masks])
        pooled = float(cell_fit(x, torch.log(pooled_bands), x_eval))
        joint[str(cut["scale"])] = {
            "coefficients_per_band": counts,
            "raw_first_band_joint_max_diagnostic": float(power[..., masks[0]].mean(-1).max()),
            "fitted_joint_max": float(fitted.max()),
            "argmax_channel": c,
            "argmax_frame_retained_index": t,
            "fitted_channel_max_over_frames": fitted.amax((0, 2)).tolist(),
            "separable_max": float((channel.view(-1, 1) * frame.view(1, -1) / fitted.mean()).max()),
            "pooled_fit": pooled,
            "observed_joint_over_pooled": float(fitted.max()) / pooled,
            "equal_power_null_joint_over_pooled": null_ratio(x, pooled_bands, counts, fitted.numel(), x_eval),
        }
    call = capture.get("call_arguments") or {}
    return {
        "file": str(path),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "cells_sha256": hashlib.sha256(capture["cells"].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
        "analysis": result,
        "sigmas": sigmas.double().tolist(),
        "joint": joint,
        "prompt": call.get("prompt"),
        "seed": (capture.get("resolved_arguments") or {}).get("seed"),
        "area": H * W,
    }


def measured_domain(train, band):
    """Final training domain from grid dimensions and frequencies only; no power value is read."""
    freqs = [b["f_mean"] for e in train for b in e["analysis"]["profile"] if band[0] <= b["f_mean"] <= band[1]]
    freqs += [
        c["cutoff"] + (c["band"][1] - c["band"][0]) / 2
        for e in train
        for c in e["analysis"]["cutoffs"]
        if c.get("band") and band[0] <= c["band"][0] and c["band"][1] <= band[1]
    ]
    areas = [e["area"] for e in train]
    return {"area_range": (min(areas), max(areas)), "frequency_range": (min(freqs), max(freqs))}


def fit_envelope(numerics, train, band, train_margin, domain):
    bins = [
        (b["f_mean"], b["channel_max"])
        for e in train
        for b in e["analysis"]["profile"]
        if band[0] <= b["f_mean"] <= band[1] and b["channel_max"] > 0
    ]
    cuts = [
        (c["cutoff"] + (c["band"][1] - c["band"][0]) / 2, c["power"]["channel_max"], e["area"])
        for e in train
        for c in e["analysis"]["cutoffs"]
        if c.get("power") and c["power"]["channel_max"] > 0 and band[0] <= c["band"][0] and c["band"][1] <= band[1]
    ]
    if len(bins) < 3:
        raise SystemExit("fewer than 3 training profile bins in the fit band")
    X = np.array([[1.0, -math.log(fv)] for fv, _ in bins])
    y = np.log([p for _, p in bins])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, beta = float(coef[0]), float(coef[1])
    residual = y - X @ coef
    if not cuts:
        raise SystemExit("no positive training cutoff power inside the fit band")
    g1 = 1.0 - beta / 2
    areas = sorted({e["area"] for e in train})
    n_ref = math.exp(float(np.mean(np.log(areas))))
    log_a0 = max(
        math.log(train_margin * p) + beta * math.log(fv) - max(0.0, g1 * math.log(area / n_ref)) for fv, p, area in cuts
    )
    spectrum = numerics.EmpiricalSpectrum(
        name="fitted-spd-envelope",
        log_amplitude=log_a0 - g1 * math.log(n_ref),
        beta=beta,
        gamma=g1,
        frequency_range=domain["frequency_range"],
        area_range=domain["area_range"],
        log_amplitude_floor=log_a0,
    )
    return spectrum, {
        "a": a,
        "beta": beta,
        "residual_rms_log": float(np.sqrt(np.mean(residual**2))),
        "profile_bins": len(bins),
        "cutoff_points": len(cuts),
        "log_A0_crop": log_a0,
        "gamma_resize": g1,
        "N_ref": n_ref,
        "fitted_areas": areas,
        "fitted_area_range_provenance": [areas[0], areas[-1]],
        "area_ratio": areas[-1] / areas[0],
        "files": [e["file"] for e in train],
        "empirical_spectrum": dataclasses.asdict(spectrum),
    }


def expansion_step_index(numerics, sigmas, grid, full, power, tolerance):
    try:
        t = numerics.transition_time(power, tolerance)
        return numerics.plan_transitions(sigmas, [tuple(grid), tuple(full)], [t])[0].index
    except ValueError as error:
        return f"unusable: {error}"


def training_roundoff_bound(required, chmax, fit, frequency, area):
    """Relative forward error bound of envelope / chmax vs required for a training cutoff, or None if unsafe.

    Counts binary64 operations in the cutoff lift, including the fit/evaluation frequency expression mismatch.
    The area correction is computed from log(area / N_ref) in the fit and from separate logs at evaluation.
    The clamped area correction and the maximum lift each preserve absolute error bounds.
    """
    beta, log_a0, gamma, n_ref = (fit[key] for key in ("beta", "log_A0_crop", "gamma_resize", "N_ref"))
    operands = (required, chmax, beta, log_a0, frequency, gamma, n_ref)
    if not all(math.isfinite(x) for x in operands) or required < 1 or chmax <= 0 or frequency <= 0:
        return None
    product = required * chmax
    if not math.isfinite(product) or product < sys.float_info.min:
        return None
    t = abs(beta * math.log(frequency))
    units = (
        1
        + 2 * abs(math.log(product))
        + 3 * t
        + abs(math.log(product) + beta * math.log(frequency))
        + abs(log_a0)
        + abs(log_a0 - gamma * math.log(n_ref))
        + abs(log_a0 + gamma * math.log(area / n_ref))
        + 3 * abs(gamma * math.log(n_ref))
        + 3 * abs(gamma * math.log(area))
        + 3 * abs(gamma * math.log(area / n_ref))
        + abs(gamma)
        + 2 * abs(beta)
        + 2
        + 2
        + 1
        + 1
    )
    return math.expm1(units * UNIT_ROUNDOFF) if units < MAX_ROUNDOFF_UNITS else None


def evaluate(numerics, spectrum, entry, split, required, tolerance, training_fit=None, fit_band=None):
    rows = []
    full = tuple(entry["analysis"]["cell_grid"])
    for c in entry["analysis"]["cutoffs"]:
        if not c.get("power"):
            rows.append(
                {
                    "file": entry["file"],
                    "split": split,
                    "scale": c["scale"],
                    "status": "refused",
                    "refusal": c.get("error", "empty band"),
                }
            )
            continue
        chmax = c["power"]["channel_max"]
        row = {
            "file": entry["file"],
            "split": split,
            "scale": c["scale"],
            "grid": c["grid"],
            "full_grid": list(full),
            "area": entry["area"],
            "cutoff": c["cutoff"],
            "direct_mean": c["power"]["mean"],
            "direct_channel_max": chmax,
            "required_margin": required,
            "index_direct_channel_max": expansion_step_index(
                numerics, entry["sigmas"], c["grid"], full, chmax, tolerance
            ),
            "index_direct_mean": expansion_step_index(
                numerics, entry["sigmas"], c["grid"], full, c["power"]["mean"], tolerance
            ),
        }
        try:
            value = spectrum(c["cutoff"], full)
            margin = value / chmax
            constrained = (
                training_fit is not None
                and fit_band is not None
                and chmax > 0
                and bool(c.get("band"))
                and fit_band[0] <= c["band"][0]
                and c["band"][1] <= fit_band[1]
            )
            if not constrained:
                passed = margin >= required
            else:
                bound = training_roundoff_bound(
                    required, chmax, training_fit, c["cutoff"] + 1 / (2 * min(full)), entry["area"]
                )
                passed = bound is not None and math.isfinite(value) and value > 0 and margin >= required * (1 - bound)
                row["roundoff_bound_relative"] = bound
            row.update(
                {
                    "envelope": value,
                    "margin": margin,
                    "discarded_band_over_envelope": c["discarded_band_channel_max"] / value,
                    "status": ("pass_by_construction" if constrained else "pass") if passed else "fail",
                    "index_envelope": expansion_step_index(
                        numerics, entry["sigmas"], c["grid"], full, value, tolerance
                    ),
                }
            )
        except ValueError as error:
            free = dataclasses.replace(spectrum, area_range=None, frequency_range=(1e-9, 1.0))
            row.update(
                {
                    "status": "refused",
                    "refusal": str(error),
                    "unrestricted_margin_diagnostic": free(c["cutoff"], full) / chmax,
                }
            )
        rows.append(row)
    return rows


def count_fit_statuses(items):
    return {s: sum(r.get("status") == s for r in items) for s in ("pass", "pass_by_construction", "fail", "refused")}


def rounded_spectrum(spectrum, digits):
    """Round coefficients toward a larger envelope on areas >= 1 and frequencies <= 1."""
    if spectrum.frequency_range[1] > 1:
        raise ValueError("conservative rounding requires frequencies <= 1")
    coefficients = {}
    for name in ("log_amplitude", "beta", "gamma", "log_amplitude_floor"):
        value = Decimal.from_float(getattr(spectrum, name))
        quantum = Decimal(1).scaleb(value.adjusted() - digits + 1)
        coefficients[name] = float(value.quantize(quantum, rounding=ROUND_CEILING))
    return dataclasses.replace(spectrum, **coefficients)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--checkout",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Source tree for the analyzer and SPD numerics.",
    )
    parser.add_argument("--train", nargs="+", required=True, help="Native sampler captures used to fit the spectrum.")
    parser.add_argument("--heldout", nargs="*", default=[], help="Independent captures reserved for validation.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--scales", nargs="+", type=float, default=[0.5, 0.75])
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--fit-band", nargs=2, type=float, default=[0.08, 0.45])
    parser.add_argument("--train-margin", type=float, default=1.2, help="Minimum envelope margin on the fitting set.")
    parser.add_argument("--loo-margin", type=float, help="Leave-one-out acceptance margin (default: --train-margin).")
    parser.add_argument("--heldout-margin", type=float, default=1.0)
    parser.add_argument("--min-area-ratio", type=float, default=1.5)
    parser.add_argument(
        "--round-coefficients",
        type=int,
        choices=range(1, 16),
        metavar="DIGITS",
        help="After the raw fit passes, round coefficients upward and repeat the gates.",
    )
    args = parser.parse_args()
    if args.loo_margin is None:
        args.loo_margin = args.train_margin
    paths = [str(Path(p).resolve()) for p in args.train + args.heldout]
    if len(set(paths)) != len(paths):
        parser.error("a file appears twice (train/held-out sets must be disjoint)")
    if not 0 < args.tolerance < 1 or not 0 < args.fit_band[0] < args.fit_band[1]:
        parser.error("tolerance must be in (0, 1) and the fit band increasing and positive")
    if not all(1 <= margin < math.inf for margin in (args.train_margin, args.loo_margin, args.heldout_margin)):
        parser.error("margins must be finite and >= 1")
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        raise SystemExit("CPU-only script: a GPU is visible")
    numerics, analyzer = load_modules(args.checkout)
    with torch.inference_mode():
        train = [read_capture(p, analyzer, numerics, args.scales, args.tolerance) for p in args.train]
        heldout = [read_capture(p, analyzer, numerics, args.scales, args.tolerance) for p in args.heldout]
    entries = train + heldout
    if len({e["cells_sha256"] for e in entries}) != len(entries):
        parser.error("two inputs have identical cells")
    for key in ("checkpoint", "runner_class", "divisors"):
        values = {json.dumps(e["analysis"][key]) for e in entries}
        if len(values) != 1:
            parser.error(f"inputs mix {key}: {sorted(values)}")
    trained = {(json.dumps(e["prompt"]), e["seed"]) for e in train}
    for e in heldout:
        if any(json.dumps(e["prompt"]) == p or e["seed"] == s for p, s in trained):
            parser.error(f"{e['file']}: held-out must use a new prompt and seed")

    domain = measured_domain(train, args.fit_band)  # fixed before any fold; dimensions only
    spectrum, fit = fit_envelope(numerics, train, args.fit_band, args.train_margin, domain)
    training_fit = fit
    if args.round_coefficients is not None:
        spectrum = rounded_spectrum(spectrum, args.round_coefficients)
        fit["rounded_empirical_spectrum"] = dataclasses.asdict(spectrum)
        training_fit = None  # Rounded coefficients must meet the margin without the raw fit's roundoff bound.
    train_rows = [
        r
        for e in train
        for r in evaluate(
            numerics, spectrum, e, "train", args.train_margin, args.tolerance, training_fit, args.fit_band
        )
    ]
    held_rows = [
        r for e in heldout for r in evaluate(numerics, spectrum, e, "heldout", args.heldout_margin, args.tolerance)
    ]
    loo = []
    if len(train) > 1:
        for i, e in enumerate(train):
            sub, sub_fit = fit_envelope(numerics, train[:i] + train[i + 1 :], args.fit_band, args.train_margin, domain)
            if args.round_coefficients is not None:
                sub = rounded_spectrum(sub, args.round_coefficients)
                sub_fit["rounded_empirical_spectrum"] = dataclasses.asdict(sub)
            loo.append(
                {
                    "left_out": e["file"],
                    "fit": sub_fit,
                    "rows": evaluate(numerics, sub, e, "leave_one_out", args.loo_margin, args.tolerance),
                }
            )
    loo_rows = [r for item in loo for r in item["rows"]]

    joint_rows, exceed = [], {}  # channel -> [{file, scale, ratio}] with fitted joint / final envelope > 1
    for e in entries:
        for c in e["analysis"]["cutoffs"]:
            j = e["joint"].get(str(c["scale"]))
            if not j or "error" in j:
                continue
            try:
                value = spectrum(c["cutoff"], tuple(e["analysis"]["cell_grid"]))
                ratios = [p / value for p in j["fitted_channel_max_over_frames"]]
            except ValueError:
                value, ratios = None, None
            for ch, r in enumerate(ratios or []):
                if r > 1:
                    exceed.setdefault(ch, []).append({"file": e["file"], "scale": c["scale"], "ratio": r})
            joint_rows.append(
                {
                    "file": e["file"],
                    "scale": c["scale"],
                    "envelope": value,
                    "fitted_joint_over_envelope_per_channel": ratios,
                    **j,
                }
            )
    trigger = {str(ch): hits for ch, hits in exceed.items() if len({h["file"] for h in hits}) >= 2}
    same_scale = {
        f"{ch}@{s}": n
        for ch, hits in exceed.items()
        for s in {h["scale"] for h in hits}
        if (n := len({h["file"] for h in hits if h["scale"] == s})) >= 2
    }

    grids = {tuple(e["analysis"]["cell_grid"]) for e in train}
    ready = len(train) >= 3 and len(grids) >= 3 and fit["area_ratio"] >= args.min_area_ratio and len(heldout) >= 1
    gates = {
        "train": count_fit_statuses(train_rows),
        "leave_one_out": count_fit_statuses(loo_rows),
        "heldout": count_fit_statuses(held_rows),
        "final_measured_domain": domain,
        "joint_exceedances_by_channel": {str(ch): hits for ch, hits in exceed.items()},
        "joint_trigger_same_channel_2plus_captures_any_scale": trigger,
        "joint_same_channel_same_scale_counts_report_only": same_scale,
        "calibration_grade_inputs": ready,
        "calibration_grade_rule": ">=3 training captures, >=3 distinct grids, area ratio >= min_area_ratio, >=1 held-out",
    }
    gates["candidate_passes_numerical_gates"] = ready and all(
        g["fail"] == 0 and g["refused"] == 0 for g in (gates["train"], gates["leave_one_out"], gates["heldout"])
    )
    gates["investigation_required_before_default"] = bool(trigger)
    checked = train_rows + loo_rows + held_rows
    gates["discarded_bands"] = {
        "pass": all(r.get("discarded_band_over_envelope", math.inf) <= 1.0 for r in checked),
        "max_ratio": max(
            (r["discarded_band_over_envelope"] for r in checked if "discarded_band_over_envelope" in r), default=None
        ),
    }
    gates["candidate_passes_all_gates"] = (
        gates["candidate_passes_numerical_gates"] and not trigger and gates["discarded_bands"]["pass"]
    )
    report = {
        "settings": vars(args) | {"checkout": str(args.checkout)},
        "torch": torch.__version__,
        "inputs": [
            {k: e[k] for k in ("file", "sha256", "cells_sha256", "prompt", "seed", "area")}
            | {
                "split": "train" if e in train else "heldout",
                "cell_grid": e["analysis"]["cell_grid"],
                "retained_frames": len(e["analysis"]["retained_frames"]),
                "excluded_frames": e["analysis"]["excluded_frames"],
                "capture_rounding_power": e["analysis"]["capture_rounding_power"],
                "steps": len(e["sigmas"]) - 1,
            }
            for e in entries
        ],
        "fit": fit,
        "rows": train_rows + held_rows,
        "leave_one_out": loo,
        "joint": joint_rows,
        "gates": gates,
    }
    Path(args.output).write_text(json.dumps(report, indent=1))
    print(
        json.dumps(
            {
                "fit": {k: fit[k] for k in ("beta", "log_A0_crop", "gamma_resize", "N_ref", "area_ratio")},
                "gates": gates,
            },
            indent=1,
        )
    )
    for r in train_rows + held_rows + loo_rows:
        if "margin" in r:
            extra = (
                f"margin {r['margin']:.3f} {r['status']} idx env/chmax/mean "
                f"{r['index_envelope']}/{r['index_direct_channel_max']}/{r['index_direct_mean']}"
            )
        else:
            extra = f"{r['status']} unrestricted {r.get('unrestricted_margin_diagnostic', float('nan')):.3f}"
        print(
            f"{r['split']:13s} {Path(r['file']).parent.name} s{r['scale']} "
            f"chmax {r.get('direct_channel_max', float('nan')):.4g} {extra}"
        )
    for j in joint_rows:
        print(
            f"joint {Path(j['file']).parent.name} s{j['scale']} fitted {j['fitted_joint_max']:.4g} "
            f"(c{j['argmax_channel']} t{j['argmax_frame_retained_index']}) obs/pooled "
            f"{j['observed_joint_over_pooled']:.3f} null q95 {j['equal_power_null_joint_over_pooled']['q95']:.3f}"
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
