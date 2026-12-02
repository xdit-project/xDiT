"""Model-independent numerics of training-free Spectral Progressive Diffusion (SPD).

Paper: https://arxiv.org/abs/2605.18736. All functions assume the rectified-flow
state ``x_t = (1 - t) * x_0 + t * noise`` with unit-variance white noise in the
scheduler's integration space. Spatial operations act on the last two axes and
use the orthonormal DCT-II. Model adapters own packing, normalization and the
choice of grid divisors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"expected a torch.Tensor, got {type(x).__name__}")
    if x.dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if x.dtype in (torch.float32, torch.float64):
        return x.dtype
    raise TypeError(f"SPD transforms need a real floating tensor, got {x.dtype}")


def _check_spatial(x: torch.Tensor) -> None:
    if x.dim() < 2 or x.shape[-2] < 1 or x.shape[-1] < 1:
        raise ValueError(f"SPD transforms need a non-empty (..., H, W) tensor, got shape {tuple(x.shape)}")


def _grid(name: str, value) -> tuple[int, int]:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in value)
    ):
        raise ValueError(f"{name} must be two positive integers, got {value!r}")
    return int(value[0]), int(value[1])


def _finite(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _dct_last(x: torch.Tensor) -> torch.Tensor:
    # Makhoul's even/odd reordering turns DCT-II into one FFT of the same length.
    n = x.shape[-1]
    v = torch.cat((x[..., ::2], x[..., 1::2].flip(-1)), dim=-1)
    spectrum = torch.fft.fft(v, dim=-1)
    angle = torch.arange(n, device=x.device, dtype=x.dtype) * (math.pi / (2 * n))
    out = (spectrum.real * torch.cos(angle) + spectrum.imag * torch.sin(angle)) * math.sqrt(2.0 / n)
    out[..., 0] = out[..., 0] / math.sqrt(2.0)
    return out


def _idct_last(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    y = x * math.sqrt(n / 2.0)
    y[..., 0] = y[..., 0] * math.sqrt(2.0)
    y_rev = torch.cat((torch.zeros_like(y[..., :1]), y[..., 1:].flip(-1)), dim=-1)
    angle = torch.arange(n, device=x.device, dtype=x.dtype) * (math.pi / (2 * n))
    cos, sin = torch.cos(angle), torch.sin(angle)
    spectrum = torch.complex(y * cos + y_rev * sin, y * sin - y_rev * cos)
    v = torch.fft.ifft(spectrum, dim=-1).real
    out = torch.empty_like(v)
    half = (n + 1) // 2
    out[..., ::2] = v[..., :half]
    out[..., 1::2] = v[..., half:].flip(-1)
    return out


def dct_2d(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal DCT-II over the last two axes.

    float16/bfloat16 inputs are computed and returned in float32; float32 and
    float64 keep their dtype.
    """
    dtype = _compute_dtype(x)
    _check_spatial(x)
    x = x.to(dtype)
    return _dct_last(_dct_last(x).transpose(-1, -2)).transpose(-1, -2)


def idct_2d(x: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`dct_2d` (orthonormal DCT-III); same dtype rules."""
    dtype = _compute_dtype(x)
    _check_spatial(x)
    x = x.to(dtype)
    return _idct_last(_idct_last(x).transpose(-1, -2)).transpose(-1, -2)


def dct_resize(x: torch.Tensor, hw: tuple[int, int], amplitude: bool = False) -> torch.Tensor:
    """Resize the last two axes by truncating or zero-padding DCT coefficients.

    ``amplitude=False`` keeps orthonormal coefficients. Truncated white noise
    keeps unit variance; expansion adds no new noise. ``amplitude=True`` multiplies by
    ``sqrt(new_area / old_area)`` so a constant field keeps its value; use it for
    clean conditions. Axes may shrink or grow independently. A same-size call
    returns ``x`` itself. The output keeps the input dtype.
    """
    _compute_dtype(x)
    _check_spatial(x)
    H, W = _grid("hw", hw)
    h, w = x.shape[-2:]
    if (h, w) == (H, W):
        return x
    coeffs = dct_2d(x)
    resized = coeffs.new_zeros(coeffs.shape[:-2] + (H, W))
    mh, mw = min(h, H), min(w, W)
    resized[..., :mh, :mw] = coeffs[..., :mh, :mw]
    out = idct_2d(resized)
    if amplitude:
        out = out * math.sqrt(H * W / (h * w))
    return out.to(x.dtype)


def align_time(t: float, r: float) -> tuple[float, float]:
    """Return ``(kappa, aligned_t)`` from paper Eqs. 5-6.

    ``r`` is the ratio of clean-signal coefficients between grids: for a DCT
    expansion from ``h x w`` to ``H x W`` it is ``sqrt(H * W / (h * w))``.
    """
    t = _finite("t", t)
    r = _finite("r", r)
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"t must be in [0, 1], got {t}")
    if r < 1.0:
        raise ValueError(f"r must be >= 1, got {r}")
    kappa = r / (1.0 + (r - 1.0) * t)
    return kappa, kappa * t


def expand_state(
    x: torch.Tensor, hw: tuple[int, int], t: float, noise_full: torch.Tensor
) -> tuple[torch.Tensor, float]:
    """Spectral noise expansion plus time alignment (paper Sec. 4.1).

    Keeps the DCT coefficients of ``x``, fills only the new coefficients with
    ``t`` times the coefficients of ``noise_full`` (unit-variance white noise on
    the target grid, drawn by the caller), and scales by ``kappa``. ``r`` comes
    from the actual cell counts, so independently rounded axes are exact.
    Returns ``(aligned_state, aligned_t)`` with the dtype of ``x``. Draws no
    random numbers.
    """
    _compute_dtype(x)
    _check_spatial(x)
    H, W = _grid("hw", hw)
    h, w = x.shape[-2:]
    if H < h or W < w or (H, W) == (h, w):
        raise ValueError(f"expansion target {(H, W)} must contain and exceed the state grid {(h, w)}")
    if not isinstance(noise_full, torch.Tensor):
        raise TypeError("noise_full must be a torch.Tensor")
    expected = tuple(x.shape[:-2]) + (H, W)
    if tuple(noise_full.shape) != expected:
        raise ValueError(f"noise_full shape {tuple(noise_full.shape)} must equal {expected}")
    if noise_full.dtype != x.dtype or noise_full.device != x.device:
        raise ValueError(
            f"noise_full must match the state dtype/device ({x.dtype}, {x.device}), "
            f"got ({noise_full.dtype}, {noise_full.device})"
        )
    kappa, aligned_t = align_time(t, math.sqrt(H * W / (h * w)))
    coeffs = dct_2d(noise_full) * t
    coeffs[..., :h, :w] = dct_2d(x)
    return (idct_2d(coeffs) * kappa).to(x.dtype), aligned_t


def stage_grids(
    full_hw: tuple[int, int], scales: Sequence[float], divisors: tuple[int, int] = (1, 1)
) -> list[tuple[int, int]]:
    """Return one legal grid per stage, ending at ``full_hw``.

    Each axis rounds ``scale * full`` independently to the nearest multiple of
    its divisor; exact ties round up. The smallest legal axis is one divisor.
    A scale that rounds to zero, a stage grid that equals its successor, or a
    full grid that its divisors do not divide raises ``ValueError``. ``[1.0]``
    returns ``[full_hw]``.
    """
    H, W = _grid("full_hw", full_hw)
    dh, dw = _grid("divisors", divisors)
    if H % dh or W % dw:
        raise ValueError(f"full grid {(H, W)} is not divisible by {(dh, dw)}")
    values = [_finite("scale", s) for s in scales]
    if not values:
        raise ValueError("scales must not be empty")
    if abs(values[-1] - 1.0) > 1e-6:
        raise ValueError(f"the last scale must be 1.0, got {values[-1]}")
    if any(not 0.0 < s < 1.0 for s in values[:-1]):
        raise ValueError(f"reduced scales must be in (0, 1), got {values[:-1]}")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError(f"scales must be strictly increasing, got {values}")
    grids = []
    for s in values[:-1]:
        grid = (math.floor(s * H / dh + 0.5) * dh, math.floor(s * W / dw + 0.5) * dw)
        if grid[0] < dh or grid[1] < dw:
            raise ValueError(
                f"scale {s} gives grid {grid}; each axis needs at least one divisor {(dh, dw)} of full grid {(H, W)}"
            )
        grids.append(grid)
    grids.append((H, W))
    for old, new in zip(grids, grids[1:]):
        if old == new:
            raise ValueError(f"scales {values} give repeated stage grid {old}; that stage would not reduce work")
    return grids


def transition_time(power: float, tolerance: float) -> float:
    """Paper Eq. 9: flow time after which a coefficient with ``power`` stops being noise-dominated.

    ``power`` is measured signal power of a coefficient in the integration
    space, relative to unit noise variance.
    """
    power = _finite("power", power)
    tolerance = _finite("tolerance", tolerance)
    if power <= 0.0:
        raise ValueError(f"power must be positive, got {power}")
    if not 0.0 < tolerance < 1.0:
        raise ValueError(f"tolerance must be in (0, 1), got {tolerance}")
    return 1.0 / (1.0 + math.sqrt(tolerance / (power * (1.0 + power - tolerance))))


def retained_cutoff(grid: tuple[int, int], full_hw: tuple[int, int]) -> float:
    """Conservative per-axis cutoff in cycles per full-grid cell."""
    h, w = _grid("grid", grid)
    H, W = _grid("full_hw", full_hw)
    if h > H or w > W:
        raise ValueError(f"grid {(h, w)} must fit in full grid {(H, W)}")
    return 0.5 * min(h / H, w / W)


@dataclass(frozen=True)
class Transition:
    index: int
    old_grid: tuple[int, int]
    new_grid: tuple[int, int]
    sigma: float
    aligned_sigma: float


def transition(index: int, sigma: float, old: tuple[int, int], new: tuple[int, int]) -> Transition:
    """The transition from grid ``old`` to ``new`` at step ``index``, which starts at native ``sigma``."""
    _, aligned = align_time(sigma, math.sqrt(new[0] * new[1] / (old[0] * old[1])))
    return Transition(index, old, new, sigma, aligned)


def schedule_values(sigmas) -> list[float]:
    """Check a native flow schedule of ``n + 1`` strictly decreasing sigmas in ``[0, 1]`` and return it as floats."""
    values = torch.as_tensor(sigmas).detach().to("cpu", torch.float64)
    if values.dim() != 1 or values.numel() < 2:
        raise ValueError("sigmas must be one-dimensional with at least two values")
    values = values.tolist()
    if any(not math.isfinite(s) or not 0.0 <= s <= 1.0 for s in values):
        raise ValueError("sigmas must be finite and in [0, 1]")
    if any(b >= a for a, b in zip(values, values[1:])):
        raise ValueError("sigmas must be strictly decreasing")
    return values


def plan_transitions(sigmas, grids: Sequence[tuple[int, int]], thresholds: Sequence[float]) -> list[Transition]:
    """Map transition thresholds to step indices on a native flow schedule.

    ``sigmas`` has ``n + 1`` strictly decreasing values in ``[0, 1]`` (``n``
    steps plus the terminal value). Transition ``i`` happens at the first step
    whose sigma is at most ``thresholds[i]``: the state at that sigma moves to
    ``grids[i + 1]`` and the step runs from ``aligned_sigma``. The step count
    stays ``n``. Every stage must run at least one step.
    """
    values = schedule_values(sigmas)
    grids = [_grid("grid", g) for g in grids]
    if not grids:
        raise ValueError("grids must not be empty")
    for old, new in zip(grids, grids[1:]):
        if new[0] < old[0] or new[1] < old[1] or new == old:
            raise ValueError(f"stage grid {new} must contain and exceed {old}")
    thresholds = [_finite("threshold", v) for v in thresholds]
    if len(thresholds) != len(grids) - 1:
        raise ValueError(f"need {len(grids) - 1} thresholds for {len(grids)} grids, got {len(thresholds)}")
    n = len(values) - 1
    plan = []
    for threshold, old, new in zip(thresholds, grids, grids[1:]):
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"thresholds must be in (0, 1), got {threshold}")
        index = next((i for i in range(n) if values[i] <= threshold), n)
        if index == 0 or index == n:
            raise ValueError(f"threshold {threshold} selects step {index} of {n}; each stage needs at least one step")
        if plan and index <= plan[-1].index:
            raise ValueError(f"threshold {threshold} repeats or precedes step {plan[-1].index}")
        plan.append(transition(index, values[index], old, new))
    return plan


@dataclass(frozen=True)
class EmpiricalSpectrum:
    """Measured clean-signal power of one checkpoint representation, called as ``power(cutoff, full_hw)``.

    ``P = exp(log_amplitude + gamma * log(N)) * f**-beta`` relative to unit noise
    variance, with ``N = H * W`` cells of the full grid ``(H, W)``. The log amplitude
    is raised to at least ``log_amplitude_floor`` when set. ``f`` is the middle of the two-index band
    above ``cutoff`` (``cutoff + 1 / (2 * min(H, W))`` cycles per cell), where such fits are
    measured. Frequencies outside ``frequency_range`` and, when set, areas outside
    ``area_range`` are refused rather than extrapolated.
    """

    name: str
    log_amplitude: float
    beta: float
    gamma: float
    frequency_range: tuple[float, float]
    area_range: Optional[tuple[int, int]] = None
    log_amplitude_floor: Optional[float] = None

    def __post_init__(self):
        low, high = (_finite("frequency_range", value) for value in self.frequency_range)
        if not 0 < low < high:
            raise ValueError(f"{self.name}: need 0 < frequency_range[0] < frequency_range[1]")
        if self.area_range is not None and not 0 < _grid("area_range", self.area_range)[0] <= self.area_range[1]:
            raise ValueError(f"{self.name}: area_range must be increasing")
        for name in ("log_amplitude", "beta", "gamma"):
            _finite(name, getattr(self, name))
        if self.log_amplitude_floor is not None:
            _finite("log_amplitude_floor", self.log_amplitude_floor)

    def __call__(self, cutoff: float, full_hw: tuple[int, int]) -> float:
        height, width = _grid("full_hw", full_hw)
        cells = height * width
        frequency = _finite("cutoff", cutoff) + 1 / (2 * min(height, width))
        if self.area_range is not None and not self.area_range[0] <= cells <= self.area_range[1]:
            raise ValueError(
                f"{self.name} SPD spectrum covers {self.area_range[0]}-{self.area_range[1]} latent cells, "
                f"got {height}x{width} = {cells}; choose an output size in that range or disable --use_spd"
            )
        low, high = self.frequency_range
        if not low <= frequency <= high:
            raise ValueError(
                f"{self.name} SPD spectrum covers {low}-{high} cycles per cell, got {frequency:.4f} "
                f"for cutoff {cutoff} on a {height}x{width} grid; choose other --spd_scales"
            )
        amplitude = self.log_amplitude + self.gamma * math.log(cells)
        if self.log_amplitude_floor is not None:
            amplitude = max(self.log_amplitude_floor, amplitude)
        return math.exp(amplitude) * frequency**-self.beta
