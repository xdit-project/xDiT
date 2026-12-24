"""Coarse-to-Sparse Diffusion (C2S, arXiv 2612.10446): stage and attention-window schedules.

Both follow from the clean latents' power law. The stage grows once the next frequencies stop
being noise-dominated, and the attention window shrinks as the low frequencies are resolved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch

from .numerics import Transition, align_time, dct_resize, schedule_values, transition, transition_time


@dataclass(frozen=True)
class PowerLaw:
    """``P(w) = amplitude * w**-beta`` with ``w`` in cycles per image side, relative to unit noise variance."""

    amplitude: float
    beta: float
    uncertainty: float  # a frequency counts as resolved below this share of its prior variance

    def __post_init__(self):
        if not (self.amplitude > 0 and self.beta > 0 and 0 < self.uncertainty < 1):
            raise ValueError(f"invalid power law {self}")

    def power(self, cycles: float) -> float:
        return self.amplitude * cycles**-self.beta

    def window(self, sigma: float, side: int) -> float:
        """Tokens per axis that a token attends to at flow time ``sigma``, on a grid of ``side`` tokens."""
        if sigma >= 1:
            return float(side)
        noise = (sigma / (1 - sigma)) ** 2
        if noise == 0:
            return 0.0
        resolved = (self.amplitude * self.uncertainty / (noise * (1 - self.uncertainty))) ** (1 / self.beta)
        return min(float(side), side / resolved)


def respace(sigma: float, steps: int, shift: float) -> list[float]:
    """``steps`` flow times from ``sigma`` on, evenly spaced to zero before the timestep shift."""
    start = sigma / (shift - (shift - 1) * sigma)
    spaced = [start * (1 - k / steps) for k in range(steps)]
    return [shift * s / (1 + (shift - 1) * s) for s in spaced]


def _shrink_scale(sigma: float, old: tuple[int, int], new: tuple[int, int]) -> float:
    """``align_time``'s state scale for a grid that loses cells, where the signal shrinks against the noise."""
    ratio = math.sqrt(new[0] * new[1] / (old[0] * old[1]))
    return ratio / (1 + (ratio - 1) * sigma)


def shrink_state(state: torch.Tensor, move: Transition) -> torch.Tensor:
    """Cut a state to a smaller grid's DCT coefficients, scaled to ``move.aligned_sigma``."""
    scale = _shrink_scale(move.sigma, move.old_grid, move.new_grid)
    return (dct_resize(state, move.new_grid).float() * scale).to(state.dtype)


def plan_c2s(
    sigmas,
    grids: Sequence[tuple[int, int]],
    spectrum: PowerLaw,
    tolerance: float,
    shift: float,
    full_steps: int = 0,
) -> list[Transition]:
    """Transitions of a run that leaves a stage once its Nyquist frequency stops being noise-dominated.

    Each transition aligns its step's flow time to the new grid and re-spaces the steps after it, so
    later transitions are planned on the schedule the earlier ones leave. Stages may be skipped; the
    last one is always reached.

    The first ``full_steps`` steps run on the last grid, since they settle the composition. The run
    then drops to the smallest stage that the noise still covers, or stays if there is none.
    """
    values = schedule_values(sigmas)
    steps = len(values) - 1
    leave = [transition_time(spectrum.power(min(grid) / 2), tolerance) for grid in grids[:-1]]
    plan, stage = [], 0
    if full_steps:
        if full_steps >= steps - 1:
            raise ValueError(f"{full_steps} full-size steps leave no reduced step in a run of {steps}")
        arrival, full = values[full_steps], grids[-1]
        shrunk = [_shrink_scale(arrival, full, grid) * arrival for grid in grids[:-1]]
        stage = next((k for k, sigma in enumerate(shrunk) if sigma > leave[k]), None)
        if stage is None:
            return []
        plan.append(Transition(full_steps, full, grids[stage], arrival, shrunk[stage]))
        values[full_steps:steps] = respace(shrunk[stage], steps - full_steps, shift)
    for index in range(full_steps + 1, steps):
        arrival = sigma = values[index]
        new = stage
        while new < len(leave) and (sigma <= leave[new] or index == steps - 1):
            old_grid, new_grid = grids[new], grids[new + 1]
            _, sigma = align_time(sigma, math.sqrt(new_grid[0] * new_grid[1] / (old_grid[0] * old_grid[1])))
            new += 1
        if new != stage:
            plan.append(transition(index, arrival, grids[stage], grids[new]))
            values[index:steps] = respace(sigma, steps - index, shift)
            stage = new
    return plan
