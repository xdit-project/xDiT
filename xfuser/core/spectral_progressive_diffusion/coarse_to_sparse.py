"""Coarse-to-Sparse Diffusion (C2S, arXiv 2612.10446): stage and attention-window schedules.

Both follow from the clean latents' power law. The stage grows once the next frequencies stop
being noise-dominated, and the attention window shrinks as the low frequencies are resolved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .numerics import Transition, align_time, schedule_values, transition, transition_time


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


def plan_c2s(
    sigmas, grids: Sequence[tuple[int, int]], spectrum: PowerLaw, tolerance: float, shift: float
) -> list[Transition]:
    """Transitions of a run that leaves a stage once its Nyquist frequency stops being noise-dominated.

    Each transition aligns its step's flow time to the new grid and re-spaces the steps after it, so
    later transitions are planned on the schedule the earlier ones leave. Stages may be skipped; the
    last one is always reached.
    """
    values = schedule_values(sigmas)
    steps = len(values) - 1
    leave = [transition_time(spectrum.power(min(grid) / 2), tolerance) for grid in grids[:-1]]
    plan, stage = [], 0
    for index in range(1, steps):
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
