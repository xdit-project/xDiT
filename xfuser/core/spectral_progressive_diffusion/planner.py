"""When an SPD request changes its grid: one planner per model, given to the request as ``planner``.

``PowerLawPlanner`` follows the power law of the clean latents and re-spaces the steps after every
change. ``ScheduledPlanner`` changes the grid once, at a step that the model reads from its native
schedule.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, replace
from typing import Callable, ClassVar, Optional, Sequence

from .numerics import Transition, _finite, schedule_values, transition, transition_time

Grid = tuple[int, int]


@dataclass(frozen=True)
class StageSettings:
    """What a user chooses about the stages of a request."""

    scales: tuple[float, ...] = (0.75, 1.0)
    tolerance: float = 0.01
    full_steps: int = 0
    # Scale of the attention window; 0 for the backend's own attention.
    window: float = 0.0

    @property
    def reduced(self) -> bool:
        """Whether any stage is below full size."""
        return tuple(self.scales) != (1.0,)


class StagePlanner(abc.ABC):
    """Plans the grid changes of a request before its first denoising step."""

    # Solver contracts (request.check_solver) whose schedule the planner can change.
    solvers: ClassVar[tuple[str, ...]]
    # StageSettings fields that do not affect the plan.
    ignored_settings: ClassVar[tuple[str, ...]] = ()

    def check(self, settings: StageSettings, steps: Optional[int] = None) -> None:
        """Refuse settings, and a number of denoising ``steps`` when it is known, that cannot be planned."""

    @abc.abstractmethod
    def plan(self, pipe, stages: Sequence[Grid], settings: StageSettings) -> list[Transition]:
        """Transitions in step order. The run starts on the first one's old grid and must end on ``stages[-1]``."""


@dataclass(frozen=True)
class PowerLaw:
    """Mean clean-latent power ``amplitude * f**-beta`` per DCT coefficient, relative to unit noise variance.

    ``f`` is in cycles per full-grid cell, in ``(0, 0.5]``: a stage whose grid is ``scale`` of the
    full grid holds frequencies up to ``scale / 2``, so one law covers every output size and aspect
    ratio of a VAE.
    """

    amplitude: float
    beta: float

    def __post_init__(self):
        for name in ("amplitude", "beta"):
            if _finite(name, getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")

    def power(self, frequency: float) -> float:
        return self.amplitude * frequency**-self.beta

    def window(self, sigma: float, side: int, uncertainty: float, *, full_cells: int) -> float:
        """Tokens per axis to attend to at flow time ``sigma``, on ``side`` tokens across ``full_cells`` full-grid cells.

        It is the wavelength of the highest resolved frequency: one whose posterior variance is below
        the share ``uncertainty`` of its power.
        """
        if sigma >= 1:
            return float(side)
        noise = (sigma / (1 - sigma)) ** 2
        if noise == 0:
            return 0.0
        resolved = (self.amplitude * uncertainty / (noise * (1 - uncertainty))) ** (1 / self.beta)
        return min(float(side), side / (full_cells * resolved))


def respace(sigma: float, steps: int, shift: float) -> list[float]:
    """``steps`` flow times from ``sigma`` on, evenly spaced to zero before the timestep shift."""
    start = sigma / (shift - (shift - 1) * sigma)
    spaced = [start * (1 - k / steps) for k in range(steps)]
    return [shift * s / (1 + (shift - 1) * s) for s in spaced]


@dataclass(frozen=True)
class PowerLawPlanner(StagePlanner):
    """Leaves a stage once the noise no longer covers its highest frequency (Coarse-to-Sparse, arXiv 2612.10446).

    A change of grid moves the flow time of its step, and the steps after it are re-spaced from there,
    so each transition is planned on the schedule that the earlier ones leave. Stages may be skipped.

    The first ``full_steps`` steps run at full size, because they settle the composition. The run then
    drops to the smallest stage that the noise still covers, or stays at full size if there is none.
    """

    spectrum: PowerLaw
    # PowerLaw.window's threshold; the paper's for FLUX.3.
    uncertainty: float = 0.3
    solvers = ("flow_euler",)

    def __post_init__(self):
        if not 0 < self.uncertainty < 1:
            raise ValueError(f"uncertainty must be in (0, 1), got {self.uncertainty}")

    def check(self, settings: StageSettings, steps: Optional[int] = None) -> None:
        if settings.full_steps < 0:
            raise ValueError(f"SPD needs at least 0 full-size steps, got {settings.full_steps}")
        if steps is None:
            return
        if steps < 2:
            raise ValueError(f"SPD needs at least 2 denoising steps, got {steps}")
        if settings.full_steps > steps - 2:
            raise ValueError(
                f"SPD with {steps} denoising steps can run at most {steps - 2} of them at full size first, "
                f"got {settings.full_steps}"
            )

    def plan(self, pipe, stages: Sequence[Grid], settings: StageSettings) -> list[Transition]:
        config = pipe.scheduler.config
        if getattr(config, "use_dynamic_shifting", False):
            raise ValueError("SPD re-spaces the steps with the scheduler's static shift; it has a dynamic one")
        shift = _finite("shift", config.shift)
        if shift <= 0:
            raise ValueError(f"shift must be positive, got {shift}")
        values = schedule_values(pipe.scheduler.sigmas)
        steps, first, full = len(values) - 1, settings.full_steps, stages[-1]
        self.check(settings, steps)
        leave = [
            transition_time(self.spectrum.power(min(grid[0] / full[0], grid[1] / full[1]) / 2), settings.tolerance)
            for grid in stages[:-1]
        ]
        plan, stage = [], 0

        def aligned(index: int, old: Grid, new: Grid) -> float:
            return transition(index, values[index], old, new).aligned_sigma

        def move(index: int, old: Grid, new: Grid) -> None:
            change = transition(index, values[index], old, new)
            values[index:steps] = respace(change.aligned_sigma, steps - index, shift)
            plan.append(replace(change, tail=tuple(values[index + 1 : steps]), last=new == stages[-1]))

        if first:
            stage = next((k for k, grid in enumerate(stages[:-1]) if aligned(first, full, grid) > leave[k]), None)
            if stage is None:
                return []
            move(first, full, stages[stage])
        for index in range(first + 1, steps):
            old, new = stages[stage], stage
            while new < len(leave) and (index == steps - 1 or aligned(index, old, stages[new]) <= leave[new]):
                new += 1
            if new != stage:
                move(index, old, stages[new])
                stage = new
        return plan


@dataclass(frozen=True)
class ScheduledPlanner(StagePlanner):
    """Moves from one reduced stage to full size at ``step(pipe)``, on the native schedule."""

    step: Callable[[object], int]
    solvers = ("flow_euler", "flow_unipc")
    ignored_settings = ("tolerance", "full_steps", "window")

    def check(self, settings: StageSettings, steps: Optional[int] = None) -> None:
        if len(settings.scales) != 2:
            raise ValueError(
                f"this SPD schedule has one reduced stage followed by full size, got scales {settings.scales}"
            )

    def plan(self, pipe, stages: Sequence[Grid], settings: StageSettings) -> list[Transition]:
        self.check(settings)
        values = schedule_values(pipe.scheduler.sigmas)
        index = self.step(pipe)
        if isinstance(index, bool) or not isinstance(index, int) or not 0 < index < len(values) - 1:
            raise ValueError(f"scheduled SPD transition must be between steps 1 and {len(values) - 2}, got {index!r}")
        return [transition(index, values[index], *stages)]
