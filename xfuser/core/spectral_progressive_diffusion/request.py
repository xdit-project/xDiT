"""SPD requests on diffusers flow schedulers: solver contract, re-entry and lifecycle."""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from .numerics import Transition, _finite, dct_resize, expand_state, schedule_values, shrink_state, stage_grids
from .planner import StagePlanner, StageSettings

_SOLVERS = ("flow_euler", "flow_unipc")


def check_solver(scheduler, solver: str) -> None:
    """Reject unsupported flow prediction and time mappings before sampling."""
    from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler

    if solver not in _SOLVERS:
        raise ValueError(f"solver must be one of {_SOLVERS}, got {solver!r}")
    expected = FlowMatchEulerDiscreteScheduler if solver == "flow_euler" else UniPCMultistepScheduler
    if not isinstance(scheduler, expected):
        raise ValueError(f"{solver} re-entry needs a {expected.__name__}, got {type(scheduler).__name__}")
    config = scheduler.config
    if solver == "flow_euler":
        if getattr(config, "stochastic_sampling", False) or getattr(config, "invert_sigmas", False):
            raise ValueError("flow_euler re-entry needs a deterministic, non-inverted schedule")
    elif (
        not getattr(config, "use_flow_sigmas", False)
        or getattr(config, "prediction_type", None) != "flow_prediction"
        or getattr(scheduler, "solver_p", None) is not None
    ):
        raise ValueError("flow_unipc re-entry needs flow sigmas, flow_prediction and no solver_p")


def reset_solver(
    scheduler, solver: str, index: int, aligned_sigma: float, tail: Optional[Sequence[float]] = None
) -> None:
    """Re-enter a diffusers flow scheduler at step ``index`` from ``aligned_sigma``.

    ``solver`` names the validated contract: ``"flow_euler"``
    (FlowMatchEulerDiscreteScheduler, deterministic), ``"flow_unipc"``
    (UniPCMultistepScheduler with flow sigmas and flow prediction). Writes
    ``sigmas[index]`` and ``timesteps[index]`` in their native dtypes, and those of the
    steps after it when ``tail`` gives their flow times. Sets the step index and clears
    multistep history, which has the old grid shape.
    """
    check_solver(scheduler, solver)
    config = scheduler.config
    sigmas, timesteps = scheduler.sigmas, scheduler.timesteps
    n = len(timesteps)
    if len(sigmas) != n + 1:
        raise ValueError(f"expected {n + 1} sigmas for {n} timesteps, got {len(sigmas)}")
    if isinstance(index, bool) or not isinstance(index, int) or not 0 < index < n:
        raise ValueError(f"index must be in [1, {n - 1}], got {index!r}")
    aligned_sigma = _finite("aligned_sigma", aligned_sigma)
    if tail is None:
        values = [aligned_sigma]
        if not float(sigmas[index]) <= aligned_sigma <= 1.0 or aligned_sigma <= float(sigmas[index + 1]):
            raise ValueError(
                f"aligned_sigma {aligned_sigma} must be in [{float(sigmas[index])}, 1] and above the next sigma"
            )
    else:
        values = [aligned_sigma, *tail]
        if len(values) != n - index:
            raise ValueError(f"tail must hold the {n - index - 1} steps after step {index}, got {len(tail)}")
        schedule_values([*values, float(sigmas[-1])])
    end = index + len(values)
    values = torch.tensor(values, dtype=torch.float64)
    if timesteps.dtype.is_floating_point:
        times = values.to(sigmas.dtype) * config.num_train_timesteps
    else:  # UniPC builds integer timesteps from float64 sigmas and truncates.
        times = values * config.num_train_timesteps
    sigmas[index:end] = values.to(sigmas)
    timesteps[index:end] = times.to(timesteps)
    scheduler._step_index = index
    if solver == "flow_unipc":
        scheduler.model_outputs = [None] * config.solver_order
        scheduler.timestep_list = [None] * config.solver_order
        scheduler.lower_order_nums = 0
        scheduler.last_sample = None


class SpdRequest:
    """One SPD sampling request on the native flow schedule of ``pipe.scheduler``.

    Build it before prompt encoding: it checks the solver contract, the settings and the stage
    grids (with the integration's divisors) of the full grid ``full_hw``. ``start(noise)`` keeps the
    one full-size noise draw, lets ``planner`` plan every change of grid and returns the first
    grid's truncation. The native loop must have set its timesteps by then. Call
    ``enter(index, state)`` before step ``index``: at a transition it moves ``state`` to the new
    grid, re-enters the scheduler at the aligned time and calls ``on_transition``, then returns the
    new state; otherwise it returns ``None``.

    ``stages`` are the candidate grids, ``full_grid`` the last of them and ``grid`` the current one.
    """

    def __init__(
        self,
        pipe,
        solver: str,
        full_hw: tuple[int, int],
        planner: StagePlanner,
        settings: StageSettings,
        on_transition: Optional[Callable[[Transition], None]] = None,
        divisors: tuple[int, int] = (2, 2),
    ):
        check_solver(pipe.scheduler, solver)
        if solver not in planner.solvers:
            raise ValueError(f"{type(planner).__name__} plans {planner.solvers} schedules, got {solver}")
        planner.check(settings)
        self.pipe, self.scheduler, self.solver = pipe, pipe.scheduler, solver
        self.planner, self.settings, self.on_transition = planner, settings, on_transition
        self.stages = stage_grids(full_hw, settings.scales, divisors=divisors)
        self.full_grid = self.grid = self.stages[-1]
        self.transitions: Optional[list[Transition]] = None
        self._pending: dict[int, Transition] = {}
        self._noise: Optional[torch.Tensor] = None

    def _check_model_times(self) -> None:
        """Re-entry writes ``t = sigma * N``: custom Euler timesteps must use that same model-time mapping."""
        if self.solver != "flow_euler":
            return
        times = self.scheduler.timesteps.detach().to(device="cpu", dtype=torch.float64)
        expected = self.scheduler.sigmas[:-1].detach().to(device="cpu", dtype=torch.float64)
        expected = expected * self.scheduler.config.num_train_timesteps
        if times.shape != expected.shape or not torch.allclose(times, expected, rtol=1e-6, atol=0):
            raise ValueError("flow_euler SPD needs timesteps equal to sigmas * num_train_timesteps")

    def start(self, noise: torch.Tensor) -> torch.Tensor:
        if tuple(noise.shape[-2:]) != self.full_grid:
            raise ValueError(f"SPD planned full grid {self.full_grid}, got noise of shape {tuple(noise.shape)}")
        if self._noise is not None:
            raise RuntimeError("an SPD request starts once")
        if self.scheduler.timesteps is None or len(self.scheduler.sigmas) != len(self.scheduler.timesteps) + 1:
            raise RuntimeError("SPD plans on the native schedule; set the timesteps before the latents are prepared")
        self._check_model_times()
        self.transitions = self.planner.plan(self.pipe, self.stages, self.settings)
        self._pending = {transition.index: transition for transition in self.transitions}
        self._schedule = self.scheduler.sigmas
        self._times = schedule_values(self._schedule)
        self._noise = noise
        if self.transitions:
            self.grid = self.transitions[0].old_grid
        return noise if self.grid == self.full_grid else dct_resize(noise, self.grid)

    def due(self, index: int) -> bool:
        """Whether step ``index`` starts on a new grid."""
        if self._noise is None:
            raise RuntimeError("an SPD request must start before its first step")
        if self.scheduler.sigmas is not self._schedule:
            raise RuntimeError("the native loop set new timesteps after SPD planned on the earlier ones")
        return index in self._pending

    def enter(self, index: int, state: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.due(index):
            return None
        transition = self._pending.pop(index)
        if transition.new_grid[0] < transition.old_grid[0] or transition.new_grid[1] < transition.old_grid[1]:
            state = shrink_state(state, transition.new_grid, transition.sigma)
        else:
            noise = dct_resize(self._noise, transition.new_grid).to(state.dtype)
            state, _ = expand_state(state, transition.new_grid, transition.sigma, noise)
        reset_solver(self.scheduler, self.solver, index, transition.aligned_sigma, transition.tail)
        moved = [transition.aligned_sigma, *(transition.tail or ())]
        self._times[index : index + len(moved)] = moved
        self.grid = transition.new_grid
        if self.on_transition is not None:
            self.on_transition(transition)
        return state

    @property
    def step(self) -> tuple[int, float]:
        """The index and flow time of the step that the native loop runs, without reading the device."""
        index = self.scheduler.step_index or 0
        return index, self._times[index]

    @property
    def finished(self) -> bool:
        """Whether every planned transition ran and left the state at full size."""
        return self.transitions is not None and not self._pending and self.grid == self.full_grid

    def diagnostics(self) -> dict:
        transitions = [{k: v for k, v in vars(t).items() if k != "tail"} for t in self.transitions or ()]
        grids = [self.transitions[0].old_grid if self.transitions else self.full_grid]
        return {"grids": grids + [t["new_grid"] for t in transitions], "transitions": transitions}
