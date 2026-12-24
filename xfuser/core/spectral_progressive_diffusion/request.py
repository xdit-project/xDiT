"""SPD requests on diffusers flow schedulers: solver contract, re-entry and lifecycle."""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from .coarse_to_sparse import PowerLaw, plan_c2s, respace, shrink_state
from .numerics import (
    Transition,
    _finite,
    dct_resize,
    expand_state,
    plan_transitions,
    retained_cutoff,
    schedule_values,
    stage_grids,
    transition,
    transition_time,
)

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


def reset_solver(scheduler, solver: str, index: int, aligned_sigma: float) -> None:
    """Re-enter a diffusers flow scheduler at step ``index`` from ``aligned_sigma``.

    ``solver`` names the validated contract: ``"flow_euler"``
    (FlowMatchEulerDiscreteScheduler, deterministic), ``"flow_unipc"``
    (UniPCMultistepScheduler with flow sigmas and flow prediction). Writes only
    ``sigmas[index]`` and ``timesteps[index]`` in their native dtypes, keeps the
    tail, sets the step index and clears multistep history, which has the old
    grid shape.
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
    if not float(sigmas[index]) <= aligned_sigma <= 1.0 or aligned_sigma <= float(sigmas[index + 1]):
        raise ValueError(
            f"aligned_sigma {aligned_sigma} must be in [{float(sigmas[index])}, 1] and above the next sigma"
        )
    sigmas[index] = aligned_sigma
    scale = config.num_train_timesteps
    if timesteps.dtype.is_floating_point:
        timestep = torch.tensor(aligned_sigma, dtype=sigmas.dtype) * scale
    else:  # UniPC builds integer timesteps from float64 sigmas and truncates.
        timestep = torch.tensor(aligned_sigma * scale, dtype=torch.float64)
    timesteps[index] = timestep.to(timesteps.dtype)
    scheduler._step_index = index
    if solver == "flow_unipc":
        scheduler.model_outputs = [None] * config.solver_order
        scheduler.timestep_list = [None] * config.solver_order
        scheduler.lower_order_nums = 0
        scheduler.last_sample = None


class SpdRequest:
    """One SPD sampling request on a native flow schedule.

    Build it before prompt encoding: it checks the solver contract, the stage
    grids (with the integration's divisors) of the full grid ``full_hw`` and the
    measured ``power(cutoff, full_hw)``. ``start(noise)`` keeps the one full-size
    noise draw and returns its first-stage truncation. Call ``enter(index, state)``
    before step ``index``: at a transition it expands ``state``, re-enters the
    scheduler at the aligned time and calls ``on_transition``, then returns the new
    state; otherwise it returns ``None``.

    The plan uses the native scheduler's sigmas. The native loop must set its
    timesteps before the first expansion.

    Provide a measured ``power`` or a ``transition_step()`` from the native
    schedule. The scheduled path needs two grids and plans at noise preparation.
    With a ``c2s`` power law, ``plan_c2s`` plans the stages, after ``full_steps`` full-size
    steps, and every change of grid re-spaces the remaining steps.
    """

    def __init__(
        self,
        scheduler,
        solver: str,
        full_hw: tuple[int, int],
        scales: Sequence[float],
        tolerance: float,
        power,
        on_transition: Optional[Callable[["Transition"], None]] = None,
        divisors: tuple[int, int] = (2, 2),
        *,
        transition_step: Optional[Callable[[], int]] = None,
        c2s: Optional[PowerLaw] = None,
        full_steps: int = 0,
    ):
        check_solver(scheduler, solver)
        if sum(plan is not None for plan in (power, transition_step, c2s)) != 1:
            raise ValueError("SPD needs one measured spectrum, scheduled transition or C2S power law")
        if c2s is not None and solver != "flow_euler":
            raise ValueError("C2S re-spaces a flow_euler schedule")
        self.scheduler, self.solver, self.on_transition = scheduler, solver, on_transition
        self.grids = stage_grids(full_hw, scales, divisors=divisors)
        self._transition_step, self._c2s, self._tolerance = transition_step, c2s, tolerance
        self._index = 0
        self._stages, self._full_steps = self.grids, full_steps
        if full_steps:
            self.grids = [self._stages[-1], *self._stages]
        if transition_step is not None:
            if len(self.grids) != 2:
                raise ValueError("scheduled SPD needs two stage grids")
        elif c2s is None:
            self._thresholds = [
                transition_time(power(retained_cutoff(grid, full_hw), full_hw), tolerance) for grid in self.grids[:-1]
            ]
        self.transitions: Optional[list[Transition]] = None
        self._pending: dict[int, Transition] = {}
        self._noise: Optional[torch.Tensor] = None

    def _plan(self, sigmas) -> None:
        if self._c2s is not None:
            shift = self.scheduler.config.shift
            self.transitions = plan_c2s(sigmas, self._stages, self._c2s, self._tolerance, shift, self._full_steps)
            self.grids = [self.grids[0], *(t.new_grid for t in self.transitions)]
        else:
            self.transitions = plan_transitions(sigmas, self.grids, self._thresholds)
        self._pending = {transition.index: transition for transition in self.transitions}

    def _schedule(self):
        """The native scheduler's sigmas, after checking the model-time mapping that re-entry writes."""
        if self.solver == "flow_euler":
            # Re-entry writes t = sigma * N; custom timesteps must use that same model-time mapping.
            times = self.scheduler.timesteps.detach().to(device="cpu", dtype=torch.float64)
            expected = self.scheduler.sigmas[:-1].detach().to(device="cpu", dtype=torch.float64)
            expected = expected * self.scheduler.config.num_train_timesteps
            if times.shape != expected.shape or not torch.allclose(times, expected, rtol=1e-6, atol=0):
                raise ValueError("flow_euler SPD needs timesteps equal to sigmas * num_train_timesteps")
        return self.scheduler.sigmas

    def _plan_scheduled(self) -> None:
        sigmas = schedule_values(self._schedule())
        index = self._transition_step()
        if isinstance(index, bool) or not isinstance(index, int) or not 0 < index < len(sigmas) - 1:
            raise ValueError(f"scheduled SPD transition must be between steps 1 and {len(sigmas) - 2}, got {index!r}")
        expansion = transition(index, sigmas[index], *self.grids)
        self.transitions = [expansion]
        self._pending = {index: expansion}

    def start(self, noise: torch.Tensor) -> torch.Tensor:
        if tuple(noise.shape[-2:]) != self.grids[-1]:
            raise ValueError(f"SPD planned full grid {self.grids[-1]}, got noise of shape {tuple(noise.shape)}")
        if self._noise is not None:
            raise RuntimeError("an SPD request starts once")
        if self._transition_step is not None:
            self._plan_scheduled()
        self._noise = noise
        return noise if self.grids[0] == self.grids[-1] else dct_resize(noise, self.grids[0])

    def due(self, index: int) -> bool:
        """Plan lazily and check whether step ``index`` needs a transition."""
        if self._noise is None:
            raise RuntimeError("an SPD request must start before its first step")
        if self.transitions is None:
            self._plan(self._schedule())
        self._index = index
        return index in self._pending

    @property
    def smallest_grid(self) -> tuple[int, int]:
        return self._stages[0]

    @property
    def step(self) -> tuple[int, float]:
        """The step that runs next and its flow time."""
        return self._index, float(self.scheduler.sigmas[self._index])

    def enter(self, index: int, state: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.due(index):
            return None
        transition = self._pending.pop(index)
        if transition.new_grid[0] < transition.old_grid[0]:
            state, aligned = shrink_state(state, transition), transition.aligned_sigma
            self.scheduler._step_index = index
        else:
            noise = dct_resize(self._noise, transition.new_grid).to(state.dtype)
            state, aligned = expand_state(state, transition.new_grid, transition.sigma, noise)
            reset_solver(self.scheduler, self.solver, index, aligned)
        if self._c2s is not None:
            self._respace_tail(index, aligned)
        if self.on_transition is not None:
            self.on_transition(transition)
        return state

    def _respace_tail(self, index: int, aligned: float) -> None:
        sigmas, timesteps, config = self.scheduler.sigmas, self.scheduler.timesteps, self.scheduler.config
        tail = torch.tensor(respace(aligned, len(timesteps) - index, config.shift), dtype=torch.float64)
        sigmas[index:-1] = tail.to(sigmas)
        timesteps[index:] = (tail * config.num_train_timesteps).to(timesteps)

    @property
    def finished(self) -> bool:
        """Whether every planned transition ran, so the state is full size."""
        return self.transitions is not None and not self._pending and len(self.transitions) == len(self.grids) - 1

    def diagnostics(self) -> dict:
        return {"grids": self.grids, "transitions": [vars(t) for t in self.transitions or ()]}
