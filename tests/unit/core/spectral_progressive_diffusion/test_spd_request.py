"""The lifecycle of one SPD request on a diffusers flow scheduler."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from xfuser.core.spectral_progressive_diffusion import (
    PowerLaw,
    PowerLawPlanner,
    ScheduledPlanner,
    SpdRequest,
    StageSettings,
    align_time,
    dct_2d,
)

diffusers = pytest.importorskip("diffusers")

SHIFT = 6.93
FLUX3 = PowerLawPlanner(PowerLaw(amplitude=0.064, beta=1.48))


def pipeline(steps, shift=SHIFT, **kwargs):
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(shift=shift)
    scheduler.set_timesteps(**(kwargs or {"sigmas": [1 - i / steps for i in range(steps)]}))
    return SimpleNamespace(scheduler=scheduler)


def make(pipe, full_hw, scales, planner=FLUX3, divisors=(2, 2), **settings):
    return SpdRequest(pipe, "flow_euler", full_hw, planner, StageSettings(scales, **settings), divisors=divisors)


def draw(*shape, dtype=torch.float32):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(0), dtype=dtype)


@pytest.mark.parametrize(
    "full_hw,scale,divisors", [((512, 512), 0.5, (2, 2)), ((32, 256), 0.99, (2, 2)), ((32, 256), 0.99, (1, 1))]
)
def test_dropping_a_grid_gives_its_own_noisy_state_at_the_aligned_time(full_hw, scale, divisors):
    """A drop may shrink one axis only: at scale 0.99 a side of 32 cells rounds back to 32."""
    pipe = pipeline(50)
    # The noise covers any grid until late in the run, so the drop happens on every grid here.
    planner = PowerLawPlanner(PowerLaw(amplitude=1e-3, beta=1.0))
    request = make(pipe, full_hw, (scale, 1.0), planner, divisors, full_steps=5)
    noise, clean = draw(2, 1, *full_hw, dtype=torch.float64).split(1)
    assert request.start(noise) is noise
    assert request.enter(1, noise) is None
    sigma = float(pipe.scheduler.sigmas[5])

    state = request.enter(5, (1 - sigma) * clean + sigma * noise)

    h, w = state.shape[-2:]
    assert (h, w) == request.grid == request.stages[0] != full_hw
    aligned = float(pipe.scheduler.sigmas[5])
    assert aligned < sigma and not request.finished
    small_clean = dct_2d(clean)[..., :h, :w] * math.sqrt(h * w / math.prod(full_hw))
    expected = (1 - aligned) * small_clean + aligned * dct_2d(noise)[..., :h, :w]
    torch.testing.assert_close(dct_2d(state), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("full_steps", "expected_changes", "expected_grids"),
    [
        (0, [14, 27], [(128, 128), (256, 256), (512, 512)]),
        (5, [5, 20], [(512, 512), (256, 256), (512, 512)]),
    ],
)
def test_loop_follows_the_planned_grids_and_times(full_steps, expected_changes, expected_grids):
    steps, pipe = 50, pipeline(50)
    timesteps = pipe.scheduler.timesteps  # the native loop iterates over this tensor
    request = make(pipe, (512, 512), (0.25, 0.5, 1.0), full_steps=full_steps)
    noise = draw(1, 1, 512, 512)
    state = request.start(noise)
    expected = pipe.scheduler.sigmas[:-1].tolist()
    for transition in request.transitions:
        expected[transition.index :] = [transition.aligned_sigma, *transition.tail]

    seen = []
    for index in range(steps):
        if index:
            entered = request.enter(index, state)
            state = state if entered is None else entered
        seen.append(tuple(state.shape[-2:]))
        state = pipe.scheduler.step(0.1 * state, timesteps[index], state, return_dict=False)[0]

    assert request.finished and state.shape == noise.shape
    changes = [index for index in range(1, steps) if seen[index] != seen[index - 1]]
    assert changes == expected_changes == [transition.index for transition in request.transitions]
    assert [seen[0], *(seen[index] for index in changes)] == expected_grids
    assert pipe.scheduler.sigmas[:-1].tolist() == pytest.approx(expected, rel=1e-6)
    # The same float32 mapping as the scheduler's own set_timesteps.
    assert torch.equal(timesteps, pipe.scheduler.sigmas[:-1] * 1000)


def test_reentry_sets_the_step_index_of_a_scheduler_that_lost_it():
    pipe = pipeline(8)
    request = make(pipe, (8, 8), (0.5, 1.0), ScheduledPlanner(lambda pipe: 3))
    request.start(draw(1, 1, 8, 8))

    state = request.enter(3, draw(1, 1, 4, 4))
    pipe.scheduler.step(state, pipe.scheduler.timesteps[3], state)

    assert pipe.scheduler.step_index == 4
    assert float(pipe.scheduler.sigmas[3]) == pytest.approx(request.transitions[0].aligned_sigma)


@pytest.mark.parametrize("shift, supplied", [(3.0, None), (3.0, "sigmas"), (1.0, "timesteps"), (3.0, "timesteps")])
def test_euler_request_requires_model_times_to_match_integration_sigmas(shift, supplied):
    values = np.linspace(1.0, 0.05, 20)
    custom = {supplied: values * (1000 if supplied == "timesteps" else 1)} if supplied else {}
    pipe = pipeline(20, shift, num_inference_steps=20, **custom)
    sigmas, timesteps = pipe.scheduler.sigmas.clone(), pipe.scheduler.timesteps.clone()
    request = make(pipe, (8, 8), (0.5, 1.0), ScheduledPlanner(lambda pipe: 5))

    if supplied == "timesteps" and shift != 1:
        with pytest.raises(ValueError, match="timesteps.*sigmas"):
            request.start(torch.zeros(1, 2, 8, 8))
    else:
        request.start(torch.zeros(1, 2, 8, 8))
    assert torch.equal(pipe.scheduler.sigmas, sigmas)
    assert torch.equal(pipe.scheduler.timesteps, timesteps)


def test_request_refuses_timesteps_that_are_set_after_the_plan():
    pipe = pipeline(8)
    request = make(pipe, (8, 8), (0.5, 1.0), ScheduledPlanner(lambda pipe: 3))
    with pytest.raises(RuntimeError, match="must start"):
        request.due(1)
    request.start(torch.zeros(1, 1, 8, 8))
    pipe.scheduler.set_timesteps(8)

    with pytest.raises(RuntimeError, match="new timesteps"):
        request.due(1)


def test_request_refuses_a_schedule_with_too_few_steps_before_denoising():
    with pytest.raises(ValueError, match="at least 2 denoising steps"):
        make(pipeline(1), (8, 8), (0.5, 1.0)).start(torch.zeros(1, 1, 8, 8))


def test_power_law_refuses_a_multistep_solver():
    scheduler = diffusers.UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True)
    with pytest.raises(ValueError, match="flow_unipc"):
        SpdRequest(SimpleNamespace(scheduler=scheduler), "flow_unipc", (8, 8), FLUX3, StageSettings((0.5, 1.0)))


def test_shrinking_time_alignment_inverts_the_growing_one():
    grown = align_time(0.8, 1.6)[1]
    assert align_time(grown, 1 / 1.6)[1] == pytest.approx(0.8)
