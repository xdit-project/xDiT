import math

import pytest
import torch

from xfuser.core.attention.sparsity.window import attention_window, is_windowed
from xfuser.core.spectral_progressive_diffusion import (
    PowerLaw,
    SpdRequest,
    dct_2d,
    dct_resize,
    plan_c2s,
    stage_grids,
)

FLUX3 = PowerLaw(amplitude=698.33, beta=1.48, uncertainty=0.3)
SHIFT = 6.93


def flow_schedule(steps):
    raw = [1 - i / steps for i in range(steps + 1)]
    return [SHIFT * s / (1 + (SHIFT - 1) * s) for s in raw]


def test_plan_grows_through_the_stages_and_ends_at_full_size():
    grids = stage_grids((512, 512), (0.25, 0.5, 0.75, 1.0), divisors=(2, 2))

    plan = plan_c2s(flow_schedule(50), grids, FLUX3, 0.01, SHIFT)

    assert [t.new_grid for t in plan] == grids[1:]
    assert [t.old_grid for t in plan] == grids[:-1]
    assert all(a.index < b.index for a, b in zip(plan, plan[1:]))
    assert all(t.aligned_sigma > t.sigma for t in plan)


def test_plan_reaches_full_size_with_few_steps():
    grids = stage_grids((512, 512), (0.25, 0.5, 0.75, 1.0), divisors=(2, 2))

    plan = plan_c2s(flow_schedule(2), grids, FLUX3, 0.01, SHIFT)

    assert [(t.index, t.old_grid, t.new_grid) for t in plan] == [(1, grids[0], grids[-1])]


def test_window_shrinks_with_the_noise():
    sizes = [FLUX3.window(sigma, 256) for sigma in (1.0, 0.9, 0.7, 0.4)]

    assert sizes[0] == 256
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[-1] < 16


@pytest.mark.parametrize("field", [{"amplitude": 0}, {"beta": -1}, {"uncertainty": 1}])
def test_power_law_rejects_invalid_coefficients(field):
    with pytest.raises(ValueError, match="power law"):
        PowerLaw(**{"amplitude": 1.0, "beta": 1.0, "uncertainty": 0.5, **field})


def test_full_size_first_steps_drop_to_a_stage_the_noise_covers():
    grids = stage_grids((512, 512), (0.25, 0.5, 0.75, 1.0), divisors=(2, 2))

    plan = plan_c2s(flow_schedule(50), grids, FLUX3, 0.01, SHIFT, full_steps=5)

    drop, *growth = plan
    assert (drop.index, drop.old_grid) == (5, grids[-1])
    assert drop.new_grid in grids[:-1]
    assert drop.aligned_sigma < drop.sigma
    assert growth[0].index > drop.index + 1
    assert [t.new_grid for t in growth] == grids[grids.index(drop.new_grid) + 1 :]


def test_full_size_steps_stay_when_no_stage_fits():
    grids = stage_grids((512, 512), (0.75, 1.0), divisors=(2, 2))

    assert plan_c2s(flow_schedule(50), grids, FLUX3, 0.01, SHIFT, full_steps=45) == []


def test_full_size_steps_must_leave_a_reduced_step():
    grids = stage_grids((512, 512), (0.5, 1.0), divisors=(2, 2))

    with pytest.raises(ValueError, match="full-size steps"):
        plan_c2s(flow_schedule(5), grids, FLUX3, 0.01, SHIFT, full_steps=4)


def test_dropping_a_grid_keeps_unit_noise_and_the_clean_signal():
    """The state after the drop is the smaller grid's own noisy state at the aligned time."""
    diffusers = pytest.importorskip("diffusers")
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(shift=SHIFT)
    scheduler.set_timesteps(sigmas=[1 - i / 50 for i in range(50)])
    request = SpdRequest(scheduler, "flow_euler", (512, 512), (0.5, 1.0), 0.01, None, c2s=FLUX3, full_steps=5)
    generator = torch.Generator().manual_seed(0)
    noise, clean = (torch.randn(1, 1, 512, 512, generator=generator, dtype=torch.float64) for _ in range(2))
    assert request.start(noise) is noise
    assert request.enter(1, noise) is None

    sigma = float(scheduler.sigmas[5])
    state = request.enter(5, (1 - sigma) * clean + sigma * noise)

    aligned = float(scheduler.sigmas[5])
    size = state.shape[-1]
    assert size == 256
    small_clean = dct_2d(clean)[..., :size, :size] * size / 512
    small_noise = dct_2d(noise)[..., :size, :size]
    expected = (1 - aligned) * small_clean + aligned * small_noise
    torch.testing.assert_close(dct_2d(state), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("full_steps", [0, 5])
def test_request_respaces_the_native_schedule_after_each_change(full_steps):
    diffusers = pytest.importorskip("diffusers")
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(shift=SHIFT)
    steps = 50
    scheduler.set_timesteps(sigmas=[1 - i / steps for i in range(steps)])
    request = SpdRequest(
        scheduler, "flow_euler", (512, 512), (0.25, 0.5, 1.0), 0.01, None, c2s=FLUX3, full_steps=full_steps
    )
    noise = torch.randn(1, 1, 512, 512, generator=torch.Generator().manual_seed(0))
    state = request.start(noise)

    for index in range(1, steps):
        entered = request.enter(index, state)
        state = state if entered is None else entered

    assert request.finished
    assert state.shape == noise.shape
    sigmas = scheduler.sigmas.double()
    raw = sigmas / (SHIFT - (SHIFT - 1) * sigmas)
    last = request.transitions[-1].index
    gaps = (raw[last:-1] - raw[last + 1 :]).numpy()
    assert gaps == pytest.approx(gaps[0], rel=1e-3)
    assert math.isclose(request.transitions[-1].aligned_sigma, float(sigmas[last]), rel_tol=1e-6)
    assert dct_resize(noise, (128, 128)).shape[-1] == 128


def test_window_mask_keeps_the_prompt_and_every_token_in_reach():
    side, text, tile = 64, 80, (256, 64)
    tokens = text + side * side
    with attention_window() as window:
        window.set(side, 16)
        assert is_windowed(torch.empty(1, tokens, 1, 1))
        assert not is_windowed(torch.empty(1, text, 1, 1))
        mask = window.block_mask(tokens, tokens, tile, "cpu")
        rows = mask.repeat_interleave(tile[0], 0)[:tokens].repeat_interleave(tile[1], 1)[:, :tokens]
        q, k = torch.arange(tokens)[:, None], torch.arange(tokens)[None]
        required = ((q - k).abs() < 8 * side) | (q < text) | (k < text)
        assert bool((rows | ~required).all())
        assert mask.float().mean() < 0.5
        window.set(side, side)
        assert window.block_mask(tokens, tokens, tile, "cpu") is None
    assert not is_windowed(torch.empty(1, tokens, 1, 1))
