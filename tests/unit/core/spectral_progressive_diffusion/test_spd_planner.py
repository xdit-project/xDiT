"""When the planners change a request's grid."""

import math
from types import SimpleNamespace

import pytest

from xfuser.core.spectral_progressive_diffusion import (
    PowerLaw,
    PowerLawPlanner,
    ScheduledPlanner,
    StageSettings,
    align_time,
    stage_grids,
    transition_time,
)

FLUX3 = PowerLaw(amplitude=0.064, beta=1.48)
SHIFT = 6.93
SCALES = (0.25, 0.5, 0.75, 1.0)


def shifted(raw):
    return SHIFT * raw / (1 + (SHIFT - 1) * raw)


def pipeline(steps):
    sigmas = [shifted(1 - i / steps) for i in range(steps + 1)]
    return SimpleNamespace(scheduler=SimpleNamespace(sigmas=sigmas, config=SimpleNamespace(shift=SHIFT)))


def plan(steps, scales=SCALES, full_hw=(512, 512), **settings):
    grids = stage_grids(full_hw, scales, divisors=(2, 2))
    return grids, PowerLawPlanner(FLUX3).plan(pipeline(steps), grids, StageSettings(scales, **settings))


@pytest.mark.parametrize("full_hw", [(512, 512), (256, 256), (128, 128), (384, 640)])
def test_power_law_leaves_each_stage_when_noise_stops_covering_its_highest_frequency(full_hw):
    grids, transitions = plan(50, full_hw=full_hw)

    assert [(t.old_grid, t.new_grid) for t in transitions] == list(zip(grids, grids[1:]))
    times = pipeline(50).scheduler.sigmas[:-1]
    for t in transitions:
        cutoff = min(t.old_grid[0] / full_hw[0], t.old_grid[1] / full_hw[1]) / 2
        leave = transition_time(FLUX3.power(cutoff), 0.01)
        assert t.sigma == pytest.approx(times[t.index])
        assert t.sigma <= leave < times[t.index - 1]
        ratio = math.sqrt(math.prod(t.new_grid) / math.prod(t.old_grid))
        assert t.aligned_sigma == pytest.approx(align_time(t.sigma, ratio)[1])
        times[t.index :] = [t.aligned_sigma, *t.tail]


def test_power_law_plans_the_same_steps_across_output_sizes_and_aspect_ratios():
    steps_by_size = [
        [t.index for t in plan(50, full_hw=hw, full_steps=5)[1]]
        for hw in ((128, 128), (256, 256), (512, 512), (192, 320), (320, 192))
    ]
    assert all(steps == steps_by_size[0] for steps in steps_by_size)


def test_tail_is_evenly_spaced_to_zero_before_the_shift():
    _, transitions = plan(50)

    for t in transitions:
        times = [t.aligned_sigma, *t.tail, 0.0]
        raw = [sigma / (SHIFT - (SHIFT - 1) * sigma) for sigma in times]
        gaps = [a - b for a, b in zip(raw, raw[1:])]
        assert len(times) == 51 - t.index
        assert gaps == pytest.approx([gaps[0]] * len(gaps))


def test_shortest_run_skips_stages_to_end_at_full_size():
    grids, transitions = plan(2)

    assert [(t.index, t.old_grid, t.new_grid) for t in transitions] == [(1, grids[0], grids[-1])]


def test_full_size_first_steps_drop_to_the_smallest_stage_the_noise_covers():
    grids, (drop, *growth) = plan(50, full_steps=5)

    assert (drop.index, drop.old_grid) == (5, grids[-1])
    assert drop.aligned_sigma < drop.sigma
    stage = grids.index(drop.new_grid)
    leave = [transition_time(FLUX3.power(grid[0] / (2 * 512)), 0.01) for grid in grids[:-1]]
    aligned = [align_time(drop.sigma, grid[0] / 512)[1] for grid in grids[:-1]]
    assert aligned[stage] > leave[stage]
    assert all(aligned[k] <= leave[k] for k in range(stage))
    assert growth[0].index > drop.index + 1
    assert [t.new_grid for t in growth] == grids[stage + 1 :]
    assert [t.last for t in (drop, *growth)] == [False] * len(growth) + [True]


def test_run_stays_at_full_size_when_no_stage_fits_after_the_first_steps():
    assert plan(50, scales=(0.75, 1.0), full_steps=45)[1] == []


@pytest.mark.parametrize(
    "steps,full_steps,message",
    [(1, 0, "at least 2 denoising steps"), (5, 4, "at most 3"), (None, -1, "at least 0")],
)
def test_power_law_rejects_step_counts_without_a_reduced_and_a_final_step(steps, full_steps, message):
    with pytest.raises(ValueError, match=message):
        PowerLawPlanner(FLUX3).check(StageSettings(SCALES, full_steps=full_steps), steps)


def test_power_law_rejects_a_dynamic_shift():
    pipe = pipeline(8)
    pipe.scheduler.config.use_dynamic_shifting = True
    with pytest.raises(ValueError, match="static shift"):
        PowerLawPlanner(FLUX3).plan(pipe, [(4, 4), (8, 8)], StageSettings((0.5, 1.0)))


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf, True])
@pytest.mark.parametrize("name", ["amplitude", "beta"])
def test_power_law_rejects_coefficients_that_are_not_finite_and_positive(name, value):
    with pytest.raises(ValueError, match=name):
        PowerLaw(**{"amplitude": 1.0, "beta": 1.0, name: value})


def test_scheduled_planner_expands_once_on_the_native_schedule():
    pipe, stages = pipeline(8), [(4, 4), (8, 8)]
    settings = StageSettings((0.5, 1.0))

    (transition,) = ScheduledPlanner(lambda pipe: 3).plan(pipe, stages, settings)

    sigma = pipe.scheduler.sigmas[3]
    assert (transition.index, transition.old_grid, transition.new_grid) == (3, *stages)
    assert transition.aligned_sigma == pytest.approx(align_time(sigma, 2.0)[1])
    assert transition.tail is None
    for step in (0, 8, 2.0, True):
        with pytest.raises(ValueError, match="between steps 1 and 7"):
            ScheduledPlanner(lambda pipe: step).plan(pipe, stages, settings)
    with pytest.raises(ValueError, match="one reduced stage"):
        ScheduledPlanner(lambda pipe: 3).check(StageSettings((0.5, 0.75, 1.0)))


def test_window_is_the_wavelength_of_the_highest_resolved_frequency():
    law, uncertainty = FLUX3, 0.3
    widths = [law.window(sigma, 256, uncertainty, full_cells=512) for sigma in (0.93, 0.9, 0.5, 0.1)]
    assert widths == sorted(widths, reverse=True) and widths[-1] < widths[0]
    for sigma, width in zip((0.93, 0.9, 0.5, 0.1), widths):
        power, noise = law.power(256 / (512 * width)), (sigma / (1 - sigma)) ** 2
        assert noise / (power + noise) == pytest.approx(uncertainty)
    assert law.window(1.0, 256, uncertainty, full_cells=512) == 256
    assert law.window(0.0, 256, uncertainty, full_cells=512) == 0
    assert law.window(0.9999, 256, uncertainty, full_cells=512) == 256


@pytest.mark.parametrize("uncertainty", [0, 1, -0.1, float("nan")])
def test_power_law_planner_rejects_an_uncertainty_outside_its_range(uncertainty):
    with pytest.raises(ValueError, match="uncertainty"):
        PowerLawPlanner(FLUX3, uncertainty)
