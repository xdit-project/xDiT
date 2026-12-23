import math
import pytest
import torch

from xfuser.core.spectral_progressive_diffusion import (
    align_time,
    check_solver,
    dct_2d,
    dct_resize,
    expand_state,
    idct_2d,
    plan_transitions,
    reset_solver,
    SpdRequest,
    retained_cutoff,
    stage_grids,
    transition_time,
)


def cosine_basis(n):
    """Explicit orthonormal DCT-II matrix (rows are frequencies), float64."""
    k = torch.arange(n, dtype=torch.float64)[:, None]
    m = torch.arange(n, dtype=torch.float64)[None, :]
    basis = torch.cos(math.pi * (2 * m + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    basis[0] /= math.sqrt(2.0)
    return basis


def oracle_coeffs(x):
    return cosine_basis(x.shape[-2]) @ x.double() @ cosine_basis(x.shape[-1]).T


def oracle_image(coeffs):
    return cosine_basis(coeffs.shape[-2]).T @ coeffs @ cosine_basis(coeffs.shape[-1])


@pytest.mark.parametrize("shape", [(2, 3, 5, 7), (1, 8, 6), (4, 1, 9)])
def test_dct_matches_explicit_orthonormal_basis(shape):
    x = torch.randn(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

    coeffs = dct_2d(x)

    torch.testing.assert_close(coeffs, oracle_coeffs(x), rtol=0, atol=1e-12)
    torch.testing.assert_close(idct_2d(coeffs), x, rtol=0, atol=1e-12)
    torch.testing.assert_close(coeffs.square().sum(), x.square().sum(), rtol=1e-12, atol=0)


def test_dct_computes_low_precision_in_float32():
    x = torch.randn(3, 6, 10, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)

    coeffs = dct_2d(x)

    assert coeffs.dtype == torch.float32
    torch.testing.assert_close(coeffs.double(), oracle_coeffs(x), rtol=0, atol=1e-5)


@pytest.mark.parametrize("x", [torch.ones(4, 4, dtype=torch.int64), torch.ones(5), torch.ones(2, 0, 3)])
def test_dct_rejects_invalid_tensors(x):
    with pytest.raises((TypeError, ValueError)):
        dct_2d(x)


@pytest.mark.parametrize("old,new", [((5, 7), (9, 8)), ((9, 8), (5, 7)), ((6, 4), (3, 10))])
def test_dct_resize_keeps_the_shared_coefficient_rectangle(old, new):
    x = torch.randn((2,) + old, dtype=torch.float64, generator=torch.Generator().manual_seed(2))

    out = dct_resize(x, new)

    expected = torch.zeros((2,) + new, dtype=torch.float64)
    mh, mw = min(old[0], new[0]), min(old[1], new[1])
    expected[..., :mh, :mw] = oracle_coeffs(x)[..., :mh, :mw]
    torch.testing.assert_close(oracle_coeffs(out), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("old,new", [((138, 104), (70, 52)), ((70, 52), (138, 104)), ((5, 8), (7, 6))])
def test_amplitude_resize_preserves_constant_fields(old, new):
    x = torch.full((3,) + old, -1.3, dtype=torch.float64)

    out = dct_resize(x, new, amplitude=True)

    torch.testing.assert_close(out, torch.full((3,) + new, -1.3, dtype=torch.float64), rtol=0, atol=1e-12)


def test_dct_resize_same_size_returns_input_and_keeps_low_precision_dtype():
    x = torch.randn(2, 6, 4).to(torch.bfloat16)

    assert dct_resize(x, (6, 4), amplitude=True) is x
    assert dct_resize(x, (8, 6)).dtype == torch.bfloat16


@pytest.mark.parametrize("t", [0.0, 0.3, 0.85, 1.0])
@pytest.mark.parametrize("r", [1.0, 1.4142, 1.9857, 3.0])
def test_align_time_matches_noise_and_signal_levels(t, r):
    kappa, aligned = align_time(t, r)

    assert kappa * t == pytest.approx(aligned, abs=1e-15)
    assert kappa * (1 - t) == pytest.approx(r * (1 - aligned), abs=1e-12)
    assert t <= aligned <= 1.0


@pytest.mark.parametrize("t,r", [(-0.1, 2.0), (1.1, 2.0), (0.5, 0.9), (math.nan, 2.0), (0.5, math.inf)])
def test_align_time_rejects_invalid_inputs(t, r):
    with pytest.raises(ValueError):
        align_time(t, r)


def test_expand_state_keeps_old_coefficients_and_fills_only_new_slots():
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(2, 4, 6, dtype=torch.float64, generator=gen)
    noise = torch.randn(2, 7, 9, dtype=torch.float64, generator=gen)
    t = 0.7
    kappa, aligned = align_time(t, math.sqrt(7 * 9 / (4 * 6)))

    out, out_t = expand_state(x, (7, 9), t, noise)

    expected = kappa * t * oracle_coeffs(noise)
    expected[..., :4, :6] = kappa * oracle_coeffs(x)
    assert out_t == aligned
    torch.testing.assert_close(oracle_coeffs(out), expected, rtol=0, atol=1e-12)


def test_expand_state_aligns_constant_signal_with_rounded_area_ratio():
    # Wan default patch grid 69x52 has no exact isotropic half scale; 35x26 is rounded.
    c, t = 0.7, 0.5
    x = torch.full((1, 35, 26), (1 - t) * c, dtype=torch.float64)

    out, aligned = expand_state(x, (69, 52), t, torch.zeros(1, 69, 52, dtype=torch.float64))

    torch.testing.assert_close(out, torch.full_like(out, (1 - aligned) * c), rtol=0, atol=1e-12)
    _, linear_aligned = align_time(t, 69 / 35)
    assert abs((1 - linear_aligned) * c - (1 - aligned) * c) > 1e-3


def test_expanded_noise_covariance_is_exactly_identity():
    t, old, new = 0.6, (3, 5), (5, 8)
    old_cells, new_cells = old[0] * old[1], new[0] * new[1]
    kappa, aligned = align_time(t, math.sqrt(new_cells / old_cells))
    basis_old = torch.eye(old_cells, dtype=torch.float64).reshape(old_cells, *old)
    basis_new = torch.eye(new_cells, dtype=torch.float64).reshape(new_cells, *new)

    from_state, _ = expand_state(basis_old, new, t, torch.zeros(old_cells, *new, dtype=torch.float64))
    from_noise, _ = expand_state(torch.zeros(new_cells, *old, dtype=torch.float64), new, t, basis_new)

    # The state carries t * old white noise; the result must be aligned_t * new white noise.
    jac = torch.cat([t * from_state.reshape(old_cells, -1), from_noise.reshape(new_cells, -1)])
    torch.testing.assert_close(jac.T @ jac, aligned**2 * torch.eye(new_cells, dtype=torch.float64), rtol=0, atol=1e-12)


def test_expand_state_rounds_once_for_bfloat16_states():
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(2, 4, 6, generator=gen).to(torch.bfloat16)
    noise = torch.randn(2, 8, 12, generator=gen).to(torch.bfloat16)
    t = 0.9
    kappa, _ = align_time(t, 2.0)
    coeffs = t * oracle_coeffs(noise)
    coeffs[..., :4, :6] = oracle_coeffs(x)
    reference = kappa * oracle_image(coeffs)

    out, _ = expand_state(x, (8, 12), t, noise)

    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.double(), reference, rtol=2**-8, atol=1e-5)


def test_spd_transforms_draw_no_random_numbers():
    x = torch.ones(1, 4, 4)
    noise = torch.zeros(1, 8, 8)
    before = torch.get_rng_state()

    expand_state(x, (8, 8), 0.5, noise)
    dct_resize(x, (6, 6), amplitude=True)

    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize(
    "hw,noise",
    [
        ((4, 4), torch.zeros(1, 4, 4)),  # no growth
        ((3, 8), torch.zeros(1, 3, 8)),  # shrinking axis
        ((8, 8), torch.zeros(1, 8, 9)),  # wrong noise shape
        ((8, 8), torch.zeros(1, 8, 8, dtype=torch.float64)),  # wrong noise dtype
    ],
)
def test_expand_state_rejects_incompatible_inputs(hw, noise):
    with pytest.raises(ValueError):
        expand_state(torch.zeros(1, 4, 4), hw, 0.5, noise)


def test_stage_grids_round_axes_independently_to_legal_multiples():
    assert stage_grids((138, 104), [1.0]) == [(138, 104)]
    # 0.5 * 138 = 69 ties between 68 and 70 and rounds up.
    assert stage_grids((138, 104), [0.5, 1.0], divisors=(2, 2)) == [(70, 52), (138, 104)]
    assert stage_grids((138, 104), [1 / 3, 1.0], divisors=(2, 2)) == [(46, 34), (138, 104)]


@pytest.mark.parametrize(
    "full,scales,divisors",
    [
        ((138, 104), [0.5, 1.0], (4, 4)),  # full grid not divisible
        ((138, 104), [0.005, 1.0], (2, 2)),  # rounds below one divisor
        ((10, 10), [0.5, 0.52, 1.0], (2, 2)),  # repeated grid
        ((10, 10), [0.98, 1.0], (2, 2)),  # reduced grid equals full grid
        ((10, 10), [0.5, 0.9], (1, 1)),  # does not end at 1
        ((10, 10), [0.6, 0.5, 1.0], (1, 1)),  # not increasing
        ((10, 10), [math.nan, 1.0], (1, 1)),
        ((10, 10), [], (1, 1)),
        ((10, 0), [1.0], (1, 1)),
    ],
)
def test_stage_grids_reject_unusable_schedules(full, scales, divisors):
    with pytest.raises(ValueError):
        stage_grids(full, scales, divisors)


@pytest.mark.parametrize("power", [1e-3, 0.27, 5.0, 300.0])
@pytest.mark.parametrize("tolerance", [1e-4, 0.01, 0.2])
def test_transition_time_reaches_tolerance_of_bayes_velocity_error(power, tolerance):
    t = transition_time(power, tolerance)

    # Paper Lemma 1 for x0 ~ N(0, power): E|v* - eps|^2 = SNR (1 + P) / (1 + SNR).
    snr = (1 - t) ** 2 / t**2 * power
    assert snr * (1 + power) / (1 + snr) == pytest.approx(tolerance, rel=1e-10)


@pytest.mark.parametrize("power,tolerance", [(0.0, 0.01), (-1.0, 0.01), (math.inf, 0.01), (1.0, 0.0), (1.0, 1.0)])
def test_transition_time_rejects_invalid_inputs(power, tolerance):
    with pytest.raises(ValueError):
        transition_time(power, tolerance)


def test_retained_cutoff_uses_smallest_axis_fraction_in_cycles_per_cell():
    assert retained_cutoff((70, 52), (138, 104)) == pytest.approx(0.25)
    assert retained_cutoff((52, 70), (104, 138)) == retained_cutoff((70, 52), (138, 104))
    assert retained_cutoff((138, 104), (138, 104)) == 0.5
    with pytest.raises(ValueError):
        retained_cutoff((140, 52), (138, 104))
    with pytest.raises(ValueError):
        retained_cutoff((0, 52), (138, 104))


SIGMAS = torch.tensor([1.0, 0.9, 0.75, 0.5, 0.25, 0.0])


def test_plan_transitions_selects_first_step_at_or_below_threshold():
    sigmas = SIGMAS.clone()

    plan = plan_transitions(sigmas, [(2, 2), (4, 3), (6, 6)], [0.8, 0.5])

    assert [(p.index, p.old_grid, p.new_grid, p.sigma) for p in plan] == [
        (2, (2, 2), (4, 3), 0.75),
        (3, (4, 3), (6, 6), 0.5),
    ]
    for p in plan:
        r = math.sqrt(p.new_grid[0] * p.new_grid[1] / (p.old_grid[0] * p.old_grid[1]))
        assert p.aligned_sigma / p.sigma * (1 - p.sigma) == pytest.approx(r * (1 - p.aligned_sigma))
    assert torch.equal(sigmas, SIGMAS)
    assert plan_transitions(sigmas, [(6, 6)], []) == []


@pytest.mark.parametrize(
    "sigmas,grids,thresholds",
    [
        (torch.tensor([0.95, 0.9, 0.5, 0.0]), [(2, 2), (4, 4)], [0.97]),  # no low-resolution step
        (SIGMAS, [(2, 2), (4, 4)], [0.1]),  # no full-resolution step
        (SIGMAS, [(2, 2), (3, 3), (4, 4)], [0.8, 0.76]),  # same step twice
        (SIGMAS, [(2, 2), (3, 3), (4, 4)], [0.8]),  # threshold count
        (SIGMAS, [(4, 4), (3, 5)], [0.8]),  # shrinking axis
        (torch.tensor([1.0, 0.9, 0.9, 0.0]), [(2, 2), (4, 4)], [0.8]),  # not strictly decreasing
        (torch.tensor([1.2, 0.9, 0.5, 0.0]), [(2, 2), (4, 4)], [0.8]),  # outside [0, 1]
        (SIGMAS, [(2, 2), (4, 4)], [1.0]),
    ],
)
def test_plan_transitions_rejects_unusable_plans(sigmas, grids, thresholds):
    with pytest.raises(ValueError):
        plan_transitions(sigmas, grids, thresholds)


def velocity(sample):
    return 0.4 * sample + 0.1 * torch.sin(3 * sample)


def run_steps(scheduler, sample, start):
    for i in range(start, len(scheduler.timesteps)):
        sample = scheduler.step(velocity(sample), scheduler.timesteps[i], sample, return_dict=False)[0]
    return sample


def unipc(shift):
    from diffusers import UniPCMultistepScheduler

    return UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=shift, solver_order=2
    )


def euler(shift):
    from diffusers import FlowMatchEulerDiscreteScheduler

    return FlowMatchEulerDiscreteScheduler(shift=shift)


@pytest.mark.parametrize("solver,make", [("flow_unipc", unipc), ("flow_euler", euler)])
def test_reset_solver_matches_fresh_scheduler_from_aligned_sigma(solver, make):
    pytest.importorskip("diffusers")
    import numpy as np

    gen = torch.Generator().manual_seed(6)
    native = make(3.0)
    native.set_timesteps(10)
    index = 4
    low = torch.randn(1, 2, 4, 6, generator=gen)
    for i in range(index):
        low = native.step(velocity(low), native.timesteps[i], low, return_dict=False)[0]
    tail_sigmas, tail_timesteps = native.sigmas[index + 1 :].clone(), native.timesteps[index + 1 :].clone()
    _, aligned = align_time(float(native.sigmas[index]), 1.5)
    state = torch.randn(1, 2, 6, 8, generator=gen)  # new grid: stale history would fail on shape

    reset_solver(native, solver, index, aligned)
    result = run_steps(native, state, index)

    fresh = make(1.0)  # shift 1 leaves the supplied sigmas unchanged
    fresh.set_timesteps(sigmas=np.array([aligned] + native.sigmas[index + 1 : -1].tolist()))
    assert torch.equal(native.sigmas[index + 1 :], tail_sigmas)
    assert torch.equal(native.timesteps[index + 1 :], tail_timesteps)
    assert torch.equal(native.sigmas[index:], fresh.sigmas)
    assert native.timesteps[index] == fresh.timesteps[0]
    assert native.timesteps.dtype == fresh.timesteps.dtype
    torch.testing.assert_close(result, run_steps(fresh, state, 0), rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "solver,index,offset",
    [
        ("flow_unipc", 0, 0.05),  # first step has no earlier stage
        ("flow_unipc", 10, 0.05),  # past the last step
        ("flow_unipc", 4, -0.01),  # below the native sigma
        ("flow_unipc", 4, 1.0),  # above 1
        ("unipc", 4, 0.05),  # unknown contract name
    ],
)
def test_reset_solver_rejects_invalid_reentry(solver, index, offset):
    pytest.importorskip("diffusers")
    scheduler = unipc(3.0)
    scheduler.set_timesteps(10)
    before = scheduler.sigmas.clone()

    with pytest.raises(ValueError):
        reset_solver(scheduler, solver, index, float(scheduler.sigmas[min(index, 9)]) + offset)
    assert torch.equal(scheduler.sigmas, before)


@pytest.mark.parametrize(
    "operation", [check_solver, lambda scheduler, solver: reset_solver(scheduler, solver, 4, 0.99)]
)
def test_solver_rejects_schedulers_outside_the_flow_contracts(operation):
    pytest.importorskip("diffusers")
    from diffusers import FlowMatchEulerDiscreteScheduler, SASolverScheduler, UniPCMultistepScheduler

    epsilon = UniPCMultistepScheduler()
    epsilon.set_timesteps(10)
    stochastic = FlowMatchEulerDiscreteScheduler(shift=3.0, stochastic_sampling=True)
    stochastic.set_timesteps(10)
    # Stochastic, with UniPC-like history fields and the flow sigma mapping, but another diffusers solver.
    sa_solver = SASolverScheduler(prediction_type="flow_prediction", use_flow_sigmas=True)
    sa_solver.set_timesteps(10)

    with pytest.raises(ValueError):
        operation(epsilon, "flow_unipc")
    with pytest.raises(ValueError, match="needs a UniPCMultistepScheduler"):
        operation(sa_solver, "flow_unipc")
    with pytest.raises(ValueError):
        operation(stochastic, "flow_euler")


@pytest.mark.parametrize("shift, supplied", [(3.0, None), (3.0, "sigmas"), (1.0, "timesteps"), (3.0, "timesteps")])
def test_euler_request_requires_model_times_to_match_integration_sigmas(shift, supplied):
    pytest.importorskip("diffusers")
    import numpy as np

    scheduler = euler(shift)
    values = np.linspace(1.0, 0.05, 20)
    kwargs = {supplied: values * (1000 if supplied == "timesteps" else 1)} if supplied else {}
    scheduler.set_timesteps(20, **kwargs)
    sigmas, timesteps = scheduler.sigmas.clone(), scheduler.timesteps.clone()
    request = SpdRequest(scheduler, "flow_euler", (8, 8), [0.5, 1.0], 0.01, lambda cutoff, full: 1.0)
    request.start(torch.zeros(1, 2, 8, 8))

    if supplied == "timesteps" and shift != 1:
        with pytest.raises(ValueError, match="timesteps.*sigmas"):
            request.due(1)
    else:
        request.due(1)
    assert torch.equal(scheduler.sigmas, sigmas)
    assert torch.equal(scheduler.timesteps, timesteps)
