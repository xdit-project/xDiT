"""SPD transforms stay on device and agree with the float64 CPU reference."""

import math

import pytest
import torch

from xfuser.core.spectral_progressive_diffusion import align_time, dct_2d, expand_state, idct_2d, reset_solver


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_spd_device_transforms_without_host_sync(dtype):
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    generator = torch.Generator().manual_seed(6496)
    state = torch.randn(2, 3, 8, 12, generator=generator).to(dtype)
    noise = torch.randn(2, 3, 16, 20, generator=generator).to(dtype)
    expected_dct = dct_2d(state.double())
    expected_state, expected_time = expand_state(state.double(), (16, 20), 0.6, noise.double())
    device_state, device_noise = state.to("cuda"), noise.to("cuda")
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        transformed = dct_2d(device_state)
        restored = idct_2d(transformed)
        expanded, aligned_time = expand_state(device_state, (16, 20), 0.6, device_noise)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    # Transfers and assertions occur after the host-sync guard is restored.
    torch.testing.assert_close(transformed.cpu().double(), expected_dct, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(restored.cpu().double(), state.double(), atol=3e-6, rtol=3e-5)
    # bf16 state output has seven mantissa bits; allow one output rounding unit.
    atol, rtol = (3e-6, 3e-5) if dtype == torch.float32 else (0.03125, 0.008)
    torch.testing.assert_close(expanded.cpu().double(), expected_state, atol=atol, rtol=rtol)
    assert aligned_time == expected_time


def test_euler_device_reentry_matches_fresh_scheduler():
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    from diffusers import FlowMatchEulerDiscreteScheduler

    native = FlowMatchEulerDiscreteScheduler(shift=3.0)
    native.set_timesteps(10, device="cuda")
    index = 4
    _, aligned = align_time(float(native.sigmas[index]), math.sqrt(16 * 20 / (8 * 12)))
    tail = native.sigmas[index + 1 :].clone()
    reset_solver(native, "flow_euler", index, aligned)
    fresh = FlowMatchEulerDiscreteScheduler(shift=1.0)
    fresh.set_timesteps(sigmas=native.sigmas[index:-1].cpu().tolist(), device="cuda")
    assert native.timesteps.device.type == "cuda"
    assert torch.equal(native.sigmas[index + 1 :], tail)
    generator = torch.Generator().manual_seed(9)
    state = torch.randn(1, 2, 16, 20, generator=generator).to("cuda")
    actual, expected = state.clone(), state.clone()
    for offset, step in enumerate(range(index, len(native.timesteps))):
        actual = native.step(0.4 * actual, native.timesteps[step], actual, return_dict=False)[0]
        expected = fresh.step(0.4 * expected, fresh.timesteps[offset], expected, return_dict=False)[0]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
