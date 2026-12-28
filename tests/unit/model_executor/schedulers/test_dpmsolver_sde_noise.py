"""SDE DPM-Solver steps on part of a latent must add the noise a single device adds.

``sde-dpmsolver`` and ``sde-dpmsolver++`` add fresh generator noise at every step.
Noise drawn in the shape of a rank's rows is the same on every sequence-parallel
rank, and noise drawn per PipeFusion patch is unrelated to the full-size draw of a
single device. Stepping every part of the latent must reproduce diffusers' step on
the whole latent.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
DPMSolverMultistepScheduler = pytest.importorskip("diffusers").DPMSolverMultistepScheduler

from xfuser.model_executor.schedulers import base_scheduler, scheduling_dpmsolver_multistep
from xfuser.model_executor.schedulers.scheduling_dpmsolver_multistep import xFuserDPMSolverMultistepSchedulerWrapper

HEIGHT = WIDTH = 8
STEPS = 4


def _scheduler(algorithm_type, **config):
    scheduler = DPMSolverMultistepScheduler(algorithm_type=algorithm_type, final_sigmas_type="sigma_min", **config)
    scheduler.set_timesteps(STEPS)
    return scheduler


def _inputs():
    generator = torch.Generator().manual_seed(0)
    model_outputs = [torch.randn(1, 4, HEIGHT, WIDTH, generator=generator) for _ in range(STEPS)]
    return model_outputs, torch.randn(1, 4, HEIGHT, WIDTH, generator=generator)


def _expected(algorithm_type, **config):
    scheduler = _scheduler(algorithm_type, **config)
    model_outputs, sample = _inputs()
    generator = torch.Generator().manual_seed(1)
    for timestep, model_output in zip(scheduler.timesteps, model_outputs):
        sample = scheduler.step(model_output, timestep, sample, generator=generator).prev_sample
    return sample


@pytest.fixture
def parallel(monkeypatch):
    def use(rows, patch_mode):
        # More than one rank, so the wrapper's own step runs instead of diffusers'.
        monkeypatch.setattr(base_scheduler, "get_pipeline_parallel_world_size", lambda: 2)
        monkeypatch.setattr(base_scheduler, "get_sequence_parallel_world_size", lambda: 2)
        starts = [0]
        for start, end in rows or []:
            starts.append(starts[-1] + end - start)
        state = SimpleNamespace(
            patch_mode=patch_mode,
            pipeline_patch_idx=0,
            num_pipeline_patch=len(rows or [0]),
            input_config=SimpleNamespace(height=HEIGHT, width=WIDTH),
            vae_scale_factor=1,
            pp_patches_start_idx_local=starts,
            pp_patches_start_end_idx_global=rows,
        )
        monkeypatch.setattr(scheduling_dpmsolver_multistep, "get_runtime_state", lambda: state)
        return state

    return use


@pytest.mark.parametrize("algorithm_type", ["sde-dpmsolver", "sde-dpmsolver++"])
@pytest.mark.parametrize("rows", [[[0, 4]], [[4, 8]], [[2, 4], [6, 8]]], ids=["rank0", "rank1", "two-patches-rank1"])
def test_sequence_parallel_rank_gets_its_rows_of_the_noise(parallel, algorithm_type, rows):
    expected = _expected(algorithm_type)
    parallel(rows, patch_mode=False)
    scheduler = xFuserDPMSolverMultistepSchedulerWrapper(_scheduler(algorithm_type))

    def local(tensor):
        return torch.cat([tensor[..., start:end, :] for start, end in rows], dim=-2)

    model_outputs, sample = _inputs()
    sample = local(sample)
    generator = torch.Generator().manual_seed(1)
    for timestep, model_output in zip(scheduler.timesteps, model_outputs):
        sample = scheduler.step(local(model_output), timestep, sample, generator=generator).prev_sample

    torch.testing.assert_close(sample, local(expected))


@pytest.mark.parametrize("algorithm_type", ["sde-dpmsolver", "sde-dpmsolver++"])
@pytest.mark.parametrize("rows", [[[0, 4], [4, 8]], [[2, 4], [6, 8]]], ids=["pipefusion", "pipefusion-sp-rank1"])
def test_pipefusion_patches_get_their_rows_of_the_noise(parallel, algorithm_type, rows):
    expected = _expected(algorithm_type)
    state = parallel(rows, patch_mode=False)
    scheduler = xFuserDPMSolverMultistepSchedulerWrapper(_scheduler(algorithm_type))
    model_outputs, sample = _inputs()
    generator = torch.Generator().manual_seed(1)

    # PipeFusion needs at least one synchronous step before the patch-wise steps.
    model_output, sample = (
        torch.cat([tensor[..., start:end, :] for start, end in rows], dim=-2) for tensor in (model_outputs[0], sample)
    )
    sample = scheduler.step(model_output, scheduler.timesteps[0], sample, generator=generator).prev_sample
    patches = list(sample.split([end - start for start, end in rows], dim=-2))

    state.patch_mode = True
    for timestep, model_output in zip(scheduler.timesteps[1:], model_outputs[1:]):
        for patch, (start, end) in enumerate(rows):
            state.pipeline_patch_idx = patch
            patches[patch] = scheduler.step(
                model_output[..., start:end, :], timestep, patches[patch], generator=generator
            ).prev_sample

    for patch, (start, end) in zip(patches, rows):
        torch.testing.assert_close(patch, expected[..., start:end, :])


@pytest.mark.parametrize("rows", [None, [[0, 4]]], ids=["no-row-split", "row-split"])
def test_step_on_the_whole_latent_keeps_its_noise(parallel, rows):
    expected = _expected("sde-dpmsolver++")
    parallel(rows, patch_mode=False)
    scheduler = xFuserDPMSolverMultistepSchedulerWrapper(_scheduler("sde-dpmsolver++"))
    model_outputs, sample = _inputs()
    generator = torch.Generator().manual_seed(1)
    for timestep, model_output in zip(scheduler.timesteps, model_outputs):
        sample = scheduler.step(model_output, timestep, sample, generator=generator).prev_sample

    torch.testing.assert_close(sample, expected)


def test_video_latent_split_by_rows_uses_the_spatial_vae_factor(parallel):
    """CogVideoX's runtime state has vae_scale_factor_spatial and no vae_scale_factor."""
    expected = _expected("sde-dpmsolver++")
    state = parallel([[4, 8]], patch_mode=False)
    del state.vae_scale_factor
    state.vae_scale_factor_spatial = 1
    scheduler = xFuserDPMSolverMultistepSchedulerWrapper(_scheduler("sde-dpmsolver++"))
    model_outputs, sample = _inputs()
    sample = sample[..., 4:, :]
    generator = torch.Generator().manual_seed(1)
    for timestep, model_output in zip(scheduler.timesteps, model_outputs):
        sample = scheduler.step(model_output[..., 4:, :], timestep, sample, generator=generator).prev_sample

    torch.testing.assert_close(sample, expected[..., 4:, :])


def test_video_state_without_a_row_split_steps_the_whole_latent(parallel):
    """Wan's and HunyuanVideo's runtime states have no row split and no vae_scale_factor."""
    expected = _expected("sde-dpmsolver++")
    state = parallel(None, patch_mode=False)
    del state.vae_scale_factor
    del state.pp_patches_start_end_idx_global
    scheduler = xFuserDPMSolverMultistepSchedulerWrapper(_scheduler("sde-dpmsolver++"))
    model_outputs, sample = _inputs()
    generator = torch.Generator().manual_seed(1)
    for timestep, model_output in zip(scheduler.timesteps, model_outputs):
        sample = scheduler.step(model_output, timestep, sample, generator=generator).prev_sample

    torch.testing.assert_close(sample, expected)


def test_third_order_steps_add_the_noise(parallel):
    config = {"solver_order": 3, "lower_order_final": False}
    expected = _expected("sde-dpmsolver++", **config)
    parallel([[4, 8]], patch_mode=False)
    scheduler = xFuserDPMSolverMultistepSchedulerWrapper(_scheduler("sde-dpmsolver++", **config))
    model_outputs, sample = _inputs()
    sample = sample[..., 4:, :]
    generator = torch.Generator().manual_seed(1)
    for timestep, model_output in zip(scheduler.timesteps, model_outputs):
        sample = scheduler.step(model_output[..., 4:, :], timestep, sample, generator=generator).prev_sample

    torch.testing.assert_close(sample, expected[..., 4:, :])


def test_noise_that_does_not_match_the_local_rows_is_rejected(parallel):
    """Rows past the latent's height slice to fewer rows than this rank holds."""
    parallel([[6, 10]], patch_mode=False)
    scheduler = xFuserDPMSolverMultistepSchedulerWrapper(_scheduler("sde-dpmsolver++"))
    model_outputs, sample = _inputs()
    with pytest.raises(RuntimeError, match="noise has shape"):
        scheduler.step(model_outputs[0][..., 4:, :], scheduler.timesteps[0], sample[..., 4:, :])
