"""SPD on the native FLUX.3 modular denoise blocks, end to end on CPU.

The real diffusers FLUX.3 text-to-image and reference-editing core denoise blocks, their
FlowMatchEulerDiscreteScheduler and ClassifierFreeGuidance guider, and a tiny real
Flux3Transformer2DModel run inside the production ``spd_request`` with the FLUX.3 runner
integration. Prompt embeddings and reference latents are given directly, so no text encoder or
VAE runs. Expected schedules and layouts come from the SPD-off native run and the native
``_prepare_image_ids``; expected states from an explicit DCT-II basis and Eq. 6.
"""

import math

import numpy as np
import pytest
import torch

flux3_blocks = pytest.importorskip("diffusers.modular_pipelines.flux3.modular_blocks_flux3")

from diffusers import ClassifierFreeGuidance, Flux3Transformer2DModel, FlowMatchEulerDiscreteScheduler  # noqa: E402
from diffusers.modular_pipelines.flux3.before_denoise import _prepare_image_ids  # noqa: E402
from diffusers.modular_pipelines.flux3.modular_pipeline import Flux3ModularPipeline  # noqa: E402

from xfuser.core.spectral_progressive_diffusion import (  # noqa: E402
    PowerLaw,
    PowerLawPlanner,
    ScheduledPlanner,
    StageSettings,
)
from xfuser.core.spectral_progressive_diffusion.hooks import observe_native_steps, spd_request  # noqa: E402
from xfuser.model_executor.models.runner_models import flux3  # noqa: E402

TRANSFORMER = dict(
    in_channels=8,
    cond_in_channels=8,
    num_layers=1,
    attention_head_dim=16,
    num_attention_heads=2,
    joint_attention_dim=12,
    timestep_channels=32,
    axes_dims_rope=(4, 4, 4, 4),
    rope_theta=2000,
)
SHIFT = 6.93  # the FLUX.3 set-timesteps block's static shift
STEPS, INDEX = 8, 3
# Patch grids: 112x80 pixels at 16 pixels per token for text-to-image (odd on both axes); reference
# editing without a size takes the reference image's own grid.
PATCHES = {"text": (7, 5), "reference": (5, 4)}


def basis(n):
    """Orthonormal DCT-II matrix, rows are frequencies."""
    k = torch.arange(n, dtype=torch.float64).view(-1, 1)
    m = torch.arange(n, dtype=torch.float64).view(1, -1)
    rows = torch.cos(math.pi * (2 * m + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    rows[0] /= math.sqrt(2.0)
    return rows


def unpatchify(planes):
    """(B, 4C, h, w) planes with channel c*4 + 2*dy + dx to (B, C, 2h, 2w) cells."""
    b, c4, h, w = planes.shape
    cells = planes.new_zeros(b, c4 // 4, 2 * h, 2 * w)
    for dy in range(2):
        for dx in range(2):
            cells[:, :, dy::2, dx::2] = planes[:, 2 * dy + dx :: 4]
    return cells


def patchify(cells):
    b, c, h2, w2 = cells.shape
    planes = cells.new_zeros(b, 4 * c, h2 // 2, w2 // 2)
    for dy in range(2):
        for dx in range(2):
            planes[:, 2 * dy + dx :: 4] = cells[:, :, dy::2, dx::2]
    return planes


def truncate(cells, hw):
    coefficients = basis(cells.shape[-2]) @ cells.double() @ basis(cells.shape[-1]).T
    return basis(hw[0]).T @ coefficients[..., : hw[0], : hw[1]] @ basis(hw[1])


def native_sigmas():
    scheduler = FlowMatchEulerDiscreteScheduler(shift=SHIFT)
    scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / STEPS, STEPS))
    return scheduler.sigmas.double().tolist()


def grids(route):
    """Full unpatchified cells and their scale-0.5 stage: nearest whole 2x2 patch, ties up."""
    cells = tuple(2 * size for size in PATCHES[route])
    return cells, tuple(math.floor(0.5 * size / 2 + 0.5) * 2 for size in cells)


def aligned_time(route):
    """The Eq. 6 time of the step that starts on the full grid."""
    cells, grid = grids(route)
    sigma = native_sigmas()[INDEX]
    r = math.sqrt(cells[0] * cells[1] / (grid[0] * grid[1]))
    return r * sigma / (1 + (r - 1) * sigma)


def make(route, *, num_single_layers=1):
    torch.manual_seed(0)
    transformer = Flux3Transformer2DModel(**TRANSFORMER, num_single_layers=num_single_layers).eval()
    blocks = flux3_blocks.Flux3ImageConditionedCoreDenoiseStep() if route == "reference" else None
    pipe = Flux3ModularPipeline(blocks=blocks or flux3_blocks.Flux3CoreDenoiseStep())
    pipe.update_components(
        transformer=transformer,
        scheduler=FlowMatchEulerDiscreteScheduler(shift=SHIFT),
        guider=ClassifierFreeGuidance(guidance_scale=3.5),
    )
    pipe.set_progress_bar_config(disable=True)
    calls = []
    transformer.register_forward_hook(lambda module, args, kw, out: calls.append(kw), with_kwargs=True)
    return pipe, calls


def inputs(route, **overrides):
    values = dict(
        prompt_embeds=torch.linspace(-1, 1, 5 * 12).view(1, 5, 12),
        negative_prompt_embeds=torch.linspace(1, -1, 3 * 12).view(1, 3, 12),
        num_inference_steps=STEPS,
        generator=torch.Generator().manual_seed(1),
        output="latents",
    )
    if route == "reference":
        reference = PATCHES["reference"]
        values["image_cond_latents"] = [torch.linspace(-2, 2, 8 * math.prod(reference)).view(1, 8, *reference)]
    else:
        values.update(height=16 * PATCHES["text"][0], width=16 * PATCHES["text"][1])
    return {**values, **overrides}


def spd(**kwargs):
    """One change to full size at step INDEX, on the native schedule."""
    return dict(spd_planner=ScheduledPlanner(lambda pipe: INDEX), spd_settings=StageSettings((0.5, 1.0)), **kwargs)


def run(pipe, route, **kwargs):
    integration = object.__new__(flux3.xFuserFlux3KleinBaseModel).spd_integration
    with spd_request(pipe, **integration, **inputs(route, **kwargs)) as call_kwargs:
        return pipe(**call_kwargs)


def leaves(pipe):
    found = []

    def collect(block):
        for child in block.sub_blocks.values():
            found.append(child)
            collect(child)

    collect(pipe._blocks)
    return found


@pytest.mark.parametrize("settings", [None, StageSettings((1.0,))])
@pytest.mark.parametrize("route", ["text", "reference"])
def test_off_and_full_scale_requests_are_the_native_call(route, settings):
    native, _ = make(route)
    expected = native(**inputs(route))
    pipe, _ = make(route)
    blocks = leaves(pipe)

    out = run(pipe, route, spd_settings=settings)

    assert torch.equal(out, expected)
    assert all(a is b for a, b in zip(leaves(pipe), blocks)) and len(leaves(pipe)) == len(blocks)


@pytest.mark.parametrize("route", ["text", "reference"])
def test_each_cfg_branch_follows_the_plan_with_native_ids_and_time(route):
    target = aligned_time(route)
    cells, grid = grids(route)
    native, native_calls = make(route)
    native(**inputs(route))
    pipe, calls = make(route)
    transitions = []

    out = run(pipe, route, **spd(spd_on_transition=transitions.append))

    assert [(t.index, t.old_grid, t.new_grid) for t in transitions] == [(INDEX, grid, cells)]
    assert out.shape == (1, 8, *PATCHES[route]) and torch.isfinite(out).all()
    assert len(calls) == len(native_calls) == 2 * STEPS  # conditional and unconditional branch per native step
    for j, call in enumerate(calls):
        step = j // 2
        patches = tuple(size // 2 for size in (grid if step < INDEX else cells))
        assert call["hidden_states"].shape == (1, math.prod(patches), 8)
        assert torch.equal(call["img_ids"], _prepare_image_ids(*patches, 0.5))
        expected = target if step == INDEX else native_sigmas()[step]
        assert call["timestep"].shape == native_calls[j]["timestep"].shape
        torch.testing.assert_close(call["timestep"].double(), torch.full((1,), expected).double(), rtol=0, atol=1e-6)
        if route == "reference":
            assert torch.equal(call["image_cond_hidden_states"], native_calls[j]["image_cond_hidden_states"])
            assert torch.equal(call["image_cond_ids"], native_calls[j]["image_cond_ids"])

    noise = torch.randn(1, 8, *PATCHES[route], generator=torch.Generator().manual_seed(1))
    first = patchify(truncate(unpatchify(noise.double()), grid)).flatten(2).transpose(1, 2)
    torch.testing.assert_close(calls[0]["hidden_states"].double(), first, rtol=0, atol=1e-5)


def test_power_law_request_runs_full_steps_then_stages_on_its_respaced_times():
    pipe, calls = make("text")
    cells, grid = grids("text")
    planner = PowerLawPlanner(PowerLaw(amplitude=0.005, beta=1.0))  # weak detail: the noise covers it until late
    settings = dict(spd_planner=planner, spd_settings=StageSettings((0.5, 1.0), full_steps=2))

    first = run(pipe, "text", **settings)

    drop, growth = pipe.spd_diagnostics["transitions"]
    assert (drop["index"], drop["old_grid"], drop["new_grid"]) == (2, cells, grid)
    assert 3 < growth["index"] < STEPS and growth["new_grid"] == cells
    assert len(calls) == 2 * STEPS
    for j, call in enumerate(calls):
        patches = tuple(size // 2 for size in (grid if 2 <= j // 2 < growth["index"] else cells))
        assert torch.equal(call["img_ids"], _prepare_image_ids(*patches, 0.5))
        torch.testing.assert_close(call["timestep"], pipe.scheduler.sigmas[j // 2].view(1), rtol=0, atol=1e-6)
    assert abs(float(pipe.scheduler.sigmas[-2]) - native_sigmas()[-2]) > 1e-3  # not the native tail
    assert torch.equal(run(pipe, "text", **settings), first)


def test_repeated_and_failed_requests_restore_the_native_blocks():
    pipe, _ = make("text")
    blocks = leaves(pipe)
    copies = []

    def read_blocks(module, args, kwargs):
        copies.append(pipe.blocks)

    handle = pipe.transformer.register_forward_pre_hook(read_blocks, with_kwargs=True)
    first = run(pipe, "text", **spd())
    assert copies and all(blocks is not pipe._blocks for blocks in copies)

    def fail(transition):
        raise RuntimeError("transition failed")

    with pytest.raises(RuntimeError, match="transition failed"):
        run(pipe, "text", **spd(spd_on_transition=fail))

    handle.remove()
    assert all(a is b for a, b in zip(leaves(pipe), blocks)) and "_xdit_spd_request" not in pipe.__dict__
    assert not pipe.transformer._forward_pre_hooks
    assert torch.equal(run(pipe, "text", **spd()), first)


def test_dbcache_recomputes_after_a_grid_change_and_starts_clean_next_request(monkeypatch):
    pytest.importorskip("cache_dit")
    from xfuser.core import distributed
    from xfuser.model_executor.cache.adapters.cache_dit.apply import apply_cache_dit_cache
    from xfuser.model_executor.cache.adapters.cache_dit.spd import spd_cache_transition_hook

    monkeypatch.setattr(distributed, "get_pipeline_parallel_world_size", lambda: 1)
    monkeypatch.setattr(distributed, "get_sequence_parallel_world_size", lambda: 1)
    pipe, calls = make("text", num_single_layers=3)
    pipe.update_components(guider=ClassifierFreeGuidance(guidance_scale=1.0))
    transformer = pipe.transformer
    compute_steps = []
    transformer.single_transformer_blocks[-1].register_forward_hook(lambda *_: compute_steps.append(len(calls)))
    cache = flux3.xFuserFlux3KleinBaseModel.settings.step_cache_config["dbcache"]
    apply_cache_dit_cache(
        transformer,
        STEPS,
        pipe,
        cache.preset,
        cache_config='{"max_warmup_steps":1,"residual_diff_threshold":0.99}',
        adapter_config=cache.adapter,
    )
    settings = spd(spd_on_transition=spd_cache_transition_hook(transformer))

    first = run(pipe, "text", **settings)
    first_steps = compute_steps.copy()
    assert 0 in first_steps and INDEX in first_steps and len(first_steps) < STEPS
    calls.clear()
    compute_steps.clear()
    second = run(pipe, "text", **settings)

    assert torch.equal(first, second)
    assert compute_steps == first_steps


def test_native_steps_observes_the_modular_noise_and_final_state():
    native, _ = make("text")
    expected = native(**inputs("text"))
    pipe, _ = make("text")
    blocks = leaves(pipe)
    arguments, prepared, steps = [], [], []

    with observe_native_steps(
        pipe,
        inputs("text"),
        arguments=lambda target, values: arguments.append((values["height"], values["width"])),
        prepared=lambda target, latents: prepared.append(latents.clone()),
        stepped=lambda target, done, latents: steps.append((done, latents.clone())),
        blocks=object.__new__(flux3.xFuserFlux3KleinBaseModel).spd_integration["blocks"],
    ) as call_kwargs:
        out = pipe(**call_kwargs)

    assert torch.equal(out, expected)
    assert arguments == [(112, 80)]  # resolved by the native blocks before the noise is observed
    noise = torch.randn(1, 8, *PATCHES["text"], generator=torch.Generator().manual_seed(1))
    assert len(prepared) == 1 and torch.equal(prepared[0], noise.flatten(2).transpose(1, 2))
    assert [done for done, _ in steps] == list(range(1, STEPS + 1))
    assert torch.equal(steps[-1][1].transpose(1, 2).reshape(out.shape), out)  # (B, h*w, 4C) tokens to planes
    assert all(a is b for a, b in zip(leaves(pipe), blocks)) and len(leaves(pipe)) == len(blocks)


def test_wrong_size_latents_are_refused_before_denoising():
    pipe, calls = make("text")
    with pytest.raises(ValueError, match="full \\(7, 5\\) patch grid"):
        run(pipe, "text", latents=torch.zeros(1, 8, 4, 3), **spd())
    assert calls == []


def test_shifted_custom_timesteps_are_refused_and_restore_modular_blocks():
    pipe, _ = make("text")
    blocks = leaves(pipe)
    timesteps = np.linspace(1000, 1000 / STEPS, STEPS).tolist()
    with pytest.raises(ValueError, match="timesteps.*sigmas"):
        run(pipe, "text", timesteps=timesteps, **spd())
    assert all(a is b for a, b in zip(leaves(pipe), blocks))
    assert "_xdit_spd_request" not in pipe.__dict__
    assert not pipe.transformer._forward_pre_hooks


def test_window_steps_alternate_the_axes_of_a_non_square_image(monkeypatch):
    """The native transformer applies no window, and its image tokens commute: the transposed steps
    must leave the result as it is."""
    from xfuser.core.attention.spec import ATTENTION_WINDOW_KEY
    from xfuser.core.spectral_progressive_diffusion import hooks

    monkeypatch.setattr(hooks, "_DENSE_TOKENS", 0)
    planner = flux3.xFuserFlux3KleinBaseModel.spd_planner
    settings = dict(scales=(0.5, 1.0), full_steps=2)
    pipe, plain_calls = make("text")
    expected = run(pipe, "text", spd_planner=planner, spd_settings=StageSettings(**settings))
    pipe, calls = make("text")

    out = run(pipe, "text", spd_planner=planner, spd_settings=StageSettings(**settings, window=0.5))

    torch.testing.assert_close(out, expected, rtol=0, atol=1e-4)
    windowed = 0
    for j, (call, plain) in enumerate(zip(calls, plain_calls, strict=True)):
        window = (call.get("attention_kwargs") or {}).get(ATTENTION_WINDOW_KEY)
        ids = plain["img_ids"]
        if window is not None:
            windowed += 1
            h, w = (int(ids[:, axis].unique().numel()) for axis in (1, 2))
            assert 0 < int(window.half) * 2 < h * w and window.text == 0
            if j // 2 % 2:
                ids = ids.view(h, w, -1).transpose(0, 1).flatten(0, 1)
        assert torch.equal(call["img_ids"], ids)
    assert windowed >= 4


def test_window_refuses_reference_images():
    pipe, _ = make("reference")
    planner = flux3.xFuserFlux3KleinBaseModel.spd_planner
    with pytest.raises(ValueError, match="reference images"):
        run(pipe, "reference", spd_planner=planner, spd_settings=StageSettings((0.5, 1.0), window=1.0))
