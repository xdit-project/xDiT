"""Observe and restore the native pipeline through its step callback."""

from types import SimpleNamespace

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from xfuser.core.spectral_progressive_diffusion import ScheduledPlanner, StageSettings
from xfuser.core.spectral_progressive_diffusion.hooks import observe_native_steps, spd_request


class CallbackPipeline:
    def __init__(self):
        self.scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
        self.calls = []

    def prepare_latents(self, full_hw, generator):
        return torch.randn(1, 3, 2, *full_hw, generator=generator)

    def __call__(
        self,
        full_hw=(9, 16),
        generator=None,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=("latents",),
    ):
        self.scheduler.set_timesteps(20)
        latents = self.prepare_latents(full_hw, generator)
        for index, timestep in enumerate(self.scheduler.timesteps):
            self.calls.append(latents.clone())
            latents = self.scheduler.step(0.25 * latents, timestep, latents).prev_sample
            if callback_on_step_end is not None:
                latents = callback_on_step_end(self, index, timestep, {"latents": latents}).get("latents", latents)
        return latents


def options(**extra):
    return dict(
        solver="flow_euler",
        full_grid=lambda pipe, arguments: arguments["full_hw"],
        divisors=(1, 1),
        spd_planner=ScheduledPlanner(lambda pipe: 10),
        spd_settings=StageSettings((0.5, 1.0)),
        **extra,
    )


def test_spd_refuses_a_pipeline_without_a_step_callback():
    class PipelineWithoutCallback(CallbackPipeline):
        def __call__(self, full_hw=(9, 16), generator=None):
            return super().__call__(full_hw, generator)

    pipe = PipelineWithoutCallback()
    with pytest.raises(ValueError, match="callback_on_step_end or modular pipeline blocks"):
        with spd_request(pipe, **options()) as kwargs:
            pipe(**kwargs)

    assert not pipe.calls
    assert "prepare_latents" not in pipe.__dict__
    assert "_xdit_spd_request" not in pipe.__dict__


def test_callback_restores_pipeline_when_a_transition_raises():
    pipe = CallbackPipeline()
    error = RuntimeError("transition failed")

    def fail(transition):
        raise error

    with pytest.raises(RuntimeError) as caught:
        with spd_request(pipe, **options(spd_on_transition=fail), generator=torch.Generator().manual_seed(0)) as kwargs:
            pipe(**kwargs)
    assert caught.value is error
    assert "prepare_latents" not in pipe.__dict__
    assert "_xdit_spd_request" not in pipe.__dict__


def test_native_steps_observes_the_native_noise_and_every_step():
    native = CallbackPipeline()(generator=torch.Generator().manual_seed(0))
    pipe, arguments, prepared, steps = CallbackPipeline(), [], [], []
    with observe_native_steps(
        pipe,
        dict(generator=torch.Generator().manual_seed(0)),
        arguments=lambda target, values: arguments.append((target, values["full_hw"])),
        prepared=lambda target, latents: prepared.append((target, latents.clone())),
        stepped=lambda target, done, latents: steps.append((done, latents.clone())),
    ) as kwargs:
        out = pipe(**kwargs)

    assert torch.equal(out, native)
    assert arguments == [(pipe, (9, 16))]
    noise = torch.randn(1, 3, 2, 9, 16, generator=torch.Generator().manual_seed(0))
    assert len(prepared) == 1 and prepared[0][0] is pipe and torch.equal(prepared[0][1], noise)
    assert [done for done, _ in steps] == list(range(1, 21))
    for done, latents in steps[:-1]:
        assert torch.equal(latents, pipe.calls[done])
    assert torch.equal(steps[-1][1], native)
    assert "prepare_latents" not in pipe.__dict__


def test_native_steps_restores_the_pipeline_when_an_observer_raises():
    pipe, error = CallbackPipeline(), RuntimeError("observer failed")

    def fail(target, done, latents):
        if done == 3:
            raise error

    keep = lambda *observed: None  # noqa: E731
    with pytest.raises(RuntimeError) as caught:
        with observe_native_steps(pipe, {}, arguments=keep, prepared=keep, stepped=fail) as kwargs:
            pipe(**kwargs)
    assert caught.value is error and len(pipe.calls) == 3
    assert "prepare_latents" not in pipe.__dict__


INTEGRATION = dict(solver="flow_euler", full_grid=lambda pipe, arguments: arguments["full_hw"], divisors=(1, 1))


@pytest.fixture(scope="module")
def spd_capture():
    from scripts.diagnostics import capture_spd_latents

    return capture_spd_latents


def test_capture_refuses_calls_it_cannot_record(spd_capture):
    pipe = CallbackPipeline()
    for model, kwargs, message in (
        (SimpleNamespace(pipe=pipe, spd_integration=None), {}, "no SPD integration"),
        (SimpleNamespace(pipe=pipe, spd_integration=INTEGRATION), dict(latents=torch.zeros(1)), "pass no latents"),
        (
            SimpleNamespace(pipe=pipe, spd_integration=INTEGRATION),
            dict(callback_on_step_end=print),
            "no other callback",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            spd_capture.observe_call(model, pipe, kwargs, [])
    assert pipe.calls == []  # refused before work
    with pytest.raises(ValueError, match="must leave some"):  # the cells have two latent frames
        spd_capture.observe_call(SimpleNamespace(pipe=pipe, spd_integration=INTEGRATION), pipe, {}, [0, 1])
    assert len(pipe.calls) == 20 and "prepare_latents" not in pipe.__dict__


@pytest.mark.parametrize("prompt", ["local prompt", ["local prompt"]])
def test_capture_retains_the_prompt_of_the_observed_call(spd_capture, prompt, tmp_path):
    class PromptPipeline(CallbackPipeline):
        def __call__(
            self,
            prompt,
            negative_prompt=None,
            full_hw=(9, 16),
            generator=None,
            callback_on_step_end=None,
            callback_on_step_end_tensor_inputs=("latents",),
        ):
            return super().__call__(full_hw, generator, callback_on_step_end, callback_on_step_end_tensor_inputs)

    pipe = PromptPipeline()
    model = SimpleNamespace(pipe=pipe, spd_integration=INTEGRATION)
    with spd_capture.capture_base_calls(model, tmp_path, [], {}):
        out = model.pipe(prompt=prompt, negative_prompt=["local negative"], generator=torch.Generator().manual_seed(0))
    assert model.pipe is pipe
    saved = torch.load(tmp_path / "sampler_cells_dp0_call0.pt", weights_only=True)
    assert torch.equal(out, saved["cells"])
    assert saved["call_arguments"]["prompt"] == prompt
    assert saved["call_arguments"]["negative_prompt"] == ["local negative"]
    assert "generator" not in saved["call_arguments"]
