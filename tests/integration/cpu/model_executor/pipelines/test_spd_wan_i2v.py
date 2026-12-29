"""Exercise scheduled expansion in the dual-expert Wan pipeline without checkpoint weights."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("diffusers")

from diffusers import UniPCMultistepScheduler  # noqa: E402

from xfuser.model_executor.models.runner_models.wan import xFuserWan22I2VModel  # noqa: E402
from xfuser.model_executor.pipelines import pipeline_wan_i2v  # noqa: E402


class Component(torch.nn.Module):
    def __init__(self, **config):
        super().__init__()
        self.config = SimpleNamespace(**config)
        self.dtype = torch.float32
        self.register_buffer("anchor", torch.zeros(1))

    @property
    def device(self):
        return self.anchor.device


class Transformer(Component):
    def __init__(self, expert, calls):
        super().__init__(image_dim=None, patch_size=(1, 2, 2))
        self.expert = expert
        self.calls = calls

    def cache_context(self, name):
        return nullcontext()

    def forward(self, hidden_states, timestep, encoder_hidden_states, **kwargs):
        self.calls.append((self.expert, int(timestep[0]), hidden_states.shape))
        signal = hidden_states[:, 4:].mean(1, keepdim=True)
        return (0.3 * hidden_states[:, :4] + 0.05 * signal + 0.002 * encoder_hidden_states.mean(),)


class VAE(Component):
    def __init__(self):
        super().__init__(
            scale_factor_temporal=4,
            scale_factor_spatial=8,
            z_dim=4,
            latents_mean=[0.1, -0.2, 0.3, 0.0],
            latents_std=[1.5, 0.5, 2.0, 1.0],
        )

    def encode(self, video):
        pooled = torch.nn.functional.avg_pool3d(video[:, :, ::4], (1, 8, 8))
        return SimpleNamespace(latents=torch.cat((pooled, pooled.mean(1, keepdim=True)), dim=1))

    def decode(self, latents, return_dict):
        return (latents,)


@pytest.fixture
def model_and_calls(monkeypatch):
    monkeypatch.setattr(pipeline_wan_i2v, "get_classifier_free_guidance_rank", lambda: 0)
    monkeypatch.setattr(pipeline_wan_i2v, "get_classifier_free_guidance_world_size", lambda: 1)
    calls = []
    model = object.__new__(xFuserWan22I2VModel)
    model.config = SimpleNamespace(
        use_spd=True,
        spd_scales=(0.5, 1.0),
        spd_tolerance=0.01,
        spd_full_steps=5,
        spd_window=0.0,
        cache_method=None,
    )
    model.pipe = pipeline_wan_i2v.xFuserWanImageToVideoPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=VAE(),
        scheduler=UniPCMultistepScheduler(
            prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0, final_sigmas_type="zero"
        ),
        transformer=Transformer("high", calls),
        transformer_2=Transformer("low", calls),
        boundary_ratio=0.9,
    )
    model.pipe.set_progress_bar_config(disable=True)
    monkeypatch.setattr(model.pipe, "encode_prompt", lambda **kwargs: (torch.ones(1, 4, 8), torch.zeros(1, 4, 8)))
    return model, calls


def inputs(**overrides):
    return {
        "image": Image.new("RGB", (96, 160), (200, 80, 40)),
        "prompt": "a cat",
        "negative_prompt": "",
        "height": 160,
        "width": 96,
        "num_frames": 9,
        "num_inference_steps": 40,
        "guidance_scale": 3.5,
        "guidance_scale_2": None,
        "seed": 0,
        **overrides,
    }


@pytest.mark.parametrize("cache_method", [None, "dbcache"], ids=["uncached", "before-cache-setup"])
def test_wan_expands_before_last_high_noise_step_and_keeps_both_cfg_branches_full_size_afterward(
    model_and_calls, cache_method
):
    model, calls = model_and_calls
    model.config.cache_method = cache_method
    (first,) = model._run_pipe(inputs()).videos
    (expansion,) = model.pipe.spd_diagnostics["transitions"]

    assert (expansion["index"], expansion["old_grid"], expansion["new_grid"]) == (14, (10, 6), (20, 12))
    assert first.shape == (3, 20, 12, 4)
    assert first.dtype == np.float32 and np.isfinite(first).all()
    assert len(calls) == 80
    for call, (expert, timestep, shape) in enumerate(calls):
        step = call // 2
        assert expert == ("high" if step < 15 else "low")
        assert (timestep >= 900) == (step < 15)
        assert shape[-2:] == ((10, 6) if step < 14 else (20, 12))

    first_calls = calls.copy()
    calls.clear()
    model.config.spd_tolerance = 0.1
    (second,) = model._run_pipe(inputs()).videos
    np.testing.assert_array_equal(second, first)
    assert calls == first_calls


def test_wan_impossible_schedule_refuses_before_denoising_and_restores_native_hooks(model_and_calls):
    model, calls = model_and_calls
    with pytest.raises(ValueError, match="at least two high-noise steps"):
        model._run_pipe(inputs(num_inference_steps=2))
    assert not calls
    assert "prepare_latents" not in vars(model.pipe)
    assert "_xdit_spd_request" not in vars(model.pipe)
    assert not model.pipe.transformer._forward_pre_hooks and not model.pipe.transformer_2._forward_pre_hooks

    model.config.use_spd = False
    (native,) = model._run_pipe(inputs()).videos
    assert native.shape == (3, 20, 12, 4)
    assert native.dtype == np.float32 and np.isfinite(native).all()
    assert len(calls) == 80 and all(shape[-2:] == (20, 12) for _, _, shape in calls)
