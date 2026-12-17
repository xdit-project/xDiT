"""Runner contract for Kandinsky 6.0 Pro and Pro distill: what they accept, refuse, and hand the pipeline.

CPU only; the pipeline is replaced, nothing is downloaded.
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("diffusers.models.transformers.transformer_kandinsky6")

from xfuser.config import xFuserArgs  # noqa: E402
from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY  # noqa: E402
from xfuser.model_executor.models.runner_models.kandinsky6 import (  # noqa: E402
    xFuserKandinsky6ProDistillModel,
    xFuserKandinsky6ProModel,
)

_NAME = "kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers"
_PRO = "kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers"


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    """The runner's logging reads the launcher's rank variables, as xfuser/runner.py sets them."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def _model(tmp_path, **config):
    return xFuserKandinsky6ProDistillModel(xFuserArgs(model=_NAME, output_directory=str(tmp_path), **config))


def _pro(tmp_path, **config):
    return xFuserKandinsky6ProModel(xFuserArgs(model=_PRO, output_directory=str(tmp_path), **config))


def _args(model, **overrides):
    args = {"prompt": "a red fox in the snow", "dataset_path": None, "input_images": [], "seed": 0}
    args.update(overrides)
    return model.preprocess_args(args)


@pytest.mark.parametrize(
    "name, runner",
    [
        (_NAME, xFuserKandinsky6ProDistillModel),
        ("Kandinsky-6.0-Pro-distill", xFuserKandinsky6ProDistillModel),
        (_PRO, xFuserKandinsky6ProModel),
        ("Kandinsky-6.0-Pro", xFuserKandinsky6ProModel),
    ],
)
def test_every_name_selects_its_runner(name, runner):
    assert MODEL_REGISTRY[name] is runner


@pytest.mark.parametrize(
    "parallel",
    [{}, {"ulysses_degree": 8}, {"ring_degree": 8}, {"ulysses_degree": 4, "ring_degree": 2}],
)
def test_model_card_defaults_for_every_supported_layout(tmp_path, parallel):
    args = _args(_model(tmp_path, **parallel))

    assert (args["height"], args["width"], args["num_frames"]) == (480, 864, 121)
    assert (args["num_inference_steps"], args["guidance_scale"]) == (10, 1.0)


@pytest.mark.parametrize("ulysses_degree", [3, 64])
def test_ulysses_degree_must_divide_the_video_heads(tmp_path, ulysses_degree):
    with pytest.raises(ValueError, match="attention heads"):
        _model(tmp_path, ulysses_degree=ulysses_degree)


def test_cfg_parallel_is_refused(tmp_path):
    with pytest.raises(ValueError, match="use_cfg_parallel"):
        _model(tmp_path, use_cfg_parallel=True)


def test_guidance_is_refused(tmp_path):
    with pytest.raises(ValueError, match="guidance_scale must be 1.0"):
        _args(_model(tmp_path), guidance_scale=5.0)


def test_at_most_one_reference_image(tmp_path):
    with pytest.raises(ValueError, match="at most one input image"):
        _args(_model(tmp_path), input_images=["a.png", "b.png"])


def test_runtime_state_sees_the_video_stream(tmp_path):
    model = _model(tmp_path)
    # The released transformer config, which has no head count.
    config = SimpleNamespace(
        model_dim=4096, axes_dims=[32, 48, 48], patch_size=[1, 2, 2], in_visual_dim=16, visual_cond=True
    )
    model.pipe = SimpleNamespace(transformer=SimpleNamespace(config=config), vae_scale_factor_spatial=8)

    view = model._get_runtime_state_pipeline()

    assert view.transformer.config.num_attention_heads == 32
    assert view.transformer.config.attention_head_dim == 128
    assert view.transformer.config.patch_size == 2
    assert view.transformer.config.in_channels == 33
    assert view.vae_scale_factor == 8


def test_run_pipe_passes_the_reference_image_and_saves_stereo(tmp_path, monkeypatch):
    model = _model(tmp_path)
    calls = []

    def pipe(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(frames=np.zeros((1, 5, 16, 16, 3), np.float32), audio=np.zeros((1, 100), np.float32))

    class Pipe:
        _execution_device = "cpu"
        audio_sample_rate = 44100

        def __call__(self, **kwargs):
            return pipe(**kwargs)

    model.pipe = Pipe()
    image = object()
    args = _args(model, height=16, width=16, num_frames=5)
    args["input_images"] = [image]

    output = model._run_pipe(args)

    assert calls[0]["image"] is image
    assert calls[0]["guidance_scale"] == 1.0
    assert calls[0]["frame_rate"] == 24
    saved = []
    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.kandinsky6.encode_video",
        lambda clip, **kw: saved.append((clip.shape, tuple(kw["audio"].shape), kw["audio_sample_rate"])),
    )
    model.save_output(output)
    assert saved == [((5, 16, 16, 3), (2, 100), 44100)]


@pytest.mark.parametrize(
    "parallel",
    [{}, {"ulysses_degree": 8}, {"use_cfg_parallel": True, "ulysses_degree": 4}, {"use_cfg_parallel": True}],
)
def test_pro_model_card_defaults(tmp_path, parallel):
    args = _args(_pro(tmp_path, **parallel))

    assert (args["height"], args["width"], args["num_frames"]) == (480, 864, 121)
    assert (args["num_inference_steps"], args["guidance_scale"]) == (50, 5.0)


def test_pro_cfg_parallel_needs_guidance(tmp_path):
    with pytest.raises(ValueError, match="needs classifier-free guidance"):
        _args(_pro(tmp_path, use_cfg_parallel=True), guidance_scale=1.0)


@pytest.mark.parametrize(
    "cfg_parallel, guidance_scale, forwards_per_step", [(False, 5.0, 2), (True, 5.0, 1), (False, 1.0, 1)]
)
def test_pro_hybrid_schedules_count_forwards_per_step(tmp_path, cfg_parallel, guidance_scale, forwards_per_step):
    model = _pro(tmp_path, use_cfg_parallel=cfg_parallel)

    assert model._calculate_hybrid_attention_step_multiplier({"guidance_scale": guidance_scale}) == forwards_per_step


@pytest.mark.parametrize(
    "negative_prompt, expected", [("blurry, static", {"negative_prompt": "blurry, static"}), ("", {})]
)
def test_pro_passes_the_negative_prompt(tmp_path, negative_prompt, expected):
    model = _pro(tmp_path)
    calls = []

    class Pipe:
        _execution_device = "cpu"

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(frames=np.zeros((1, 5, 16, 16, 3), np.float32), audio=np.zeros((1, 10), np.float32))

    model.pipe = Pipe()
    model._run_pipe(_args(model, height=16, width=16, num_frames=5, negative_prompt=negative_prompt))

    assert calls[0]["guidance_scale"] == 5.0
    assert {k: v for k, v in calls[0].items() if k == "negative_prompt"} == expected


def test_distill_ignores_the_negative_prompt(tmp_path):
    model = _model(tmp_path)

    assert model._extra_pipe_kwargs({"negative_prompt": "blurry"}) == {}
