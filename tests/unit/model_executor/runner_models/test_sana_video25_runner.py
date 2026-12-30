"""Runner contract for SANA-Video 2.5: which layouts and requests the base and few-step runners accept.

Ulysses splits the 16 heads of the softmax anchor layers, so a degree that does not divide 16 is refused at
config time, before 34 GB of weights are read. CFG parallel splits the base model's guided passes and is refused
for the few-step model, which samples without guidance. The model generates one clip of whole seconds per request.
"""

import pytest

pytest.importorskip("diffusers")

from xfuser import xFuserArgs  # noqa: E402
from xfuser.model_executor.models.runner_models.sana_video25 import (  # noqa: E402
    xFuserSanaVideo25FewStepModel,
    xFuserSanaVideo25Model,
)


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def _base(**config):
    return xFuserSanaVideo25Model(xFuserArgs(model="SANA-Video-2.5", **config))


def _fewstep(**config):
    return xFuserSanaVideo25FewStepModel(xFuserArgs(model="SANA-Video-2.5-fewstep", **config))


def _args(**overrides):
    args = {
        "prompt": "a",
        "dataset_path": None,
        "height": 768,
        "width": 1344,
        "num_frames": 120,
        "num_inference_steps": 8,
        "guidance_scale": None,
        "flow_shift": None,
        "negative_prompt": None,
        "input_images": [],
    }
    args.update(overrides)
    return args


@pytest.mark.parametrize("runner", [_base, _fewstep])
@pytest.mark.parametrize("ulysses_degree", [1, 2, 4, 8])
def test_ulysses_degrees_that_divide_the_softmax_heads_are_accepted(runner, ulysses_degree):
    runner(ulysses_degree=ulysses_degree)


@pytest.mark.parametrize("ulysses_degree", [3, 5, 6])
def test_ulysses_degree_must_divide_the_16_softmax_heads(ulysses_degree):
    with pytest.raises(ValueError, match="16 attention heads.*--ulysses_degree must divide 16"):
        _base(ulysses_degree=ulysses_degree)


def test_cfg_parallel_is_accepted_for_the_guided_base_model():
    _base(use_cfg_parallel=True, ulysses_degree=4)


@pytest.mark.parametrize(
    ("runner", "config"),
    [
        (_fewstep, {"use_cfg_parallel": True}),
        (_base, {"data_parallel_degree": 2}),
        (_base, {"pipefusion_parallel_degree": 2}),
        (_fewstep, {"data_parallel_degree": 2}),
        (_base, {"use_parallel_vae": True}),
    ],
)
def test_unsupported_parallelism_is_refused(runner, config):
    with pytest.raises(ValueError, match="does not support"):
        runner(**config)


@pytest.mark.parametrize(
    "config",
    [{"enable_model_cpu_offload": True}, {"enable_sequential_cpu_offload": True}, {"batch_size": 2}],
)
def test_offload_and_batching_are_refused(config):
    with pytest.raises(ValueError, match="does not support CPU offloading|one clip per request"):
        _base(**config)


@pytest.mark.parametrize("num_frames", [121, 100, 0])
def test_frame_counts_must_be_whole_seconds(num_frames):
    with pytest.raises(ValueError, match="positive multiple of 24"):
        _base()._validate_args(_args(num_frames=num_frames))


def test_whole_seconds_are_accepted():
    _base()._validate_args(_args(num_frames=48))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"prompt": ["a", "b"]}, "single --prompt"),
        ({"input_images": ["first.png"]}, "no --input_images"),
    ],
)
def test_one_text_prompt_per_request(overrides, match):
    with pytest.raises(ValueError, match=match):
        _base()._validate_args(_args(**overrides))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"num_inference_steps": 6}, "8 or 4 steps"),
        ({"num_inference_steps": 30}, "8 or 4 steps"),
        ({"guidance_scale": 6.0}, "without guidance"),
        ({"negative_prompt": "blurry"}, "without guidance"),
        ({"flow_shift": 12.0}, "noise schedule"),
    ],
)
def test_fewstep_model_refuses_what_it_cannot_honour(overrides, match):
    with pytest.raises(ValueError, match=match):
        _fewstep()._validate_args(_args(**overrides))


@pytest.mark.parametrize("steps", [4, 8])
def test_fewstep_model_accepts_its_two_step_grids(steps):
    _fewstep()._validate_args(_args(num_inference_steps=steps))


def test_fewstep_compile_warmup_runs_a_step_count_the_model_accepts():
    """The compile warmup shortens the schedule; the few-step sampler refuses anything but 8 or 4 steps."""
    model = _fewstep(use_torch_compile=True)
    steps = model._compile_warmup_steps(_args())
    model._validate_args(_args(num_inference_steps=steps))


def test_main_backend_must_serve_the_softmax_head_dimension():
    """The main backend runs only the 256-wide softmax attention; a 128-only backend would serve no call it gets."""
    with pytest.raises(ValueError, match="whose head dimension is 256"):
        _base(attention_backend="AITER_SAGE_V2")


def test_a_128_only_backend_is_accepted_as_cross_attention_backend():
    _base(attention_backend="SDPA", cross_attention_backend="AITER_SAGE_V2")
