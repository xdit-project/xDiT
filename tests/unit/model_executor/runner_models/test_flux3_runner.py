import functools
import inspect
from types import SimpleNamespace

import pytest
import torch
from PIL import Image


@pytest.fixture
def build_flux3(monkeypatch):
    from xfuser import xFuserArgs
    from xfuser.runner import xFuserModelRunner

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    runner = object.__new__(xFuserModelRunner)

    def _build(name="FLUX.3-image-klein", **config):
        return runner._select_model(name, xFuserArgs(model=name, **config))

    return _build


def _args(**overrides):
    args = {
        "prompt": ["a bison"],
        "dataset_path": None,
        "height": None,
        "width": None,
        "num_inference_steps": 16,
        "seed": 0,
        "input_images": [],
    }
    return {**args, **overrides}


@pytest.mark.parametrize(
    ("name", "checkpoint"),
    [
        ("FLUX.3-image-klein", "black-forest-labs/flux-3-image-klein"),
        ("flux-3-image-klein", "black-forest-labs/flux-3-image-klein"),
        ("black-forest-labs/flux-3-image-klein", "black-forest-labs/flux-3-image-klein"),
        ("FLUX.3-image-klein-base", "black-forest-labs/flux-3-image-klein-base"),
        ("flux-3-image-klein-base", "black-forest-labs/flux-3-image-klein-base"),
        ("black-forest-labs/flux-3-image-klein-base", "black-forest-labs/flux-3-image-klein-base"),
    ],
)
def test_name_selects_its_checkpoint(build_flux3, name, checkpoint):
    model = build_flux3(name)

    assert model.loader.checkpoint_request().model_name_or_path == checkpoint


def test_batching_more_than_one_prompt_per_call_is_refused(build_flux3):
    with pytest.raises(ValueError, match="--batch_size must be 1"):
        build_flux3(batch_size=2)


def test_the_distilled_model_refuses_cfg_parallel(build_flux3):
    with pytest.raises(ValueError, match="does not support use_cfg_parallel"):
        build_flux3(use_cfg_parallel=True)


def test_the_base_model_validates_with_cfg_parallel(build_flux3):
    # Construction validates the config and raises for a flag the model does not support.
    build_flux3("FLUX.3-image-klein-base", use_cfg_parallel=True)


@pytest.mark.parametrize("name", ["FLUX.3-image-klein", "FLUX.3-image-klein-base"])
def test_both_checkpoints_accept_capture_phase_profiling(build_flux3, name):
    # Construction validates the config and raises for a flag the model does not support.
    build_flux3(name, profile_capture_phase=True)


@pytest.mark.parametrize(("cfg_parallel", "ulysses_degree"), [(False, 4), (True, 2)])
def test_base_dbcache_requires_the_supported_cfg_layout(build_flux3, cfg_parallel, ulysses_degree):
    with pytest.raises(ValueError, match="DBCache requires CFG parallel with Ulysses degree 4"):
        build_flux3(
            "FLUX.3-image-klein-base",
            cache_method="dbcache",
            use_cfg_parallel=cfg_parallel,
            ulysses_degree=ulysses_degree,
        )


def test_distilled_flux3_refuses_dbcache(build_flux3):
    with pytest.raises(ValueError, match="does not support step caching"):
        build_flux3(cache_method="dbcache")


def test_distilled_flux3_refuses_spd(build_flux3):
    with pytest.raises(ValueError, match="does not support --use_spd"):
        build_flux3(use_spd=True)


def test_base_flux3_spd_checks_its_smallest_stage_and_its_step_count(build_flux3):
    name = "FLUX.3-image-klein-base"
    with pytest.raises(ValueError, match="supports --spd_scales from 0.25"):
        build_flux3(name, use_spd=True, spd_scales=(0.2, 1.0))

    model = build_flux3(name, use_spd=True, spd_scales=(0.25, 0.5, 0.75, 1.0), spd_full_steps=5)
    model._validate_args(_args(num_inference_steps=7))
    with pytest.raises(ValueError, match="at most 4 of them at full size first, got 5"):
        model._validate_args(_args(num_inference_steps=6))


def test_base_flux3_spd_at_full_scale_only_is_off(build_flux3):
    name = "FLUX.3-image-klein-base"
    off, on = build_flux3(name), build_flux3(name, use_spd=True, spd_scales=(1.0,))

    on._validate_args(_args(num_inference_steps=1))
    assert on._compile_warmup_steps({"num_inference_steps": 50}) == off._compile_warmup_steps(
        {"num_inference_steps": 50}
    )


def test_base_flux3_spd_accepts_the_supported_dbcache_layout(build_flux3):
    build_flux3(
        "FLUX.3-image-klein-base",
        use_spd=True,
        cache_method="dbcache",
        use_cfg_parallel=True,
        ulysses_degree=4,
    )


def test_cfg_parallel_without_guidance_is_refused(build_flux3):
    model = build_flux3("FLUX.3-image-klein-base", use_cfg_parallel=True)

    with pytest.raises(ValueError, match="--guidance_scale 1 disables it"):
        model._validate_args(_args(guidance_scale=1.0))


@pytest.mark.parametrize(
    ("name", "config", "guidance_scale", "calls_per_step"),
    [
        ("FLUX.3-image-klein", {}, None, 1),
        ("FLUX.3-image-klein-base", {}, 3.5, 2),
        ("FLUX.3-image-klein-base", {"use_cfg_parallel": True}, 3.5, 1),
        ("FLUX.3-image-klein-base", {}, 1.0, 1),
        # The guider keeps both branches at any scale other than 1.
        ("FLUX.3-image-klein-base", {}, 0.5, 2),
    ],
)
def test_hybrid_schedules_count_every_transformer_call(build_flux3, name, config, guidance_scale, calls_per_step):
    model = build_flux3(name, **config)

    assert model._calculate_hybrid_attention_step_multiplier(_args(guidance_scale=guidance_scale)) == calls_per_step


@pytest.mark.parametrize(
    ("attention_schedule", "gemm_schedule", "warmup_steps"),
    [(False, False, 2), (False, True, None), (True, False, None)],
)
def test_compile_warmup_runs_a_whole_schedule(
    build_flux3, monkeypatch, attention_schedule, gemm_schedule, warmup_steps
):
    model = build_flux3()
    state = SimpleNamespace(
        has_attention_schedule=lambda: attention_schedule,
        has_gemm_schedule=lambda: gemm_schedule,
    )
    base_model = "xfuser.model_executor.models.runner_models.base_model"
    monkeypatch.setattr(f"{base_model}.runtime_state_is_initialized", lambda: True)
    monkeypatch.setattr(f"{base_model}.get_runtime_state", lambda: state)

    assert model._compile_warmup_steps(_args()) == warmup_steps


def test_the_compiled_text_encoder_keeps_leaf_level_offload(build_flux3):
    model = build_flux3()

    assert "text_encoder" in model._get_compiled_pipe_components()
    assert model._block_level_offload_components() == ["transformer"]


def test_negative_prompt_is_refused(build_flux3):
    model = build_flux3()

    with pytest.raises(ValueError, match="does not accept a negative prompt"):
        model._validate_args(_args(negative_prompt="blurry"))


def test_size_off_the_token_grid_is_refused(build_flux3):
    model = build_flux3()

    with pytest.raises(ValueError, match="--width divisible by 16, got 1000"):
        model._validate_args(_args(height=1024, width=1000))


def test_text_to_image_defaults_to_1024_square(build_flux3):
    model = build_flux3()

    args = model._preprocess_args_images(_args())

    assert (args["height"], args["width"]) == (1024, 1024)


def test_edit_leaves_the_size_to_the_reference(build_flux3, monkeypatch):
    model = build_flux3()
    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.base_model.load_image",
        lambda path: Image.new("RGB", (1600, 900)),
    )

    args = model._preprocess_args_images(_args(input_images=["ref.png"]))

    assert (args["height"], args["width"]) == (None, None)


def test_resizing_references_needs_a_target_size(build_flux3, monkeypatch):
    model = build_flux3()
    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.base_model.load_image",
        lambda path: Image.new("RGB", (1600, 900)),
    )

    with pytest.raises(ValueError, match="--resize_input_images needs --height and --width"):
        model._preprocess_args_images(_args(input_images=["ref.png"], resize_input_images=True))


class _RecordingTransformer:
    def __init__(self):
        self.releases = 0

    def release_step_constants(self):
        self.releases += 1


class _RecordingPipe:
    def __init__(self, size):
        self.size = size
        self.calls = []
        self.transformer = _RecordingTransformer()

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return [Image.new("RGB", self.size)]


def test_each_prompt_is_its_own_pipeline_call(build_flux3):
    model = build_flux3()
    model.pipe = _RecordingPipe((1360, 768))
    reference = Image.new("RGB", (1600, 900))

    output = model._run_pipe(_args(prompt=["a bison", "a heron"], input_images=[reference], max_sequence_length=512))

    assert [call["prompt"] for call in model.pipe.calls] == ["a bison", "a heron"]
    assert all(call["image"] == [reference] for call in model.pipe.calls)
    assert all(call["max_sequence_length"] == 512 for call in model.pipe.calls)
    # Edits are sized by the pipeline; the saved name follows the image it produced.
    assert [(a["prompt"], a["height"], a["width"]) for a in output.pipe_args] == [
        ("a bison", 768, 1360),
        ("a heron", 768, 1360),
    ]


def test_a_seed_draws_the_same_noise_as_a_cpu_generator(build_flux3):
    # The model card seeds a CPU generator; the runner has to match it to reproduce its images.
    model = build_flux3()
    model.pipe = _RecordingPipe((1024, 1024))

    model._run_pipe(_args(seed=7))

    generator = model.pipe.calls[0]["generator"]
    assert generator.device.type == "cpu"
    assert torch.equal(torch.randn(4, generator=generator), torch.randn(4, generator=torch.Generator().manual_seed(7)))


def test_a_call_releases_the_transformers_step_constants(build_flux3):
    model = build_flux3()
    model.pipe = _RecordingPipe((1024, 1024))

    model._run_pipe(_args(prompt=["a bison", "a heron"]))

    assert model.pipe.transformer.releases == 1


def test_the_base_model_runs_the_requested_guidance_and_negative_prompt(build_flux3):
    model = build_flux3("FLUX.3-image-klein-base")
    pipe = _RecordingPipe((1024, 1024))
    pipe.guider = SimpleNamespace(guidance_scale=3.5)
    model.pipe = pipe

    model._run_pipe(_args(guidance_scale=5.0, negative_prompt="blurry", num_inference_steps=50))

    assert pipe.guider.guidance_scale == 5.0
    assert pipe.calls[0]["negative_prompt"] == "blurry"
    assert pipe.calls[0]["num_inference_steps"] == 50


class _Transformer(torch.nn.Module):
    def forward(self, hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids):
        return hidden_states + 1


class _OpaqueWrapper(torch.nn.Module):
    """Stands in for FSDP1: the inner module behind a forward(*args, **kwargs)."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def test_a_wrapped_transformer_still_shows_its_forward_parameters(build_flux3):
    model = build_flux3()
    model.pipe = SimpleNamespace(transformer=_OpaqueWrapper(_Transformer()))

    model._expose_transformer_signature()

    transformer = model.pipe.transformer
    assert {"img_ids", "txt_ids"} <= set(inspect.signature(transformer.forward).parameters)
    out = transformer(torch.zeros(1), encoder_hidden_states=None, timestep=None, img_ids=None, txt_ids=None)
    assert torch.equal(out, torch.ones(1))


def test_an_unwrapped_transformer_is_left_alone(build_flux3):
    model = build_flux3()
    transformer = _Transformer()
    model.pipe = SimpleNamespace(transformer=transformer)

    model._expose_transformer_signature()

    assert "forward" not in vars(transformer)


@pytest.mark.parametrize("cfg_parallel", [False, True])
def test_the_branches_of_cfg_parallel_share_the_image_blocks(build_flux3, monkeypatch, cfg_parallel):
    from xfuser.model_executor.models.runner_models.base_model import xFuserModel

    model, calls = build_flux3("FLUX.3-image-klein-base", use_cfg_parallel=cfg_parallel), []
    transformer = _Transformer()
    transformer.share_image_blocks = lambda: calls.append("share")
    model.pipe = SimpleNamespace(transformer=_OpaqueWrapper(transformer))
    monkeypatch.setattr(
        xFuserModel, "_post_load_and_state_initialization", lambda self, input_args: calls.append("load")
    )

    model._post_load_and_state_initialization({})

    assert calls == (["load", "share"] if cfg_parallel else ["load"])


@pytest.mark.parametrize(
    ("guidance_scale", "cfg_parallel", "forwards"),
    [(3.5, False, 2), (3.5, True, 1), (1.0, False, 1)],
)
def test_a_guided_base_step_counts_both_branches(build_flux3, guidance_scale, cfg_parallel, forwards):
    """Per-step schedules count forwards; a guided step on one rank group runs two."""
    model = build_flux3("FLUX.3-image-klein-base", use_cfg_parallel=cfg_parallel)

    assert model._calculate_hybrid_attention_step_multiplier({"guidance_scale": guidance_scale}) == forwards


def test_the_distilled_model_runs_one_forward_per_step(build_flux3):
    assert build_flux3()._calculate_hybrid_attention_step_multiplier({"guidance_scale": None}) == 1


def test_the_blocks_take_the_fp8_input_kernel_after_cpu_offload_is_set_up(build_flux3, monkeypatch):
    """A block with an offload hook keeps its forward, so the hooks come first."""
    from xfuser.model_executor.models.runner_models import base_model

    transformer_flux3 = pytest.importorskip("xfuser.model_executor.models.transformers.transformer_flux3")
    model, steps = build_flux3(), []
    model.pipe = SimpleNamespace(transformer="transformer")
    monkeypatch.setattr(base_model.xFuserModel, "_enable_options", lambda self: steps.append("offload"))
    monkeypatch.setattr(transformer_flux3, "use_fp8_input_kernel", lambda transformer: steps.append(transformer) or 3)

    model._enable_options()

    assert steps == ["offload", "transformer"]


def test_the_window_needs_a_backend_that_serves_it(build_flux3, monkeypatch):
    from dataclasses import replace

    from xfuser.core.attention import registry
    from xfuser.core.attention.requirements import ALWAYS, NEVER
    from xfuser.model_executor.models.runner_models import flux3

    get = registry.get
    served = {"AITER_BF16", "AITER_FP8"}

    def on_this_gpu(backend):
        return replace(get(backend), windowed=ALWAYS if backend.name in served else NEVER)

    monkeypatch.setattr(registry, "get", on_this_gpu)
    monkeypatch.setattr(flux3, "prefer_mha_v4", lambda *args, **kwargs: None)
    base = functools.partial(build_flux3, "FLUX.3-image-klein-base", use_spd=True, spd_window=1.0)
    for backend in ("AITER_BF16", "aiter_bf16", "aiter_fp8"):
        base(attention_backend=backend)
    with pytest.raises(ValueError, match="cannot use AITER_MXFP4"):
        base(attention_backend="aiter_mxfp4")
    with pytest.raises(ValueError, match="needs --attention_backend"):
        base()
    base(attention_backend="aiter_mxfp4", spd_scales=(1.0,))

    # Automatic backend selection on a supported GPU resolves to AITER_BF16 and passes validation.
    def auto_bf16(settings, *_args, **_kwargs):
        settings.default_attention_backend = "AITER_BF16"

    monkeypatch.setattr(flux3, "prefer_mha_v4", auto_bf16)
    base()


def test_attention_window_stays_on_cpu_across_fsdp1_kwargs():
    """FSDP1 moves tensors inside tuple/NamedTuple forward kwargs; AttentionWindow must keep half on CPU."""
    import torch
    from torch.distributed.fsdp._runtime_utils import _to_kwargs

    from xfuser.core.attention.spec import ATTENTION_WINDOW_KEY, AttentionWindow

    window = AttentionWindow(torch.tensor(256), text=80)
    _, (moved_kwargs,) = _to_kwargs(
        (), {"attention_kwargs": {ATTENTION_WINDOW_KEY: window}}, torch.device("meta"), False
    )
    moved = moved_kwargs["attention_kwargs"][ATTENTION_WINDOW_KEY]
    assert moved.half.device.type == "cpu"
    assert int(moved.half) == 256 and moved.text == 80


def test_the_window_refuses_step_caching(build_flux3):
    with pytest.raises(ValueError, match="spd_window does not support --cache_method"):
        build_flux3(
            "FLUX.3-image-klein-base",
            use_spd=True,
            spd_window=1.0,
            attention_backend="aiter_bf16",
            cache_method="dbcache",
            use_cfg_parallel=True,
            ulysses_degree=4,
        )
