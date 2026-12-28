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


def test_base_flux3_spd_requires_a_calibrated_scale_and_grid(build_flux3):
    name = "FLUX.3-image-klein-base"
    with pytest.raises(ValueError, match="requires --spd_scales"):
        build_flux3(name, use_spd=True, spd_scales=(0.5, 0.75, 1.0))

    model = build_flux3(name, use_spd=True, spd_scales=(0.75, 1.0))
    with pytest.raises(ValueError, match="requires an effective output"):
        model.spd_power(0.375, (128, 512))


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


@pytest.mark.parametrize(
    ("variable", "autotune", "sdma", "seen", "message"),
    [
        ("1", False, False, None, "3 of 3 blocks LayerNorm-modulate and FP8-quantize their input in one kernel."),
        ("1", False, True, {"deterministic": True}, "3 of 3 blocks"),
        ("1", True, False, "unasked", "the others do not: --inductor_autotune_reductions is set."),
        ("0", False, False, "unasked", None),
        (None, False, False, "unasked", None),
    ],
    ids=["set", "set-with-the-overlap", "autotuned", "off", "unset"],
)
def test_the_fp8_input_kernel_is_set_up_before_compilation(
    build_flux3, monkeypatch, variable, autotune, sdma, seen, message
):
    """XFUSER_FLUX3_LN_MOD_FP8=1: with the options the transformer compiles with, before the blocks are compiled."""
    from xfuser.model_executor.models.runner_models import base_model, flux3
    from xfuser.model_executor.models.transformers import transformer_flux3

    if variable is None:
        monkeypatch.delenv("XFUSER_FLUX3_LN_MOD_FP8", raising=False)
    else:
        monkeypatch.setenv("XFUSER_FLUX3_LN_MOD_FP8", variable)
    model = build_flux3("FLUX.3-image-klein-base")
    monkeypatch.setattr(model.config, "inductor_autotune_reductions", autotune)
    blocks = [object() for _ in range(3)]
    transformer = SimpleNamespace(
        txt_mode_blocks=blocks[:1],
        mode_blocks={"image": blocks[1:2], "image_cond": []},
        single_transformer_blocks=blocks[2:],
    )
    model.pipe = SimpleNamespace(transformer=transformer)
    steps, logged = [], []
    monkeypatch.setattr(model, "_get_compile_mode", lambda: "reduce-overhead")
    monkeypatch.setattr(flux3.usp_sdma, "uses_sdma", lambda: sdma)
    monkeypatch.setattr(
        flux3.usp_sdma, "compile_kwargs", lambda mode, module: {"mode": None, "options": {"deterministic": True}}
    )
    monkeypatch.setattr(
        transformer_flux3, "use_fp8_input_kernel", lambda b, options: steps.append((b, options)) or (len(b), None)
    )
    monkeypatch.setattr(base_model.xFuserModel, "_compile_model", lambda self, input_args: steps.append("compile"))
    monkeypatch.setattr(flux3, "log", lambda text, **kwargs: logged.append(text))
    monkeypatch.setattr(flux3.logger, "warning", logged.append)

    model._compile_model({})

    assert steps == ([] if seen == "unasked" else [(blocks, seen)]) + ["compile"]
    assert [message in text for text in logged] == ([] if message is None else [True])


@pytest.mark.parametrize("compiled", [False, True])
def test_the_fp8_input_kernel_warns_without_torch_compile(build_flux3, monkeypatch, compiled):
    from xfuser.model_executor.models.runner_models import base_model, flux3

    monkeypatch.setenv("XFUSER_FLUX3_LN_MOD_FP8", "1")
    model = build_flux3("FLUX.3-image-klein-base")
    monkeypatch.setattr(model.config, "use_torch_compile", compiled)
    monkeypatch.setattr(model, "_expose_transformer_signature", lambda: None)
    monkeypatch.setattr(base_model.xFuserModel, "_post_load_and_state_initialization", lambda self, input_args: None)
    logged = []
    monkeypatch.setattr(flux3.logger, "warning", logged.append)

    model._post_load_and_state_initialization({})

    assert ["does nothing without --use_torch_compile" in text for text in logged] == ([] if compiled else [True])
