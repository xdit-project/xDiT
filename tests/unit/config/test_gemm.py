"""Tests for the GEMM quantization options: the profile, the deprecated aliases and the YAML file."""

from types import SimpleNamespace

import pytest

from xfuser.config.gemm import GemmQuantizationSpec


@pytest.fixture(scope="module")
def runtime():
    pytest.importorskip("torch", reason="PyTorch is required for runner validation")
    from xfuser.config.args import xFuserArgs
    from xfuser.model_executor.models.runner_models import base_model
    from xfuser.model_executor.models.runner_models.loading import placement
    from xfuser.model_executor.models.runner_models.loading.meta_load import ModelLoader
    from xfuser.model_executor.models.runner_models.loading.quantization_plan import (
        QuantizationPlan,
    )

    class _StubModel(base_model.xFuserModel):
        """Concrete runner used to exercise base-class flag validation.

        xFuserModel is an ABC, so object.__new__ on it raises rather than
        producing the uninitialized instance these tests poke at.
        """

        def _load_model(self):
            raise NotImplementedError

        def _run_pipe(self, input_args):
            raise NotImplementedError

    return SimpleNamespace(
        args_cls=xFuserArgs,
        base=base_model,
        capabilities_cls=base_model.ModelCapabilities,
        model_cls=_StubModel,
        placement=placement,
        loader_cls=ModelLoader,
        plan_cls=QuantizationPlan,
    )


def _args(runtime, **overrides):
    values = {
        "model": "test/model",
        "use_hybrid_gemm_schedule": False,
    }
    values.update(overrides)
    return runtime.args_cls(**values)


@pytest.mark.parametrize(
    ("option", "profile"),
    [
        ("use_fp8_gemms", "fp8"),
        ("use_fp4_gemms", "low=fp4,high=fp8"),
        ("use_int8_gemms", "int8"),
    ],
)
def test_a_deprecated_format_option_selects_its_profile(runtime, option, profile):
    with pytest.warns(FutureWarning, match=f"--{option}"):
        config = _args(runtime, **{option: True})

    assert str(config.gemm_quantization_spec) == profile
    assert not getattr(config, option)


def test_explicit_profile_wins_over_deprecated_format_option(runtime):
    with pytest.warns(FutureWarning, match="ignored"):
        config = _args(runtime, gemm_quantization="fp6", use_fp8_gemms=True)

    assert str(config.gemm_quantization_spec) == "fp6"


@pytest.mark.parametrize("other", ["use_fp8_gemms", "use_fp4_gemms"])
def test_deprecated_int8_option_cannot_combine_with_another_format_option(runtime, other):
    with pytest.raises(ValueError, match="cannot be combined"):
        _args(runtime, use_int8_gemms=True, **{other: True})


def test_deprecated_text_encoder_option_is_an_alias(runtime):
    with pytest.warns(FutureWarning, match="--use_fp8_text_encoder"):
        config = _args(runtime, gemm_quantization="fp8", use_fp8_text_encoder=True)

    assert config.quantize_text_encoder
    assert not config.use_fp8_text_encoder


@pytest.mark.parametrize(
    ("option", "setting", "replace"),
    [
        (
            "fp8_precision_override_prefix_patterns",
            "gemm_high_precision_prefix_patterns",
            "_gemm_prefix_patterns_replace",
        ),
        (
            "fp8_precision_override_suffix_patterns",
            "gemm_high_precision_suffix_patterns",
            "_gemm_suffix_patterns_replace",
        ),
    ],
)
def test_a_deprecated_pattern_option_sets_the_high_precision_patterns(runtime, option, setting, replace):
    with pytest.warns(FutureWarning, match=f"--{option}"):
        config = _args(runtime, gemm_quantization="low=fp4,high=fp8", **{option: "0.,1."})

    assert getattr(config, setting) == "0.,1."
    assert getattr(config, replace)
    assert getattr(config, option) is None
    config._validate_gemm_quantization_flags()


@pytest.mark.parametrize("profile", [None, "none", "fp4", "fp8"])
def test_deprecated_pattern_options_require_a_tiered_profile(runtime, profile):
    with pytest.raises(ValueError, match="require a tiered GEMM quantization profile"), pytest.warns(FutureWarning):
        _args(runtime, gemm_quantization=profile, fp8_precision_override_prefix_patterns="0.")


def test_gemm_config_wins_over_deprecated_pattern_options(runtime, tmp_path):
    path = tmp_path / "gemm.yaml"
    path.write_text("gemm_high_precision_prefix_patterns: ['5.']\n")

    with pytest.warns(FutureWarning, match="ignored"):
        config = _args(
            runtime,
            gemm_quantization="low=fp4,high=fp8",
            gemm_config=str(path),
            fp8_precision_override_prefix_patterns="0.",
        )

    assert config.gemm_high_precision_prefix_patterns == "5."
    assert not config._gemm_prefix_patterns_replace


@pytest.mark.parametrize(
    "raw",
    [
        "low=int8,high=fp8",
        "low=fp4,high=int8",
        "low=int8,high=fp4",
        "low=fp6,high=fp8",
        "low=int8,high=fp6",
        "low=fp4,high=fp6",
    ],
)
def test_any_distinct_pair_is_accepted(runtime, raw):
    """The options accept each pair of formats. The model and the loader check what they support."""
    config = _args(runtime, gemm_quantization=raw)

    config._validate_gemm_quantization_flags()


@pytest.mark.parametrize("raw", ["low=int8,high=fp8", "low=int8,high=fp4", "low=fp4,high=fp8"])
def test_a_runner_declaring_both_formats_accepts_the_tiered_pair(runtime, raw):
    """A runner accepts each profile whose formats it declares."""
    spec = GemmQuantizationSpec.parse(raw)
    model = object.__new__(runtime.model_cls)
    model.settings = SimpleNamespace(
        model_name="test/model",
        valid_tasks=[],
        step_cache_config={},
        model_output_type="image",
        fps=None,
    )
    model.capabilities = runtime.capabilities_cls(gemm_formats=frozenset(spec.formats - {"none"}))

    model._validate_config(_args(runtime, gemm_quantization=raw))


def test_unsupported_runner_rejects_fp8_text_encoder_via_capability_validation(
    runtime,
):
    model = object.__new__(runtime.model_cls)
    model.settings = SimpleNamespace(model_name="test/model", valid_tasks=[])
    model.capabilities = runtime.capabilities_cls(gemm_formats=frozenset({"fp8"}))
    config = _args(
        runtime,
        gemm_quantization="fp8",
        quantize_text_encoder=True,
    )

    with pytest.raises(
        ValueError,
        match="does not support quantize_text_encoder",
    ):
        model._validate_config(config)


def test_supported_runner_logs_when_text_encoder_targets_remain_bf16(runtime, monkeypatch):
    messages = []
    model = object.__new__(runtime.model_cls)
    from xfuser.model_executor.quant.targets import GemmTargets, Select

    model.settings = SimpleNamespace(
        gemm_targets=GemmTargets(
            transformer=Select(roots=("transformer.blocks",)),
            text_encoder=Select(roots=("text_encoder.layers",)),
        ),
    )
    config = _args(runtime, gemm_quantization="fp8")
    monkeypatch.setattr(runtime.base, "log", messages.append)

    model._update_model_settings(config)

    assert len(messages) == 1
    assert "text-encoder target(s) stay bf16" in messages[0]


@pytest.mark.parametrize(
    ("value", "formats"),
    [
        ("fp8", {"fp8"}),
        ("fp4", {"fp4"}),
        ("fp6", {"fp6"}),
        ("int8", {"int8"}),
        ("low=fp4,high=fp8", {"fp4", "fp8"}),
        ("low=fp4,high=fp6", {"fp4", "fp6"}),
    ],
)
def test_the_profile_is_the_representation(runtime, value, formats):
    config = _args(runtime, gemm_quantization=value)

    assert str(config.gemm_quantization_spec) == value
    assert config.gemm_quantization_spec.formats == formats


def test_runner_parser_accepts_explicit_gemm_profile(runtime):
    from xfuser.config.args import FlexibleArgumentParser

    parser = runtime.args_cls.add_runner_args(FlexibleArgumentParser())
    assert "--use_fp6_gemms" not in parser._option_string_actions
    parsed = parser.parse_args(["--model", "test/model", "--gemm-quantization", "low=fp4,high=fp6"])
    config = runtime.args_cls.from_runner_args(vars(parsed))

    assert config.gemm_quantization_spec.formats == {"fp4", "fp6"}


def test_any_profile_can_include_the_text_encoder(runtime):
    """The flag says to include the encoder, not which format to give it."""
    for profile in ("fp8", "fp4", "low=fp4,high=fp8", "low=fp4,high=fp6"):
        _args(
            runtime,
            gemm_quantization=profile,
            quantize_text_encoder=True,
        )._validate_gemm_quantization_flags()


def test_including_the_text_encoder_needs_a_profile(runtime):
    with pytest.raises(ValueError, match="requires a --gemm_quantization profile"):
        _args(
            runtime,
            gemm_quantization="none",
            quantize_text_encoder=True,
        )._validate_gemm_quantization_flags()


def test_yaml_schedule_conflicts_with_simple_schedule_flags(runtime, tmp_path):
    path = tmp_path / "gemm.yaml"
    path.write_text("hybrid_gemm_schedule: [fp8, fp4]\n")

    with pytest.raises(ValueError, match="cannot be combined"):
        _args(
            runtime,
            gemm_quantization="low=fp4,high=fp8",
            gemm_config=str(path),
            use_hybrid_gemm_schedule=True,
        )


@pytest.mark.parametrize("high_format", ["fp6", "a6w4"])
def test_yaml_schedule_expands_over_wan_cfg_calls(runtime, monkeypatch, high_format):
    captured = {}
    state = SimpleNamespace(
        set_gemm_schedule=lambda schedule, total_steps: captured.update(
            schedule=schedule.use_high_precision_schedule,
            total_steps=total_steps,
        )
    )
    model = object.__new__(runtime.model_cls)
    model.config = SimpleNamespace(
        hybrid_gemm_schedule=f"{high_format},fp4",
        gemm_quantization_spec=GemmQuantizationSpec("fp4", high_format),
    )
    model._calculate_hybrid_attention_step_multiplier = lambda input_args: 2
    monkeypatch.setattr(runtime.base, "get_runtime_state", lambda: state)
    monkeypatch.setattr(runtime.base, "log", lambda *args, **kwargs: None)

    model._setup_hybrid_gemm_schedule(
        {
            "num_inference_steps": 2,
            "num_hybrid_gemm_high_precision_steps": None,
        }
    )

    assert captured == {
        "schedule": [True, True, False, False],
        "total_steps": 4,
    }


@pytest.mark.parametrize("high_format", ["fp6", "a6w4"])
def test_profile_supports_simple_hybrid_schedule(runtime, high_format):
    config = _args(
        runtime,
        gemm_quantization=f"low=fp4,high={high_format}",
        use_hybrid_gemm_schedule=True,
        num_hybrid_gemm_high_precision_steps=1,
    )

    config._validate_gemm_quantization_flags()


def test_the_registry_has_a_backend_for_each_format_of_the_parser():
    from xfuser.config.gemm import GEMM_FORMATS
    from xfuser.model_executor.models.runner_models.loading import backend_adapters  # noqa: F401
    from xfuser.model_executor.models.runner_models.loading.quant_adapter import REGISTRY

    assert {format_name for format_name, _ in REGISTRY} == set(GEMM_FORMATS)


@pytest.mark.parametrize(
    "raw", ["fp5", "low=fp4,high=fp5", "low=fp4,high=fp4", "low=fp4,high=none", "fp4,fp8", "low=fp4"]
)
def test_the_profile_refuses_an_unknown_or_malformed_value(raw):
    with pytest.raises(ValueError):
        GemmQuantizationSpec.parse(raw)


def test_a_yaml_schedule_can_name_each_format(tmp_path):
    from xfuser.config.gemm import GEMM_FORMATS, load_gemm_config

    path = tmp_path / "gemm.yaml"
    path.write_text("hybrid_gemm_schedule: [" + ", ".join(GEMM_FORMATS) + "]\n")

    assert load_gemm_config(str(path)).settings["hybrid_gemm_schedule"] == ",".join(GEMM_FORMATS)

    path.write_text("hybrid_gemm_schedule: [fp8, bf16]\n")
    with pytest.raises(ValueError, match="must name a quantization format"):
        load_gemm_config(str(path))
