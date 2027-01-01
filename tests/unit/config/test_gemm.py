"""Regression tests for mutually-owned generic FP8/FP4 GEMM modes."""

from types import MethodType, SimpleNamespace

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
        "use_fp8_gemms": False,
        "use_fp4_gemms": False,
        "use_hybrid_gemm_schedule": False,
    }
    values.update(overrides)
    return runtime.args_cls(**values)


def test_args_reject_generic_fp8_and_fp4_without_hybrid_owner(runtime):
    config = _args(runtime, use_fp8_gemms=True, use_fp4_gemms=True)

    with pytest.raises(ValueError, match="cannot both be enabled"):
        config._validate_gemm_quantization_flags()


@pytest.mark.parametrize(
    "flags",
    [
        {"use_int8_gemms": True, "use_fp8_gemms": True},
        {"use_int8_gemms": True, "use_fp4_gemms": True},
        {
            "use_int8_gemms": True,
            "use_fp8_gemms": True,
            "use_fp4_gemms": True,
            "use_hybrid_gemm_schedule": True,
        },
    ],
)
def test_args_reject_int8_combined_with_fp8_or_fp4(runtime, flags):
    config = _args(runtime, **flags)

    with pytest.raises(ValueError, match="--use_int8_gemms cannot be combined"):
        config._validate_gemm_quantization_flags()


@pytest.mark.parametrize(
    "use_fp8_gemms",
    [False, True],
)
def test_args_allow_explicit_hybrid_schedule_to_own_fp8_inside_fp4(runtime, use_fp8_gemms):
    config = _args(
        runtime,
        use_fp8_gemms=use_fp8_gemms,
        use_fp4_gemms=True,
        use_hybrid_gemm_schedule=True,
    )

    config._validate_gemm_quantization_flags()


def test_base_model_validation_rejects_generic_fp8_and_fp4_early(runtime):
    model = object.__new__(runtime.model_cls)
    model.settings = SimpleNamespace(model_name="test/model", valid_tasks=[])
    model.capabilities = runtime.capabilities_cls(
        use_fp8_gemms=True,
        use_fp4_gemms=True,
        use_hybrid_gemm_schedule=True,
    )
    config = _args(runtime, use_fp8_gemms=True, use_fp4_gemms=True)

    with pytest.raises(ValueError, match="cannot both be enabled"):
        model._validate_config(config)


def test_base_model_uses_central_int8_conflict_validation(runtime):
    model = object.__new__(runtime.model_cls)
    model.settings = SimpleNamespace(model_name="test/model", valid_tasks=[])
    model.capabilities = runtime.capabilities_cls(
        use_int8_gemms=True,
        use_fp8_gemms=True,
    )
    config = _args(runtime, use_int8_gemms=True, use_fp8_gemms=True)

    with pytest.raises(ValueError, match="--use_int8_gemms cannot be combined"):
        model._validate_config(config)


def test_unsupported_runner_rejects_fp8_text_encoder_via_capability_validation(
    runtime,
):
    model = object.__new__(runtime.model_cls)
    model.settings = SimpleNamespace(model_name="test/model", valid_tasks=[])
    model.capabilities = runtime.capabilities_cls(use_fp8_gemms=True)
    config = _args(
        runtime,
        use_fp8_gemms=True,
        use_fp8_text_encoder=True,
    )

    with pytest.raises(
        ValueError,
        match="does not support use_fp8_text_encoder",
    ):
        model._validate_config(config)


def test_supported_runner_logs_when_text_encoder_targets_remain_bf16(runtime, monkeypatch):
    messages = []
    model = object.__new__(runtime.model_cls)
    model.settings = SimpleNamespace(
        fp8_text_encoder_module_list=["text_encoder.layers"],
    )
    config = _args(runtime, use_fp8_gemms=True)
    monkeypatch.setattr(runtime.base, "log", messages.append)

    model._update_model_settings(config)

    assert len(messages) == 1
    assert "text-encoder target(s) stay bf16" in messages[0]


def test_explicit_hybrid_fp4_owns_conversion_without_generic_fp8_walk(runtime, monkeypatch):
    calls = []
    model = object.__new__(runtime.model_cls)
    model.config = SimpleNamespace(
        fully_shard_degree=1,
        enable_model_cpu_offload=False,
        enable_sequential_cpu_offload=False,
        enable_group_cpu_offload=False,
        use_fp4_gemms=True,
        use_fp8_gemms=True,
        use_int8_gemms=False,
        use_hybrid_attn_schedule=False,
        use_hybrid_gemm_schedule=True,
        use_vae_channels_last_format=False,
        use_torch_compile=False,
    )
    model.settings = SimpleNamespace(
        fp8_precision_overrides=None,
        fp8_precision_override_suffixes=None,
        int8_gemm_module_list=None,
    )
    model.pipe = SimpleNamespace(components={}, to=lambda device: model.pipe)
    model._setup_hybrid_gemm_schedule = lambda input_args: calls.append(("schedule", input_args))

    fp8_backend = SimpleNamespace(
        converts_before_device_move=False,
        backend=SimpleNamespace(value="torchao"),
        storage_semantics="torchao_fp8",
        convert_module=lambda module, **kwargs: calls.append(("generic-fp8", kwargs)),
    )

    model.loader = SimpleNamespace(
        model=model,
        fill_eager_transformers=lambda: None,
        replicated_broadcast_load=lambda: False,
        backends=SimpleNamespace(fp8=fp8_backend),
        quantization_plan=runtime.plan_cls(model),
    )
    model.loader.materialize_pipeline = MethodType(runtime.loader_cls.materialize_pipeline, model.loader)

    monkeypatch.setattr(
        runtime.placement,
        "setup_mxfp4_gemms",
        lambda _model, local_rank: calls.append(("fp4", local_rank)),
    )

    for module in (runtime.base, runtime.placement):
        monkeypatch.setattr(module, "get_world_group", lambda: SimpleNamespace(local_rank=0))
        monkeypatch.setattr(module, "_is_cuda", lambda: False)
    model._post_load_and_state_initialization({"num_inference_steps": 4})

    assert calls == [
        ("fp4", 0),
        ("schedule", {"num_inference_steps": 4}),
    ]


@pytest.mark.parametrize(
    ("value", "expected_flags"),
    [
        ("fp8", (True, False, False, False, False)),
        ("fp6", (False, False, True, False, False)),
        ("a6w4", (False, False, False, True, False)),
        ("int8", (False, False, False, False, True)),
        ("low=fp4,high=fp8", (False, True, False, False, False)),
        ("low=fp4,high=fp6", (False, True, True, False, False)),
        ("low=fp4,high=a6w4", (False, True, False, True, False)),
    ],
)
def test_explicit_gemm_profiles_map_to_existing_flags(runtime, value, expected_flags):
    config = _args(runtime, gemm_quantization=value)

    assert str(config.gemm_quantization_spec) == value
    assert (
        config.use_fp8_gemms,
        config.use_fp4_gemms,
        config.use_fp6_gemms,
        config.use_a6w4_gemms,
        config.use_int8_gemms,
    ) == expected_flags


def test_explicit_profile_wins_over_deprecated_format_flag(runtime):
    with pytest.warns(FutureWarning, match="ignored"):
        config = _args(
            runtime,
            gemm_quantization="fp6",
            use_fp4_gemms=True,
        )

    assert config.gemm_quantization_spec == GemmQuantizationSpec("fp6")
    assert config.use_fp6_gemms is True
    assert config.use_fp4_gemms is False


def test_runner_parser_accepts_explicit_gemm_profile(runtime):
    from xfuser.config.args import FlexibleArgumentParser

    parser = runtime.args_cls.add_runner_args(FlexibleArgumentParser())
    assert "--use_fp6_gemms" not in parser._option_string_actions
    parsed = parser.parse_args(["--model", "test/model", "--gemm-quantization", "low=fp4,high=fp6"])
    config = runtime.args_cls.from_runner_args(vars(parsed))

    assert config.use_fp4_gemms is True
    assert config.use_fp6_gemms is True


@pytest.mark.parametrize(
    "profile",
    ["a6w4", "low=fp4,high=a6w4"],
)
def test_a6w4_profiles_reject_cpu_offload(runtime, profile):
    config = _args(runtime, gemm_quantization=profile, enable_model_cpu_offload=True)
    with pytest.raises(ValueError, match="CPU offload"):
        config._validate_gemm_quantization_flags()


def test_a6w4_schedule_requires_tiered_profile(runtime):
    pure = _args(
        runtime,
        gemm_quantization="a6w4",
        use_hybrid_gemm_schedule=True,
    )
    with pytest.raises(ValueError, match="requires a low/high"):
        pure._validate_gemm_quantization_flags()


def test_a6w4_yaml_schedule_is_accepted(runtime, tmp_path):
    path = tmp_path / "gemm.yaml"
    path.write_text("hybrid_gemm_schedule: [a6w4, fp4]\n")
    config = _args(
        runtime,
        gemm_quantization="low=fp4,high=a6w4",
        gemm_config=str(path),
    )

    config._validate_gemm_quantization_flags()
    assert config.hybrid_gemm_schedule == "a6w4,fp4"
    assert config.use_hybrid_gemm_schedule


def test_yaml_fp8_gemm_backend_keeps_torchao_for_pure_fp8(runtime, tmp_path):
    path = tmp_path / "gemm.yaml"
    path.write_text("fp8_gemm_backend: TorchAO\n")
    config = _args(runtime, gemm_quantization="fp8", gemm_config=str(path))

    config._validate_gemm_quantization_flags()
    assert config.fp8_gemm_backend == "torchao"


@pytest.mark.parametrize("profile", ["none", "fp4", "low=fp4,high=fp8", "int8"])
def test_fp8_gemm_backend_applies_only_to_pure_fp8(runtime, tmp_path, profile):
    path = tmp_path / "gemm.yaml"
    path.write_text("fp8_gemm_backend: torchao\n")
    config = _args(runtime, gemm_quantization=profile, gemm_config=str(path))

    with pytest.raises(ValueError, match="applies only to --gemm_quantization fp8"):
        config._validate_gemm_quantization_flags()


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("fp8_gemm_backend", "aiter", ValueError),
        ("fp8_gemm_backend", 1, TypeError),
        ("fp8_text_encoder_backend", "torchao", ValueError),
        ("fp8_text_encoder_backend", 1, TypeError),
    ],
)
def test_fp8_backend_keys_accept_only_their_choices(tmp_path, key, value, error):
    from xfuser.config.gemm import load_gemm_config

    path = tmp_path / "gemm.yaml"
    path.write_text(f"{key}: {value}\n")

    with pytest.raises(error, match=f"{key} must be"):
        load_gemm_config(str(path))


def test_yaml_fp8_text_encoder_backend_selects_per_token(runtime, tmp_path):
    path = tmp_path / "gemm.yaml"
    path.write_text("fp8_text_encoder_backend: Per_Token\n")
    config = _args(runtime, gemm_quantization="fp8", gemm_config=str(path), use_fp8_text_encoder=True)

    config._validate_gemm_quantization_flags()
    assert config.fp8_text_encoder_backend == "per_token"


def test_fp8_text_encoder_backend_applies_only_with_the_fp8_text_encoder(runtime, tmp_path):
    path = tmp_path / "gemm.yaml"
    path.write_text("fp8_text_encoder_backend: per_token\n")
    config = _args(runtime, gemm_quantization="fp8", gemm_config=str(path))

    with pytest.raises(ValueError, match="applies only with --use_fp8_text_encoder"):
        config._validate_gemm_quantization_flags()


def test_tiered_fp8_profile_supports_text_encoder_fp8(runtime):
    config = _args(
        runtime,
        gemm_quantization="low=fp4,high=fp8",
        use_fp8_text_encoder=True,
    )
    config._validate_gemm_quantization_flags()

    with pytest.raises(ValueError, match="profile containing FP8"):
        _args(
            runtime,
            gemm_quantization="low=fp4,high=fp6",
            use_fp8_text_encoder=True,
        )._validate_gemm_quantization_flags()


def test_advanced_yaml_maps_to_existing_wan_target_settings(runtime, tmp_path):
    from xfuser.model_executor.models.runner_models.loading.quantization_plan import (
        apply_fp8_override_cli_to_settings,
    )

    path = tmp_path / "gemm.yaml"
    path.write_text(
        "gemm_high_precision_targets: none\n"
        "gemm_high_precision_module_patterns: [transformer_2.blocks]\n"
        "gemm_high_precision_prefix_patterns: ['0.', '1.']\n"
    )
    config = _args(
        runtime,
        gemm_quantization="low=fp4,high=fp6",
        gemm_config=str(path),
    )
    settings = SimpleNamespace(
        fp4_gemm_module_list=["transformer.blocks"],
        fp8_gemm_module_list=["transformer.blocks", "transformer_2.blocks"],
        fp8_precision_overrides=("old.",),
        fp8_precision_override_suffixes=("old",),
    )

    apply_fp8_override_cli_to_settings(config, settings)

    assert settings.fp8_gemm_module_list == ["transformer_2.blocks"]
    assert settings.fp8_precision_overrides == ("0.", "1.")
    assert settings.fp8_precision_override_suffixes is None


def test_pure_fp4_uses_the_full_declared_transformer_union(runtime):
    from xfuser.model_executor.models.runner_models.loading.quantization_plan import (
        apply_fp8_override_cli_to_settings,
    )

    config = _args(runtime, gemm_quantization="fp4")
    settings = SimpleNamespace(
        fp4_gemm_module_list=["transformer.blocks"],
        fp8_gemm_module_list=["transformer.blocks", "transformer_2.blocks"],
        fp8_precision_overrides=("0.",),
        fp8_precision_override_suffixes=None,
    )

    apply_fp8_override_cli_to_settings(config, settings)

    assert settings.fp4_gemm_module_list == [
        "transformer.blocks",
        "transformer_2.blocks",
    ]
    assert settings.fp8_gemm_module_list == []
    assert settings.fp8_precision_overrides is None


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


@pytest.mark.parametrize(
    "pattern_flag",
    ["fp8_precision_override_prefix_patterns", "fp8_precision_override_suffix_patterns"],
)
@pytest.mark.parametrize("profile", [None, "none", "fp4", "fp8", "fp6", "a6w4", "int8"])
def test_fp8_override_patterns_require_a_tiered_profile(runtime, pattern_flag, profile):
    config = _args(runtime, gemm_quantization=profile, **{pattern_flag: "transformer.proj_out"})

    with pytest.raises(ValueError, match="Precision override patterns require a tiered GEMM quantization profile"):
        config._validate_gemm_quantization_flags()


# low=fp4,high=fp6 routes the override patterns to MXFP6, so the check must not require FP8.
@pytest.mark.parametrize("high_format", ["fp8", "fp6", "a6w4"])
@pytest.mark.parametrize(
    "pattern_flag",
    ["fp8_precision_override_prefix_patterns", "fp8_precision_override_suffix_patterns"],
)
def test_fp8_override_patterns_are_accepted_with_a_high_tier(runtime, high_format, pattern_flag):
    config = _args(
        runtime,
        gemm_quantization=f"low=fp4,high={high_format}",
        **{pattern_flag: "transformer.proj_out"},
    )

    config._validate_gemm_quantization_flags()


def test_legacy_fp4_profile_still_accepts_override_patterns(runtime):
    config = _args(
        runtime,
        use_fp4_gemms=True,
        fp8_precision_override_prefix_patterns="transformer.blocks",
        fp8_precision_override_suffix_patterns="proj_out",
    )

    config._validate_gemm_quantization_flags()


@pytest.mark.parametrize("offload", ["enable_sequential_cpu_offload", "enable_group_cpu_offload"])
def test_cuda_fp4_rejects_sequential_and_group_cpu_offload(runtime, monkeypatch, offload):
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_cuda", lambda: True)
    config = _args(runtime, gemm_quantization="fp4", **{offload: True})
    with pytest.raises(ValueError, match="enable_model_cpu_offload"):
        config._validate_gemm_quantization_flags()


@pytest.mark.parametrize(
    ("is_cuda", "offload"),
    [
        (True, "enable_model_cpu_offload"),
        (False, "enable_sequential_cpu_offload"),
        (False, "enable_group_cpu_offload"),
    ],
)
def test_fp4_keeps_the_cpu_offload_its_backend_supports(runtime, monkeypatch, is_cuda, offload):
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_cuda", lambda: is_cuda)
    config = _args(runtime, gemm_quantization="fp4", **{offload: True})

    config._validate_gemm_quantization_flags()
