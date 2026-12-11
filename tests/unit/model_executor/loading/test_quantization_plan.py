"""The quantization plan of a run: the targets of the model bound to the options of the run."""

from types import SimpleNamespace

import pytest

from xfuser.config.gemm import GemmQuantizationSpec
from xfuser.model_executor.models.runner_models.loading import quantization_plan
from xfuser.model_executor.models.runner_models.loading.quantization_plan import QuantizationPlan
from xfuser.model_executor.quant.targets import GemmTargets, Select

BLOCKS = "transformer.blocks"
TEXT_ENCODER = "text_encoder.encoder.block"


def make_plan(targets=None, profile="fp8", loader=None, **config):
    """A QuantizationPlan over a stand-in runner."""
    if targets is None:
        targets = GemmTargets(transformer=Select(roots=(BLOCKS,)), text_encoder=Select(roots=(TEXT_ENCODER,)))
    model = SimpleNamespace(
        settings=SimpleNamespace(gemm_targets=targets),
        config=SimpleNamespace(gemm_quantization_spec=GemmQuantizationSpec.parse(profile), **config),
    )
    return QuantizationPlan(model, loader)


def test_a_model_without_targets_has_no_plan():
    plan = QuantizationPlan(SimpleNamespace(settings=SimpleNamespace(), config=SimpleNamespace()))

    assert plan.gemm_plan is None
    assert plan.component_format("transformer") is None
    plan.log_gemm_plan()


def test_the_text_encoder_is_planned_only_with_its_option():
    assert make_plan().gemm_plan.roots() == (BLOCKS,)
    assert make_plan(quantize_text_encoder=True).gemm_plan.roots() == (BLOCKS, TEXT_ENCODER)


@pytest.mark.parametrize("profile", ["fp4", "fp6", "int8", "low=fp4,high=fp6"])
def test_the_text_encoder_takes_fp8_when_its_loader_cannot_place_the_format_of_the_run(profile):
    plan = make_plan(profile=profile, quantize_text_encoder=True)

    assert plan.component_format("text_encoder") == "fp8"
    assert plan.component_format("transformer") == GemmQuantizationSpec.parse(profile).low
    assert plan.component_format("vae") is None


def test_the_plan_is_made_one_time():
    plan = make_plan()
    first = plan.gemm_plan

    plan.model.settings.gemm_targets = GemmTargets(transformer=Select(roots=("transformer.other",)))

    assert plan.gemm_plan is first
    assert first.roots() == (BLOCKS,)


# ---------------------------------------------------------------------------
# The high-precision settings of the run
# ---------------------------------------------------------------------------

WAN22 = GemmTargets(
    transformer=Select(roots=(BLOCKS, "transformer_2.blocks")),
    keep_high=Select(roots=("transformer_2.blocks", f"{BLOCKS}.0"), suffixes=("net.2",)),
)


def _tiered(**settings):
    return make_plan(WAN22, "low=fp4,high=fp8", **settings).gemm_plan


def test_prefix_patterns_are_relative_to_each_target_that_takes_the_low_format():
    plan = _tiered(gemm_high_precision_prefix_patterns="3.,7.attn")

    assert plan.format_for(f"{BLOCKS}.3.ffn.proj") == "fp8"
    assert plan.format_for(f"{BLOCKS}.7.attn.to_q") == "fp8"
    assert plan.format_for(f"{BLOCKS}.7.ffn.proj") == "fp4"
    assert plan.format_for(f"{BLOCKS}.30.attn.to_q") == "fp4"
    # The entries of the model stay.
    assert plan.format_for(f"{BLOCKS}.0.attn.to_q") == "fp8"


def test_a_prefix_pattern_can_be_a_pipeline_path():
    plan = _tiered(gemm_high_precision_prefix_patterns=f"{BLOCKS}.5")

    assert plan.format_for(f"{BLOCKS}.5.attn.to_q") == "fp8"
    assert plan.format_for(f"{BLOCKS}.6.attn.to_q") == "fp4"


def test_suffix_patterns_add_layer_endings():
    plan = _tiered(gemm_high_precision_suffix_patterns=".attn.to_out.0")

    assert plan.format_for(f"{BLOCKS}.9.attn.to_out.0") == "fp8"
    assert plan.format_for(f"{BLOCKS}.9.ffn.net.2") == "fp8"
    assert plan.format_for(f"{BLOCKS}.9.attn.to_q") == "fp4"


def test_module_patterns_move_a_declared_target_to_the_high_format():
    plan = _tiered(gemm_high_precision_targets="none", gemm_high_precision_module_patterns=BLOCKS)

    assert plan.format_for(f"{BLOCKS}.9.attn.to_q") == "fp8"
    assert plan.format_for("transformer_2.blocks.9.attn.to_q") == "fp4"

    with pytest.raises(
        ValueError, match=r"must exactly match declared model targets; unknown: \['transformer.blocks.0'\]"
    ):
        _tiered(gemm_high_precision_module_patterns=f"{BLOCKS}.0")


def test_the_baseline_none_removes_the_entries_of_the_model():
    plan = _tiered(gemm_high_precision_targets="none")

    assert plan.format_for("transformer_2.blocks.0.attn.to_q") == "fp4"
    assert plan.format_for(f"{BLOCKS}.0.ffn.net.2") == "fp4"
    assert plan.formats == ("fp4",)


def test_an_empty_prefix_pattern_selects_nothing():
    plan = _tiered(gemm_high_precision_prefix_patterns=".,3.")

    assert plan.keep_high.roots == ("transformer_2.blocks", f"{BLOCKS}.0", f"{BLOCKS}.3")
    assert plan.format_for(f"{BLOCKS}.3.attn.to_q") == "fp8"
    assert plan.format_for(f"{BLOCKS}.4.attn.to_q") == "fp4"


def test_prefix_patterns_reach_each_target_after_the_baseline_none():
    plan = _tiered(gemm_high_precision_targets="none", gemm_high_precision_prefix_patterns="0.")

    assert plan.format_for(f"{BLOCKS}.0.attn.to_q") == "fp8"
    assert plan.format_for("transformer_2.blocks.0.attn.to_q") == "fp8"
    assert plan.format_for("transformer_2.blocks.1.attn.to_q") == "fp4"


def test_prefix_patterns_skip_a_target_that_a_module_pattern_holds_high():
    plan = _tiered(
        gemm_high_precision_targets="none",
        gemm_high_precision_module_patterns=BLOCKS,
        gemm_high_precision_prefix_patterns="0.",
    )

    assert plan.keep_high.roots == (BLOCKS, "transformer_2.blocks.0")
    assert plan.format_for("transformer_2.blocks.1.attn.to_q") == "fp4"


def test_an_empty_deprecated_pattern_option_removes_the_entries_of_the_model():
    prefixes = _tiered(gemm_high_precision_prefix_patterns="", _gemm_prefix_patterns_replace=True)
    suffixes = _tiered(gemm_high_precision_suffix_patterns=",", _gemm_suffix_patterns_replace=True)

    assert prefixes.format_for(f"{BLOCKS}.0.attn.to_q") == "fp4"
    assert prefixes.format_for("transformer_2.blocks.0.attn.to_q") == "fp8"
    assert suffixes.format_for(f"{BLOCKS}.9.ffn.net.2") == "fp4"
    assert suffixes.format_for(f"{BLOCKS}.0.attn.to_q") == "fp8"


def test_a_deprecated_pattern_option_replaces_the_entries_of_the_model():
    prefixes = _tiered(gemm_high_precision_prefix_patterns="5.", _gemm_prefix_patterns_replace=True)
    suffixes = _tiered(gemm_high_precision_suffix_patterns=".proj", _gemm_suffix_patterns_replace=True)

    assert prefixes.format_for(f"{BLOCKS}.5.attn.to_q") == "fp8"
    assert prefixes.format_for(f"{BLOCKS}.0.attn.to_q") == "fp4"
    # A whole target that the model holds high is not a block entry.
    assert prefixes.format_for("transformer_2.blocks.0.attn.to_q") == "fp8"
    assert prefixes.format_for(f"{BLOCKS}.9.ffn.net.2") == "fp8"

    assert suffixes.format_for(f"{BLOCKS}.9.ffn.proj") == "fp8"
    assert suffixes.format_for(f"{BLOCKS}.9.ffn.net.2") == "fp4"
    assert suffixes.format_for(f"{BLOCKS}.0.attn.to_q") == "fp8"


def test_the_hybrid_option_pairs_the_two_formats():
    assert _tiered(use_hybrid_gemm_schedule=True).hybrid_high == "fp8"
    assert _tiered().hybrid_high is None


# ---------------------------------------------------------------------------
# Short sequences
# ---------------------------------------------------------------------------

Z_IMAGE = GemmTargets(
    transformer=Select(roots=("transformer.layers", "transformer.context_refiner")),
    short_sequence=Select(roots=("transformer.context_refiner",)),
)


def _backends(needs_long_sequences):
    selected = SimpleNamespace(needs_long_sequences=needs_long_sequences)
    return SimpleNamespace(backends=SimpleNamespace(adapter_class_for=lambda format_name: selected))


@pytest.mark.parametrize(
    ("degrees", "needs_long_sequences", "dropped"),
    [
        ({"ulysses_degree": 2}, True, True),
        ({"ring_degree": 2}, True, True),
        ({"ulysses_degree": 2}, False, False),
        ({"ulysses_degree": 1, "ring_degree": 1}, True, False),
    ],
)
def test_a_short_sequence_target_follows_the_selected_implementation(degrees, needs_long_sequences, dropped):
    plan = make_plan(Z_IMAGE, "int8", _backends(needs_long_sequences), **degrees).gemm_plan

    assert (plan.format_for("transformer.context_refiner.0.proj") is None) is dropped
    assert plan.format_for("transformer.layers.0.proj") == "int8"


def test_without_a_selection_a_format_is_unsafe_if_one_implementation_is(monkeypatch):
    unsafe = SimpleNamespace(needs_long_sequences=True)
    safe = SimpleNamespace(needs_long_sequences=False)
    monkeypatch.setattr(quantization_plan, "implementations", lambda name: ("first", "second"))
    monkeypatch.setattr(quantization_plan, "adapter_class", lambda name, impl: unsafe if impl == "second" else safe)

    plan = make_plan(Z_IMAGE, "int8", ulysses_degree=2).gemm_plan

    assert plan.format_for("transformer.context_refiner.0.proj") is None


# ---------------------------------------------------------------------------
# The plan in the log
# ---------------------------------------------------------------------------


def _logged(monkeypatch, plan):
    messages = []
    monkeypatch.setattr(quantization_plan, "log", messages.append)
    plan.log_gemm_plan()
    return messages


def test_the_log_names_the_format_of_each_target(monkeypatch):
    assert _logged(monkeypatch, make_plan(WAN22, "fp6")) == [
        "GEMM quantization: transformer.blocks -> FP6",
        "GEMM quantization: transformer_2.blocks -> FP6",
    ]
    assert _logged(monkeypatch, make_plan(WAN22, "none")) == []


def test_the_log_of_a_tiered_run_names_the_high_precision_tier(monkeypatch):
    messages = _logged(monkeypatch, make_plan(WAN22, "low=fp4,high=fp6"))

    assert messages == [
        "GEMM high-precision tier: format=fp6, "
        "modules=('transformer_2.blocks', 'transformer.blocks.0'), suffixes=('net.2',)",
        "GEMM quantization: transformer.blocks -> FP4; selected high-tier layers -> FP6",
        "GEMM quantization: transformer_2.blocks -> FP6",
    ]


def test_the_log_leaves_out_the_high_precision_entries_of_a_component_that_the_run_does_not_quantize(monkeypatch):
    targets = GemmTargets(
        transformer=Select(roots=(BLOCKS,)),
        text_encoder=Select(roots=(TEXT_ENCODER,)),
        keep_high=Select(roots=(TEXT_ENCODER,)),
    )

    assert _logged(monkeypatch, make_plan(targets, "low=fp4,high=fp8")) == [
        "GEMM quantization: transformer.blocks -> FP4",
    ]
    assert _logged(monkeypatch, make_plan(targets, "low=fp4,high=fp8", quantize_text_encoder=True)) == [
        "GEMM high-precision tier: format=fp8, modules=('text_encoder.encoder.block',), suffixes=()",
        "GEMM quantization: transformer.blocks -> FP4",
        "GEMM quantization: text_encoder.encoder.block -> FP8",
    ]


def test_the_log_of_a_per_step_schedule_names_both_formats(monkeypatch):
    plain = GemmTargets(transformer=Select(roots=(BLOCKS,)))

    messages = _logged(monkeypatch, make_plan(plain, "low=fp4,high=fp8", use_hybrid_gemm_schedule=True))

    assert messages[-1] == "GEMM quantization: transformer.blocks -> FP8 endpoints / FP4 middle"


def test_the_log_of_a_per_step_schedule_names_the_layers_that_stay_high(monkeypatch):
    whole = GemmTargets(
        transformer=Select(roots=(BLOCKS, "transformer_2.blocks")),
        keep_high=Select(roots=("transformer_2.blocks",)),
    )

    assert _logged(monkeypatch, make_plan(whole, "low=fp4,high=fp8", use_hybrid_gemm_schedule=True))[1:] == [
        "GEMM quantization: transformer.blocks -> FP8 endpoints / FP4 middle",
        "GEMM quantization: transformer_2.blocks -> FP8",
    ]
    inside = _logged(monkeypatch, make_plan(WAN22, "low=fp4,high=fp8", use_hybrid_gemm_schedule=True))
    assert inside[1] == (
        "GEMM quantization: transformer.blocks -> FP8 endpoints / FP4 middle; selected high-tier layers -> FP8"
    )


def test_the_log_says_when_the_text_encoder_takes_another_format(monkeypatch):
    messages = _logged(monkeypatch, make_plan(profile="fp4", quantize_text_encoder=True))

    assert messages == [
        "GEMM quantization: transformer.blocks -> FP4",
        "GEMM quantization: text_encoder.encoder.block -> FP8 "
        "(the text_encoder loader cannot place the format that the run gives it)",
    ]


# ---------------------------------------------------------------------------
# The declarations of the registered runners
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def resolved_targets():
    """The targets of each registered model name, after the settings hook of its runner.

    Several runners set their targets in ``_customize_settings``, so the class settings alone do
    not show what a run quantizes.
    """
    import copy

    from xfuser.config.args import xFuserArgs
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    resolved = []
    with pytest.MonkeyPatch.context() as patches:
        patches.setenv("RANK", "0")
        patches.setenv("WORLD_SIZE", "1")
        for alias, cls in sorted(MODEL_REGISTRY.items()):
            runner = object.__new__(cls)
            runner.settings = copy.deepcopy(cls.settings)
            runner.default_input_values = copy.deepcopy(getattr(cls, "default_input_values", None))
            runner._customize_settings(xFuserArgs(model=alias))
            resolved.append((alias, cls, runner.settings.gemm_targets))
    return resolved


def test_registered_runner_text_encoder_capability_matches_declared_targets(resolved_targets):
    mismatches = {}
    for alias, cls, targets in resolved_targets:
        roots = list(targets.text_encoder.roots) if targets is not None else []
        if cls.capabilities.quantize_text_encoder != bool(roots):
            mismatches[alias] = {"capability": cls.capabilities.quantize_text_encoder, "targets": roots}

    assert not mismatches


def test_no_runner_declares_a_text_encoder_as_a_transformer_target(resolved_targets):
    """A text encoder among the transformer targets is quantized without --quantize_text_encoder."""
    leaks = {}
    for alias, _, targets in resolved_targets:
        if targets is None:
            continue
        stray = [entry for entry in targets.transformer.roots if "text_encoder" in entry.partition(".")[0]]
        if stray:
            leaks[alias] = stray

    assert not leaks


def test_a_runner_declares_formats_only_with_targets_and_knows_each_format(resolved_targets):
    from xfuser.config.gemm import GEMM_FORMATS
    from xfuser.model_executor.models.runner_models.loading.quant_adapter import implementations

    problems = {}
    for alias, cls, targets in resolved_targets:
        capabilities = cls.capabilities
        unknown = set(capabilities.gemm_formats) - set(GEMM_FORMATS)
        limits = {
            name: impls
            for name, impls in capabilities.gemm_implementations.items()
            if name not in capabilities.gemm_formats or not set(impls) <= set(implementations(name))
        }
        without_targets = bool(capabilities.gemm_formats) and targets is None
        if unknown or limits or without_targets:
            problems[alias] = (unknown, limits, without_targets)

    assert not problems


def test_model_loader_materialization_uses_current_shard_degree(monkeypatch):
    from xfuser.model_executor.models.runner_models.loading import placement, shard
    from xfuser.model_executor.models.runner_models.loading.meta_load import ModelLoader

    calls = []
    model = SimpleNamespace(config=SimpleNamespace(fully_shard_degree=2))
    loader = SimpleNamespace(
        model=model,
        quantization_plan=SimpleNamespace(log_gemm_plan=lambda: None),
    )
    monkeypatch.setattr(shard, "shard_pipeline_components", lambda value: calls.append(("shard", value)))
    monkeypatch.setattr(
        placement,
        "place_pipeline_components",
        lambda value: calls.append(("place", value)),
    )

    ModelLoader.materialize_pipeline(loader)
    model.config.fully_shard_degree = 1
    ModelLoader.materialize_pipeline(loader)

    assert calls == [("shard", loader), ("place", loader)]
