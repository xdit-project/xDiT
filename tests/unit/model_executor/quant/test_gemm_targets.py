"""The GEMM targets of a model and the plan that a run makes from them."""

import pytest

from xfuser.config.gemm import GemmQuantizationSpec
from xfuser.model_executor.quant.targets import (
    GemmTargets,
    Select,
    is_under,
    paths_overlap,
    relative_to,
    resolve,
)

BLOCKS = "transformer.blocks"
TEXT_ENCODER = "text_encoder.encoder.block"


def _plan(targets, profile, **options):
    return resolve(targets, GemmQuantizationSpec.parse(profile), **options)


def test_paths_match_on_complete_segments():
    assert is_under("transformer.blocks.3.attn", "transformer.blocks.3")
    assert not is_under("transformer.blocks.30", "transformer.blocks.3")
    assert not is_under("transformer.blocks_2", "transformer.blocks")
    assert is_under("transformer.blocks", "")
    assert paths_overlap("transformer.blocks", "transformer.blocks.0.attn")
    assert paths_overlap("transformer.blocks.0.attn", "transformer.blocks")
    assert not paths_overlap("transformer.blocks", "transformer_2.blocks")


def test_relative_to_strips_the_component_and_drops_other_components():
    paths = ["transformer.blocks", "transformer_2.blocks", "transformer"]

    assert relative_to("transformer", paths) == ("blocks", "")
    assert relative_to("transformer_2", paths) == ("blocks",)
    assert relative_to("text_encoder", paths) == ()


def test_select_matches_roots_suffixes_and_only():
    select = Select(roots=("a.blocks",), only=("to_q", "net.0.proj"))

    assert select.matches("a.blocks.0.attn.to_q")
    assert select.matches("a.blocks.0.ff.net.0.proj")
    assert not select.matches("a.blocks.0.attn.to_out.0")
    assert not select.matches("a.blocks.0.attn.xto_q")
    assert select.covers("a.blocks.0.attn.to_out.0")
    assert Select(suffixes=("net.2",)).matches("a.blocks.7.ff.net.2")
    assert not Select(suffixes=("net.2",)).matches("a.blocks.7.ff.net.20")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"transformer": Select(roots=(BLOCKS,), suffixes=("proj",))}, "must use roots, not suffixes"),
        (
            {"transformer": Select(roots=(BLOCKS,)), "keep_high": Select(roots=("vae.decoder",))},
            "not in the target set",
        ),
        ({"transformer": Select(roots=(BLOCKS,)), "keep_high": Select(roots=(BLOCKS,), only=("proj",))}, "not only"),
        (
            {"transformer": Select(roots=(BLOCKS,)), "short_sequence": Select(roots=(f"{BLOCKS}.0",))},
            "not declared targets",
        ),
        ({"transformer": Select(roots=(BLOCKS,)), "short_sequence": Select(suffixes=("proj",))}, "roots only"),
    ],
)
def test_targets_refuse_a_declaration_that_the_plan_cannot_apply(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GemmTargets(**kwargs)


def test_no_format_quantizes_nothing():
    plan = _plan(GemmTargets(transformer=Select(roots=(BLOCKS,))), "none")

    assert not plan.quantizes
    assert plan.format_for(f"{BLOCKS}.0.attn.to_q") is None
    assert plan.roots() == ()
    assert plan.formats == ()


@pytest.mark.parametrize("profile", ["fp8", "fp4", "fp6", "a6w4", "int8"])
def test_one_format_quantizes_each_target_and_ignores_keep_high(profile):
    targets = GemmTargets(
        transformer=Select(roots=(BLOCKS, "transformer_2.blocks")),
        keep_high=Select(roots=("transformer_2.blocks", f"{BLOCKS}.0"), suffixes=("net.2",)),
    )
    plan = _plan(targets, profile)

    for path in (f"{BLOCKS}.0.attn.to_q", f"{BLOCKS}.5.ff.net.2", "transformer_2.blocks.3.attn.to_q"):
        assert plan.format_for(path) == profile
    assert plan.format_for("transformer.proj_out") is None
    assert plan.formats == (profile,)


def test_two_formats_divide_the_targets_by_keep_high():
    targets = GemmTargets(
        transformer=Select(roots=(BLOCKS, "transformer_2.blocks")),
        keep_high=Select(roots=("transformer_2.blocks", f"{BLOCKS}.3"), suffixes=("net.2",)),
    )
    plan = _plan(targets, "low=fp4,high=fp6")

    assert plan.format_for(f"{BLOCKS}.5.attn.to_q") == "fp4"
    assert plan.format_for(f"{BLOCKS}.30.attn.to_q") == "fp4"
    assert plan.format_for(f"{BLOCKS}.3.attn.to_q") == "fp6"
    assert plan.format_for(f"{BLOCKS}.5.ff.net.2") == "fp6"
    assert plan.format_for("transformer_2.blocks.0.attn.to_q") == "fp6"
    assert plan.formats == ("fp4", "fp6")


def test_only_limits_a_run_with_one_format_and_not_a_run_with_two():
    targets = GemmTargets(
        transformer=Select(roots=(BLOCKS,), only=("attn.to_qkv",)),
        keep_high=Select(roots=(f"{BLOCKS}.0",), suffixes=("attn.to_out.0",)),
    )
    pure = _plan(targets, "fp8")
    tiered = _plan(targets, "low=fp4,high=fp8")

    assert pure.format_for(f"{BLOCKS}.4.attn.to_qkv") == "fp8"
    assert pure.format_for(f"{BLOCKS}.4.attn.to_out.0") is None
    assert pure.format_for(f"{BLOCKS}.0.ff.net.2") is None

    assert tiered.format_for(f"{BLOCKS}.4.attn.to_qkv") == "fp4"
    assert tiered.format_for(f"{BLOCKS}.4.attn.to_out.0") == "fp8"
    assert tiered.format_for(f"{BLOCKS}.4.ff.net.2") == "fp4"
    assert tiered.format_for(f"{BLOCKS}.0.ff.net.2") == "fp8"


def test_only_limits_a_pinned_component_in_a_run_with_two_formats():
    targets = GemmTargets(
        transformer=Select(roots=(BLOCKS,)),
        text_encoder=Select(roots=(TEXT_ENCODER,), only=("q",)),
    )
    plan = _plan(
        targets,
        "low=fp4,high=fp6",
        enable=("transformer", "text_encoder"),
        component_formats={"text_encoder": ("fp8",)},
    )

    assert plan.format_for(f"{TEXT_ENCODER}.0.q") == "fp8"
    assert plan.format_for(f"{TEXT_ENCODER}.0.v") is None
    assert plan.whole_format(TEXT_ENCODER) is None


def test_the_text_encoder_is_quantized_only_when_the_run_enables_it():
    targets = GemmTargets(transformer=Select(roots=(BLOCKS,)), text_encoder=Select(roots=(TEXT_ENCODER,)))

    assert _plan(targets, "fp8").format_for(f"{TEXT_ENCODER}.0.q") is None
    enabled = _plan(targets, "fp8", enable=("transformer", "text_encoder"))
    assert enabled.format_for(f"{TEXT_ENCODER}.0.q") == "fp8"
    assert enabled.roots("text_encoder") == (TEXT_ENCODER,)
    assert enabled.roots() == (BLOCKS, TEXT_ENCODER)


def test_an_unknown_component_is_refused():
    with pytest.raises(ValueError, match="unknown GEMM component"):
        _plan(GemmTargets(transformer=Select(roots=(BLOCKS,))), "fp8", enable=("vae",))


@pytest.mark.parametrize(
    ("profile", "held_high", "expected", "pinned"),
    [
        ("fp8", False, "fp8", False),
        ("low=fp4,high=fp8", True, "fp8", False),
        # The loader places neither format of the run, so the encoder takes the first format of the loader.
        ("fp4", False, "fp8", True),
        ("low=fp4,high=fp6", True, "fp8", True),
        # The loader places the high format, and the model does not hold the encoder high.
        ("low=fp4,high=fp8", False, "fp8", True),
    ],
)
def test_a_component_takes_a_format_that_its_loader_can_place(profile, held_high, expected, pinned):
    targets = GemmTargets(
        transformer=Select(roots=(BLOCKS,)),
        text_encoder=Select(roots=(TEXT_ENCODER,)),
        keep_high=Select(roots=(TEXT_ENCODER,) if held_high else ()),
    )
    plan = _plan(
        targets,
        profile,
        enable=("transformer", "text_encoder"),
        component_formats={"text_encoder": ("fp8",)},
    )

    assert plan.format_for(f"{TEXT_ENCODER}.0.q") == expected
    assert ("text_encoder" in plan.pinned) is pinned
    assert plan.format_for(f"{BLOCKS}.0.attn.to_q") == GemmQuantizationSpec.parse(profile).low
    assert expected in plan.formats


def test_a_short_sequence_target_is_left_by_a_format_that_needs_long_sequences():
    targets = GemmTargets(
        transformer=Select(roots=("transformer.layers", "transformer.context_refiner")),
        short_sequence=Select(roots=("transformer.context_refiner",)),
    )

    kept = _plan(targets, "int8")
    dropped = _plan(targets, "int8", short_sequence_formats=("int8",))
    other_format = _plan(targets, "fp8", short_sequence_formats=("int8",))

    assert kept.format_for("transformer.context_refiner.0.proj") == "int8"
    assert dropped.format_for("transformer.context_refiner.0.proj") is None
    assert dropped.format_for("transformer.layers.0.proj") == "int8"
    assert dropped.roots() == ("transformer.layers",)
    assert other_format.format_for("transformer.context_refiner.0.proj") == "fp8"


def test_a_tiered_run_needs_the_high_format_only_where_a_module_takes_it():
    plain = GemmTargets(transformer=Select(roots=(BLOCKS,)))
    carved = GemmTargets(transformer=Select(roots=(BLOCKS,)), keep_high=Select(roots=(f"{BLOCKS}.0",)))
    all_high = GemmTargets(transformer=Select(roots=(BLOCKS,)), keep_high=Select(roots=(BLOCKS,)))

    assert _plan(plain, "low=fp4,high=fp8").formats == ("fp4",)
    assert _plan(carved, "low=fp4,high=fp8").formats == ("fp4", "fp8")
    assert _plan(all_high, "low=fp4,high=fp8").formats == ("fp8",)
    # The per-step schedule builds the high format beside each low-format module.
    hybrid = _plan(plain, "low=fp4,high=fp8", hybrid=True)
    assert hybrid.formats == ("fp4", "fp8")
    assert hybrid.hybrid_high == "fp8"
    assert _plan(plain, "low=fp4,high=fp8").hybrid_high is None


def test_formats_under_a_path_count_only_the_modules_of_that_path():
    targets = GemmTargets(
        transformer=Select(roots=("transformer",)),
        text_encoder=Select(roots=(TEXT_ENCODER,)),
        keep_high=Select(roots=("transformer.single_blocks", TEXT_ENCODER)),
    )
    plan = _plan(targets, "low=fp4,high=fp8", enable=("transformer", "text_encoder"))

    assert plan.formats_under("transformer.blocks") == ("fp4",)
    assert plan.formats_under("transformer.single_blocks") == ("fp8",)
    assert plan.formats_under("transformer.single_blocks.3.attn") == ("fp8",)
    assert plan.formats_under("transformer") == ("fp4", "fp8")
    assert plan.formats_under("text_encoder") == ("fp8",)
    assert plan.formats_under("vae") == ()


def test_a_suffix_can_put_the_high_format_in_each_target():
    targets = GemmTargets(transformer=Select(roots=(BLOCKS,)), keep_high=Select(suffixes=("net.2",)))
    plan = _plan(targets, "low=fp4,high=fp8")

    assert plan.formats_under(f"{BLOCKS}.7") == ("fp4", "fp8")
    assert plan.whole_format(BLOCKS) is None


def test_whole_format_names_a_root_whose_layers_all_take_one_format():
    targets = GemmTargets(
        transformer=Select(roots=(BLOCKS, "transformer_2.blocks")),
        keep_high=Select(roots=("transformer_2.blocks",)),
    )
    plan = _plan(targets, "low=fp4,high=fp8")

    assert plan.whole_format(BLOCKS) == "fp4"
    assert plan.whole_format("transformer_2.blocks") == "fp8"
    assert plan.whole_format("transformer.other") is None
    assert _plan(GemmTargets(transformer=Select(roots=(BLOCKS,))), "none").whole_format(BLOCKS) is None
    narrowed = GemmTargets(transformer=Select(roots=(BLOCKS,), only=("to_q",)))
    assert _plan(narrowed, "fp8").whole_format(BLOCKS) is None
    assert _plan(narrowed, "low=fp4,high=fp8").whole_format(BLOCKS) == "fp4"
    hybrid = _plan(GemmTargets(transformer=Select(roots=(BLOCKS,))), "low=fp4,high=fp8", hybrid=True)
    assert hybrid.whole_format(BLOCKS) is None
