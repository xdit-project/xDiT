"""The v2 deployment config: loading, overrides, and lowering to the runner flags."""

import argparse

import pytest
from pydantic import ValidationError

from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
from xfuser.config.v2.lowering import LOWERED_SECTIONS, runner_parser, to_argv, to_runner_args
from xfuser.config.v2.schema import DeploymentConfig, load_config, parse_override


def _flags(argv):
    parser = xFuserArgs.add_runner_args(FlexibleArgumentParser())
    return vars(parser.parse_args(argv))


def test_config_lowers_to_the_same_arguments_as_the_flags(tmp_path):
    path = tmp_path / "deploy.yaml"
    path.write_text(
        "version: 2\n"
        "model: test/model\n"
        "parallel: {ulysses_degree: 2, use_cfg_parallel: true}\n"
        "runtime: {attention_backend: sdpa, gemm_quantization: fp8, use_torch_compile: true, seed: 7}\n"
        "run: {num_iterations: 3, warmup_calls: 1, output_directory: out, profile: false}\n"
    )

    lowered = to_runner_args(load_config(path))

    expected = _flags(
        [
            "--model", "test/model",
            "--ulysses_degree", "2",
            "--use_cfg_parallel",
            "--attention_backend", "sdpa",
            "--gemm_quantization", "fp8",
            "--use_torch_compile",
            "--seed", "7",
            "--num_iterations", "3",
            "--warmup_calls", "1",
            "--output_directory", "out",
        ]
    )  # fmt: skip
    assert lowered == expected


def test_left_out_values_keep_the_flag_defaults():
    assert to_runner_args(DeploymentConfig(model="test/model")) == _flags(["--model", "test/model"])


@pytest.mark.parametrize(
    ("runtime", "flags", "values"),
    [
        ({}, [], (False, None)),
        ({"use_tiny_vae": False}, [], (False, None)),
        (
            {"use_tiny_vae": True, "tiny_vae_variant": "super"},
            ["--use_tiny_vae", "--tiny_vae_variant=super"],
            (True, "super"),
        ),
    ],
)
def test_tiny_vae_deployment_fields_match_the_runner_flags(runtime, flags, values):
    config = load_config({"model": "m", "runtime": runtime})
    expected = ["--model", "m", *flags]

    assert to_argv(config) == expected
    args = to_runner_args(config)
    assert args == _flags(expected)
    runner = xFuserArgs.from_runner_args(args)
    assert (runner.use_tiny_vae, runner.tiny_vae_variant) == values


def test_every_lowered_option_names_a_runner_flag():
    destinations = {action.dest for action in runner_parser()._actions if action.option_strings}
    for section in LOWERED_SECTIONS:
        section_type = type(getattr(DeploymentConfig(model="m"), section))
        missing = set(section_type.model_fields) - destinations
        assert not missing, f"{section}: {sorted(missing)}"


def test_unknown_keys_and_versions_are_refused():
    with pytest.raises(ValidationError, match="ulysess_degree"):
        load_config({"model": "m", "parallel": {"ulysess_degree": 2}})
    with pytest.raises(ValidationError, match="unknown_section"):
        load_config({"model": "m", "unknown_section": {}})
    with pytest.raises(ValidationError, match="version"):
        load_config({"version": 1, "model": "m"})


def test_overrides_reach_nested_keys_with_yaml_types():
    config = load_config(
        {"model": "m"},
        dict(
            parse_override(text)
            for text in ["run.num_iterations=4", "parallel.use_cfg_parallel=true", "serve.port=9000"]
        ),
    )
    assert config.run.num_iterations == 4
    assert config.parallel.use_cfg_parallel is True
    assert config.serve.port == 9000
    assert "--num_iterations=4" in to_argv(config)


def test_overrides_leave_the_source_dictionary_unchanged():
    source = {"model": "m", "run": {"num_iterations": 2}}

    config = load_config(source, {"run.num_iterations": 5})

    assert config.run.num_iterations == 5
    assert source == {"model": "m", "run": {"num_iterations": 2}}


@pytest.mark.parametrize("text", ["[]\n", "false\n", "0\n", "- model: m\n"])
def test_a_config_file_that_is_not_a_mapping_is_refused(tmp_path, text):
    path = tmp_path / "deploy.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="a config file holds a mapping"):
        load_config(path)


def test_a_value_that_starts_with_a_dash_keeps_its_text():
    config = load_config({"model": "m", "run": {"output_directory": "-out"}})
    assert to_runner_args(config)["output_directory"] == "-out"


def test_a_value_that_the_runner_parser_refuses_is_a_value_error():
    config = load_config({"model": "m", "runtime": {"gemm_quantization": "no-such-format"}})
    with pytest.raises(ValueError, match="invalid runner flag value"):
        to_runner_args(config)


def test_a_boolean_optional_flag_lowers_to_its_positive_or_negative_form():
    parser = FlexibleArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--use_torch_compile", action=argparse.BooleanOptionalAction, default=None)

    for value, flag in ((True, "--use_torch_compile"), (False, "--no-use_torch_compile")):
        config = DeploymentConfig(model="m", runtime={"use_torch_compile": value})
        argv = to_argv(config, parser)
        assert argv == ["--model", "m", flag]
        assert parser.parse_args(argv).use_torch_compile is value


def test_process_count_is_the_product_of_the_degrees():
    config = load_config({"model": "m", "parallel": {"ulysses_degree": 2, "ring_degree": 2, "use_cfg_parallel": True}})
    assert config.num_processes() == 8
