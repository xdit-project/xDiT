"""Tests of the torchrun command and of the grace period (processes_new.md: 1, 3)."""

import sys

import pytest
from torch.distributed.elastic.utils.api import macros

from harness.rank_input import RankInput
from harness.testing.import_probe import probe_imports
from harness.torchrun_command import torchrun_command, torchrun_grace_period


# Not in the order of the command, which must not depend on the order of the mapping.
OPTIONS = {
    "--nnodes": "1",
    "--node_rank": "0",
    "--master_addr": "localhost",
    "--master_port": "29511",
    "--nproc_per_node": "4",
}
PET = "PET_SHUTDOWN_TIMEOUT"
ELASTIC = "TORCH_ELASTIC_SHUTDOWN_TIMEOUT"


def make_rank_input(**changes):
    fields = {
        "instance": "A",
        "config_dir": "/data/config",
        "flags": ["--model", "m"],
        "expected_flags": ["--model", "m"],
        "expected_fields": [],
        "cases": ["pipe"],
    }
    return RankInput(**{**fields, **changes})


def test_command_has_the_options_and_the_rank_input():
    rank_input = make_rank_input()

    assert torchrun_command(OPTIONS, rank_input) == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=4",
        "--nnodes=1",
        "--node_rank=0",
        "--master_addr=localhost",
        "--master_port=29511",
        "-m",
        "harness.instance_rank",
        rank_input.to_json(),
    ]


def test_rank_input_with_dollar_signs_survives_the_macros_of_torchrun():
    rank_input = make_rank_input(
        config_dir="/data/$local_rank", flags=["--model", "m", "--prompt", "$ $$ ${local_rank}"], cases=["$$local_rank"]
    )
    text = rank_input.to_json()

    argument = torchrun_command(OPTIONS, rank_input)[-1]

    assert argument == text.replace("$", "$$")
    # The rank input itself stays unescaped.
    assert rank_input.to_json() == text and RankInput.from_json(text) == rank_input
    [substituted] = macros.substitute([argument], "3")
    assert RankInput.from_json(substituted) == rank_input


def test_import_loads_no_torch_or_xfuser():
    assert probe_imports("harness.torchrun_command").loaded("torch", "xfuser") == []


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        pytest.param({}, 40, id="default"),
        pytest.param({PET: "100"}, 130, id="pet"),
        pytest.param({ELASTIC: "50"}, 65, id="elastic"),
        pytest.param({PET: "100", ELASTIC: "50"}, 130, id="pet-comes-first"),
        pytest.param({PET: "100", ELASTIC: "abc"}, 130, id="unused-value-is-not-read"),
    ],
)
def test_grace_period(environ, expected):
    assert torchrun_grace_period(environ) == pytest.approx(expected)


@pytest.mark.parametrize("name", [PET, ELASTIC])
@pytest.mark.parametrize("value", ["abc", "1.5", ""])
def test_grace_period_of_a_value_that_is_not_an_integer_is_value_error(name, value):
    with pytest.raises(ValueError) as caught:
        torchrun_grace_period({name: value})

    assert name in str(caught.value) and repr(value) in str(caught.value)


def test_grace_period_reads_only_its_argument(monkeypatch):
    monkeypatch.setenv(PET, "100")

    assert torchrun_grace_period({}) == 40
