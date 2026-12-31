"""Tests of the rank program with one rank and the fake runner (instance_a_2_6.md: 2.6, instance_a_2_7.md: 2.7).

Each test starts the rank directly, because torchrun hides the exit code of a rank (_facts/torchrun-rank-exit-code.md).
"""

import json
import os
import subprocess
import sys

import pytest

from harness.rank_input import RankInput
from harness.testing.import_probe import probe_imports
from harness.testing.rendezvous import single_rank_env


FACTORY_VARIABLE = "XDITTEST_RUNNER_FACTORY"
FAKE_RUNNER = "harness.testing.fake_runner:FakeRunner"
RANK_LOG = "A_rank_0.jsonl"
CASES = ["pipe", "pipe.transformer.blocks[1]", "pipe.vae.decode"]


def make_rank_input(config_dir, flags=("--model", "some/model")):
    return RankInput(
        instance="A",
        config_dir=str(config_dir),
        flags=list(flags),
        expected_flags=["--model", "some/model"],
        expected_fields=[],
        cases=CASES,
    ).to_json()


@pytest.fixture(scope="module")
def start_rank(tmp_path_factory):
    """A function that runs one rank with `arguments` to its end. `changes` replaces variables; `None` removes one."""

    def start(*arguments, changes={}):
        env = {**os.environ, **single_rank_env(), FACTORY_VARIABLE: FAKE_RUNNER, **changes}
        return subprocess.run(
            [sys.executable, "-m", "harness.instance_rank", *arguments],
            # An empty directory, so that only PYTHONPATH can give the rank the package.
            cwd=tmp_path_factory.mktemp("cwd"),
            env={name: value for name, value in env.items() if value is not None},
            capture_output=True,
            text=True,
            timeout=120,
        )

    return start


def read_records(config_dir, name=RANK_LOG):
    """Return the records of the rank log without their time fields."""
    records = [json.loads(line) for line in (config_dir / name).read_text(encoding="utf-8").splitlines()]
    for record in records:
        del record["since_start"]
        record.pop("timestamp", None)
    return records


def assert_rejected_before_the_rank_log(completed, config_dir, *texts):
    assert completed.returncode == 1
    for text in texts:
        assert text in completed.stderr
    # An intended end with a reason, not a crash.
    assert "Traceback" not in completed.stderr
    assert list(config_dir.iterdir()) == []


# ---------------------------------------------------------------------------------------------------------------
# Import


def test_import_loads_no_torch_or_xfuser_and_does_not_run_the_rank():
    # If the import ran the rank, the rank would end the interpreter with exit code 1, and the probe would raise.
    probe = probe_imports("harness.instance_rank")

    assert probe.loaded("torch", "xfuser") == []


# ---------------------------------------------------------------------------------------------------------------
# Errors before the rank log exists


@pytest.mark.parametrize("count", [0, 2])
def test_wrong_number_of_arguments_is_rejected(start_rank, tmp_path, count):
    completed = start_rank(*[make_rank_input(tmp_path)] * count)

    assert_rejected_before_the_rank_log(completed, tmp_path, "argument", f"got {count}")


def test_invalid_rank_input_is_rejected_with_the_message_of_its_check(start_rank, tmp_path):
    data = json.loads(make_rank_input(tmp_path))
    data["cases"] = []
    text = json.dumps(data)
    with pytest.raises(ValueError) as caught:
        RankInput.from_json(text)

    assert_rejected_before_the_rank_log(start_rank(text), tmp_path, str(caught.value))


@pytest.mark.parametrize("name", ["LOCAL_RANK", "LOCAL_WORLD_SIZE"])
@pytest.mark.parametrize("value", [None, "", "01", "+1", "1.0", "-1", "1\n", "1\u0661"])
def test_absent_or_not_canonical_variable_is_rejected(start_rank, tmp_path, name, value):
    completed = start_rank(make_rank_input(tmp_path), changes={name: value})

    assert_rejected_before_the_rank_log(
        completed, tmp_path, name, "not set" if value is None else repr(value), "must match"
    )


@pytest.mark.parametrize(
    ("changes", "texts"),
    [
        ({"LOCAL_WORLD_SIZE": "0"}, ["LOCAL_WORLD_SIZE", "'0'"]),
        ({"LOCAL_RANK": "2", "LOCAL_WORLD_SIZE": "2"}, ["LOCAL_RANK", "LOCAL_WORLD_SIZE", "2 and 2"]),
    ],
    ids=["world size 0", "rank equal to the world size"],
)
def test_variable_out_of_range_is_rejected(start_rank, tmp_path, changes, texts):
    completed = start_rank(make_rank_input(tmp_path), changes=changes)

    assert_rejected_before_the_rank_log(completed, tmp_path, *texts)


def test_existing_rank_log_is_rejected_and_unchanged(start_rank, tmp_path):
    (tmp_path / RANK_LOG).write_bytes(b"of another writer")

    completed = start_rank(make_rank_input(tmp_path))

    assert completed.returncode == 1
    assert "Traceback" not in completed.stderr
    for text in (str(tmp_path), "rank 0", "instance A", "File exists"):
        assert text in completed.stderr
    assert (tmp_path / RANK_LOG).read_bytes() == b"of another writer"


def test_path_that_open_rejects_with_value_error_is_reported(start_rank, tmp_path):
    completed = start_rank(make_rank_input(f"{tmp_path}/a\0b"))

    assert_rejected_before_the_rank_log(completed, tmp_path, "rank 0", "instance A", "null byte")


# ---------------------------------------------------------------------------------------------------------------
# The best case


@pytest.fixture(scope="module")
def best_case(start_rank, tmp_path_factory):
    """The ended process and the records of one rank without an error."""
    config_dir = tmp_path_factory.mktemp("config")
    completed = start_rank(make_rank_input(config_dir))
    assert completed.returncode == 0, completed.stderr
    return completed, read_records(config_dir)


@pytest.mark.gloo
def test_best_case_has_the_records_of_the_rank_in_order(best_case):
    _, records = best_case

    assert records[:4] == [
        {"started": True, "world_size": 1},
        {"runner_factory": FAKE_RUNNER},
        {"phase": "initialization"},
        {"flags": ["--model", "some/model"]},
    ]
    assert [record["phase"] for record in records if "phase" in record] == [
        "initialization",
        "loading",
        "run",
        "after_run",
        "replay",
        "cleanup",
    ]
    assert records[-2:] == [{"phase": "cleanup"}, {"finished": True}]
    assert not any("exception" in record for record in records)


@pytest.mark.gloo
def test_best_case_captures_and_replays_the_calls_of_each_case(best_case):
    _, records = best_case

    dumped, passed = (
        [(record["case"], record["call"]) for record in records if record.get("status") == status]
        for status in ("DUMPED", "FIDELITY_PASSED")
    )
    assert {case_id for case_id, _ in passed} == set(CASES)
    assert sorted(passed) == sorted(dumped)


@pytest.mark.gloo
def test_rank_0_warns_about_the_runner_factory(best_case):
    completed, _ = best_case

    warnings = [line for line in completed.stderr.splitlines() if FACTORY_VARIABLE in line]
    assert len(warnings) == 1
    assert FAKE_RUNNER in warnings[0]
    assert "overrides the default runner factory" in warnings[0]


def test_other_rank_uses_its_own_numbers_and_does_not_warn(start_rank, tmp_path):
    # --help ends the rank before it needs the other rank.
    completed = start_rank(make_rank_input(tmp_path, ["--help"]), changes={"LOCAL_RANK": "1", "LOCAL_WORLD_SIZE": "2"})

    assert [path.name for path in tmp_path.iterdir()] == ["A_rank_1.jsonl"]
    assert read_records(tmp_path, "A_rank_1.jsonl")[:2] == [
        {"started": True, "world_size": 2},
        {"runner_factory": FAKE_RUNNER},
    ]
    assert FACTORY_VARIABLE not in completed.stderr


@pytest.mark.gloo
def test_logging_of_the_runner_reaches_stderr(best_case):
    completed, _ = best_case

    assert "Fake runner arguments" in completed.stderr


def make_mode_printing_runner(args):
    """A runner factory for a rank. The runner prints whether inference mode is on in each step of its life.

    An exit handler also prints a line, so that a test can see a shutdown of the interpreter.
    """
    import atexit

    # Imported here, because the pytest process imports this module too and needs no torch.
    import torch

    from harness.testing.fake_runner import FakeRunner

    def print_mode(step):
        print(f"{step}: inference mode {torch.is_inference_mode_enabled()}")

    class ModePrintingRunner(FakeRunner):
        def initialize(self, input_args):
            print_mode("initialize")
            super().initialize(input_args)

        def run(self, input_args):
            print_mode("run")
            return super().run(input_args)

        def cleanup(self):
            print_mode("cleanup")
            super().cleanup()

    atexit.register(print, "exit handler")
    print_mode("build")
    return ModePrintingRunner(args)


@pytest.fixture(scope="module")
def mode_printing_rank(start_rank, tmp_path_factory):
    """The ended process of one rank with `make_mode_printing_runner()`."""
    factory = "harness.harness_tests.cpu.test_instance_rank:make_mode_printing_runner"
    completed = start_rank(make_rank_input(tmp_path_factory.mktemp("config")), changes={FACTORY_VARIABLE: factory})
    assert completed.returncode == 0, completed.stderr
    return completed


@pytest.mark.gloo
def test_rank_runs_in_inference_mode_from_the_build_to_the_cleanup(mode_printing_rank):
    assert [line for line in mode_printing_rank.stdout.splitlines() if "inference mode" in line] == [
        f"{step}: inference mode True" for step in ("build", "initialize", "run", "cleanup")
    ]


@pytest.mark.gloo
def test_normal_end_skips_the_shutdown_of_the_interpreter(mode_printing_rank):
    # The shutdown may block while other ranks wait in a collective (instance_a_2_7.md: 2.7.1.1).
    assert "exit handler" not in mode_printing_rank.stdout


# ---------------------------------------------------------------------------------------------------------------
# Exceptions that end the rank


def test_absent_runner_factory_gives_no_record_and_no_warning(start_rank, tmp_path):
    # --help ends the rank before the xDiT runner loads a model.
    completed = start_rank(make_rank_input(tmp_path, ["--help"]), changes={FACTORY_VARIABLE: None})

    assert [list(record) for record in read_records(tmp_path)] == [
        ["started", "world_size"],
        ["phase"],
        ["flags"],
        ["exception", "traceback"],
    ]
    assert FACTORY_VARIABLE not in completed.stderr


def test_empty_runner_factory_is_an_invalid_value_and_not_the_default(start_rank, tmp_path):
    completed = start_rank(make_rank_input(tmp_path), changes={FACTORY_VARIABLE: ""})

    assert completed.returncode == 1
    records = read_records(tmp_path)
    assert records[1] == {"runner_factory": ""}
    assert f"{FACTORY_VARIABLE}=''" in completed.stderr
    assert records[-1]["exception"].startswith("ValueError: ")
    assert "load_factory" in records[-1]["traceback"]


@pytest.mark.parametrize("flag", ["--help", "--no_such_flag_of_xdit"])
def test_exit_of_argparse_ends_the_rank_with_an_exception_record(start_rank, tmp_path, flag):
    flags = ["--model", "some/model", flag]

    completed = start_rank(make_rank_input(tmp_path, flags))

    assert completed.returncode == 1
    *_, before_last, last = read_records(tmp_path)
    assert before_last == {"flags": flags}
    assert last["exception"].startswith("SystemExit")
    assert "parse_flags" in last["traceback"]
