"""Tests of the adapter of the xDiT runner (instance_a_2_2.md: 2.2.6, instance_a_3.md: 3, instance_a_4.md: 4)."""

from argparse import Namespace
import importlib
import json
import logging
import os
import subprocess
import sys

import pytest

from harness import xdit_runner
from harness.testing.import_probe import probe_imports


XDIT_RUNNER_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "xdit_runner.py"))
RENDEZVOUS_VARIABLES = ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")


class Factories:
    """The target of a nested qualified name."""

    class Nested:
        pass


def make_runner(args):
    """The target of a simple qualified name."""


NOT_CALLABLE = 3


class RecordingRunner:
    """A runner that records its construction and the calls of its methods in `calls`, in their order."""

    INPUT_ARGS = {"preprocessed": True}

    def __init__(self, args):
        self.calls = [("factory", args)]

    def print_args(self, args):
        self.calls.append(("print_args", args))

    def preprocess_args(self, args):
        self.calls.append(("preprocess_args", args))
        return self.INPUT_ARGS

    def initialize(self, input_args):
        self.calls.append(("initialize", input_args))


@pytest.fixture
def default_runner_module(monkeypatch):
    """The module `xfuser.runner`. Its first import changes `os.environ` if `RANK` is absent or empty."""
    monkeypatch.setenv("RANK", "0")
    return importlib.import_module("xfuser.runner")


# ---------------------------------------------------------------------------------------------------------------
# setup_logging()


@pytest.fixture
def logging_calls(monkeypatch, default_runner_module):
    """The calls of the doubles of the two logging setups."""
    calls = []
    monkeypatch.setattr(default_runner_module, "setup_logging", lambda: calls.append("xdit"))
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: calls.append(kwargs))
    return calls


def test_setup_logging_without_spec_uses_the_setup_of_xdit(logging_calls):
    xdit_runner.setup_logging(None)

    assert logging_calls == ["xdit"]


@pytest.mark.parametrize("spec", ["", "pkg.mod:Factory"])
def test_setup_logging_with_spec_does_not_use_xdit(logging_calls, spec):
    xdit_runner.setup_logging(spec)

    assert logging_calls == [{"level": logging.INFO}]


# ---------------------------------------------------------------------------------------------------------------
# load_factory()


def test_load_factory_without_spec_returns_the_xdit_runner(default_runner_module):
    assert xdit_runner.load_factory(None) is default_runner_module.xFuserModelRunner


@pytest.mark.parametrize(
    ("qualified_name", "target"),
    [("make_runner", make_runner), ("Factories.Nested", Factories.Nested)],
)
def test_load_factory_returns_the_named_object(qualified_name, target):
    assert xdit_runner.load_factory(f"{__name__}:{qualified_name}") is target


@pytest.mark.parametrize(
    "spec", ["", "pkg.mod", "pkg.mod:A:B", "pkg.mod::A", ":", ":F", ".mod:F", "..mod:F", "pkg.mod:"]
)
def test_load_factory_rejects_a_malformed_spec(spec):
    with pytest.raises(ValueError) as caught:
        xdit_runner.load_factory(spec)

    assert repr(spec) in str(caught.value)


def test_load_factory_rejects_a_target_that_is_not_callable():
    with pytest.raises(TypeError, match="NOT_CALLABLE"):
        xdit_runner.load_factory(f"{__name__}:NOT_CALLABLE")


def test_load_factory_keeps_the_exception_of_the_import(monkeypatch, tmp_path):
    (tmp_path / "failing_factory_module.py").write_text("raise LookupError('from the module')\n")
    monkeypatch.syspath_prepend(tmp_path)

    with pytest.raises(LookupError, match="^from the module$"):
        xdit_runner.load_factory("failing_factory_module:Factory")
    with pytest.raises(ModuleNotFoundError) as caught:
        xdit_runner.load_factory("absent_factory_module:Factory")
    assert caught.value.name == "absent_factory_module"


@pytest.mark.parametrize("qualified_name", ["absent", "Factories.absent"])
def test_load_factory_keeps_the_exception_of_the_attribute_lookup(qualified_name):
    with pytest.raises(AttributeError) as caught:
        xdit_runner.load_factory(f"{__name__}:{qualified_name}")

    assert caught.value.name == "absent"


# ---------------------------------------------------------------------------------------------------------------
# parse_flags()


def test_parse_flags_reads_the_given_flags():
    namespace = xdit_runner.parse_flags(["--model", "some/model", "--num-inference-steps", "5", "--use_torch_compile"])

    assert namespace.model == "some/model"
    assert namespace.num_inference_steps == 5
    assert namespace.use_torch_compile is True


def test_parse_flags_gives_the_arguments_of_main(monkeypatch, default_runner_module):
    flags = ["--model", "some/model", "--num-inference-steps", "5", "--use_torch_compile"]

    class Built(Exception):
        """Ends `main()` at the construction of the runner, and holds the arguments that the runner got."""

    def build(args):
        raise Built(args)

    monkeypatch.setattr(default_runner_module, "setup_logging", lambda: None)
    monkeypatch.setattr(default_runner_module, "xFuserModelRunner", build)
    monkeypatch.setattr(sys, "argv", ["xdit", *flags])
    with pytest.raises(Built) as caught:
        default_runner_module.main()

    assert vars(xdit_runner.parse_flags(flags)) == caught.value.args[0]


@pytest.mark.parametrize(
    ("flags", "code"),
    [(["--help"], 0), (["--model", "some/model", "--no_such_flag_of_xdit"], 2)],
    ids=["help", "unknown"],
)
def test_parse_flags_leaves_the_exit_of_argparse(flags, code):
    with pytest.raises(SystemExit) as caught:
        xdit_runner.parse_flags(flags)

    assert caught.value.code == code


# ---------------------------------------------------------------------------------------------------------------
# build_runner() and load_model()


def test_build_runner_calls_the_factory_and_prints_the_arguments():
    namespace = Namespace(model="some/model", seed=7)

    runner = xdit_runner.build_runner(namespace, RecordingRunner)

    assert isinstance(runner, RecordingRunner)
    assert runner.calls == [("factory", vars(namespace)), ("print_args", vars(namespace))]


def test_build_runner_without_factory_uses_the_xdit_runner_and_not_the_variable(monkeypatch, default_runner_module):
    monkeypatch.setattr(default_runner_module, "xFuserModelRunner", RecordingRunner)
    monkeypatch.setenv("XDITTEST_RUNNER_FACTORY", f"{__name__}:make_runner")

    assert isinstance(xdit_runner.build_runner(Namespace(model="some/model")), RecordingRunner)


def test_load_model_initializes_with_the_preprocessed_arguments_and_returns_them():
    namespace = Namespace(model="some/model", seed=7)
    runner = RecordingRunner(None)
    runner.calls.clear()

    input_args = xdit_runner.load_model(runner, namespace)

    assert input_args is RecordingRunner.INPUT_ARGS
    assert runner.calls == [("preprocess_args", vars(namespace)), ("initialize", input_args)]


# ---------------------------------------------------------------------------------------------------------------
# Imports


def test_import_loads_no_xdit_runner_pytest_or_rank_log():
    probe = probe_imports("harness.xdit_runner")

    assert probe.files["harness.xdit_runner"] == XDIT_RUNNER_PATH
    assert probe.loaded("xfuser.runner", "pytest", "harness.rank_log") == []


def test_custom_factory_leaves_the_xdit_runner_and_the_environment_alone(tmp_path):
    # The child finds the module of the factory in its working directory.
    (tmp_path / "factory_module.py").write_text(
        "from unittest import mock\n\n\ndef make_runner(args):\n    return mock.Mock()\n"
    )
    code = """
import json
import os
import sys

import harness.xdit_runner as xdit_runner

spec = "factory_module:make_runner"
xdit_runner.setup_logging(spec)
factory = xdit_runner.load_factory(spec)
namespace = xdit_runner.parse_flags(["--model", "some/model"])
xdit_runner.load_model(xdit_runner.build_runner(namespace, factory), namespace)
print(json.dumps({
    "factory": [factory.__module__, factory.__qualname__],
    "model": namespace.model,
    "xfuser.runner": "xfuser.runner" in sys.modules,
    "variables": [name for name in sys.argv[1:] if name in os.environ],
}))
"""
    env = {name: value for name, value in os.environ.items() if name not in RENDEZVOUS_VARIABLES}

    completed = subprocess.run(
        [sys.executable, "-c", code, *RENDEZVOUS_VARIABLES],
        cwd=tmp_path,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "factory": ["factory_module", "make_runner"],
        "model": "some/model",
        "xfuser.runner": False,
        "variables": [],
    }
