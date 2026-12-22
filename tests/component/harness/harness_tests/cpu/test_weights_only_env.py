import os

import pytest

from harness.testing.import_probe import probe_imports
from harness.weights_only_env import forced_weights_only_value


WEIGHTS_ONLY_ENV_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "weights_only_env.py"))


@pytest.mark.parametrize("value", ["1", "y", "Y", "yes", "Yes", "true", "TRUE"])
def test_value_that_torch_reads_as_true_is_returned_unchanged(value):
    assert forced_weights_only_value({"TORCH_FORCE_WEIGHTS_ONLY_LOAD": value}) == value


@pytest.mark.parametrize("value", ["", "0", "false", "no", "on", "2", " 1", "true "])
def test_other_value_gives_none(value):
    assert forced_weights_only_value({"TORCH_FORCE_WEIGHTS_ONLY_LOAD": value}) is None


def test_absent_variable_gives_none():
    assert forced_weights_only_value({"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}) is None


def test_only_the_given_environment_counts(monkeypatch):
    monkeypatch.setenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")

    assert forced_weights_only_value({}) is None
    assert forced_weights_only_value(os.environ) == "1"


def test_import_weights_only_env_loads_no_torch_xfuser_or_pytest():
    probe = probe_imports("harness.weights_only_env")

    assert probe.files["harness.weights_only_env"] == WEIGHTS_ONLY_ENV_PATH
    assert probe.loaded("torch", "xfuser", "pytest") == []
