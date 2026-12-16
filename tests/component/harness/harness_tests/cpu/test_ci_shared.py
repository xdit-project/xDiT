import copy
import json
import os
import subprocess
import sys

import pytest
import yaml

from harness.ci_shared import (
    EXPERIMENT_FIELDS,
    build_flags,
    build_xdit_args,
    read_entries,
    select_entries_by_name,
)

CI_SHARED_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "ci_shared.py"))


def test_experiment_fields_match_ci():
    assert EXPERIMENT_FIELDS == {
        "name",
        "tags",
        "runner",
        "model",
        "args",
        "entrypoint",
        "num_gpus",
        "revision",
    }


def test_read_entries_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_entries(tmp_path / "missing.yaml")


def test_read_entries_rejects_invalid_yaml(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("entry: [")

    with pytest.raises(yaml.YAMLError):
        read_entries(path)


@pytest.mark.parametrize("content", ["", "name: benchmark", "{}"])
def test_read_entries_rejects_non_list_top_level(tmp_path, content):
    path = tmp_path / "not-a-list.yaml"
    path.write_text(content)

    with pytest.raises(TypeError):
        read_entries(path)


def test_read_entries_returns_top_level_items(tmp_path):
    path = tmp_path / "experiments.yaml"
    path.write_text(
        """
- 1
- {}
- name: wanted
  unknown: allowed-in-an-unselected-or-selected-entry
"""
    )

    entries = read_entries(path)
    assert entries == [
        1,
        {},
        {"name": "wanted", "unknown": "allowed-in-an-unselected-or-selected-entry"},
    ]
    assert select_entries_by_name(entries, "wanted") == [
        {"name": "wanted", "unknown": "allowed-in-an-unselected-or-selected-entry"}
    ]


def test_select_entries_by_name_returns_empty_list_without_match():
    entries = [
        {"name": "other", "unknown": "invalid-but-not-selected"},
        "not-a-mapping",
        3,
    ]

    assert select_entries_by_name(entries, "wanted") == []


def test_select_entries_by_name_returns_all_matching_mappings():
    entries = [
        {"name": "wanted", "model": "first"},
        "wanted",
        {"name": "other"},
        {"name": "wanted", "model": "second"},
    ]

    assert select_entries_by_name(entries, "wanted") == [
        {"name": "wanted", "model": "first"},
        {"name": "wanted", "model": "second"},
    ]


def test_build_flags_preserves_key_order_and_ci_value_rules():
    args = {
        "enabled": True,
        "disabled": False,
        "Mixed_Key": "unchanged",
        "items": [1, "two", None],
        "empty_items": [],
        "config": {"mode": "fast", "limit": 2},
        "empty_config": {},
        "unset": None,
        "count": 3,
        "ratio": 1.25,
        "label": "sample",
    }

    assert build_flags("org/model", args) == [
        "--model",
        "org/model",
        "--enabled",
        "--Mixed_Key",
        "unchanged",
        "--items",
        "1",
        "two",
        "None",
        "--config",
        '{"mode": "fast", "limit": 2}',
        "--unset",
        "None",
        "--count",
        "3",
        "--ratio",
        "1.25",
        "--label",
        "sample",
    ]


def test_build_flags_does_not_change_arguments():
    args = {
        "items": [1, {"nested": [2, 3]}],
        "config": {"z": 1, "a": {"nested": [4, 5]}},
        "enabled": True,
    }
    original = copy.deepcopy(args)

    build_flags("model", args)

    assert list(args.items()) == list(original.items())
    assert list(args["config"].items()) == list(original["config"].items())


def test_build_xdit_args_prepends_num_gpus():
    args = {
        "nproc_per_node": 4,
        "config": {"z": 1, "a": 2},
        "enabled": True,
    }
    original = copy.deepcopy(args)

    assert build_xdit_args(2, "model", args) == [
        "--nproc_per_node=2",
        "--model",
        "model",
        "--nproc_per_node",
        "4",
        "--config",
        '{"z": 1, "a": 2}',
        "--enabled",
    ]
    assert list(args.items()) == list(original.items())
    assert list(args["config"].items()) == list(original["config"].items())


def test_build_xdit_args_without_num_gpus_only_builds_flags():
    args = {"config": {"z": 1, "a": 2}, "enabled": True}
    original = copy.deepcopy(args)

    assert build_xdit_args(None, "model", args) == [
        "--model",
        "model",
        "--config",
        '{"z": 1, "a": 2}',
        "--enabled",
    ]
    assert list(args.items()) == list(original.items())
    assert list(args["config"].items()) == list(original["config"].items())


def test_import_ci_shared_does_not_load_torch_or_xfuser(tmp_path):
    code = """
import json
import sys
import harness.ci_shared

print(json.dumps({
    "file": harness.ci_shared.__file__,
    "torch": any(name == "torch" or name.startswith("torch.") for name in sys.modules),
    "xfuser": any(name == "xfuser" or name.startswith("xfuser.") for name in sys.modules),
}))
"""

    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=os.environ.copy(),
        check=True,
        capture_output=True,
        text=True,
    )

    state = json.loads(completed.stdout)
    assert os.path.abspath(state["file"]) == CI_SHARED_PATH
    assert state == {"file": state["file"], "torch": False, "xfuser": False}
