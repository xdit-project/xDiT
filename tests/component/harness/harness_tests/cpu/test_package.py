import json
import os
import subprocess
import sys

import pytest

from harness.pythonpath import inject_self_to_pythonpath


COMPONENT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


@pytest.mark.parametrize("value", [None, ""])
def test_inject_self_to_pythonpath_creates_root_only(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", value)
    old_sys_path = sys.path.copy()

    assert inject_self_to_pythonpath() == COMPONENT_ROOT
    assert os.environ["PYTHONPATH"] == COMPONENT_ROOT
    assert sys.path == old_sys_path


@pytest.mark.parametrize(
    "first",
    [
        "{root}",
        "{root}/.",
        "{root}/sub/..",
    ],
)
def test_inject_self_to_pythonpath_leaves_equivalent_first_entry_unchanged(monkeypatch, first):
    value = first.format(root=COMPONENT_ROOT) + os.pathsep + "/other"
    monkeypatch.setenv("PYTHONPATH", value)
    old_sys_path = sys.path.copy()

    assert inject_self_to_pythonpath() == COMPONENT_ROOT
    assert os.environ["PYTHONPATH"] == value
    assert sys.path == old_sys_path


@pytest.mark.parametrize(
    "old",
    [
        "/other{sep}{root}",
        ".",
        "relative{sep}/other",
        "/other",
    ],
)
def test_inject_self_to_pythonpath_prepends_root_and_is_idempotent(monkeypatch, old):
    old = old.format(sep=os.pathsep, root=COMPONENT_ROOT)
    monkeypatch.setenv("PYTHONPATH", old)
    old_sys_path = sys.path.copy()

    assert inject_self_to_pythonpath() == COMPONENT_ROOT
    expected = COMPONENT_ROOT + os.pathsep + old
    assert os.environ["PYTHONPATH"] == expected
    assert sys.path == old_sys_path

    assert inject_self_to_pythonpath() == COMPONENT_ROOT
    assert os.environ["PYTHONPATH"] == expected
    assert sys.path == old_sys_path


def test_relative_entry_that_resolves_to_root_does_not_count(monkeypatch):
    monkeypatch.chdir(COMPONENT_ROOT)
    monkeypatch.setenv("PYTHONPATH", ".")
    old_sys_path = sys.path.copy()

    assert inject_self_to_pythonpath() == COMPONENT_ROOT
    assert os.environ["PYTHONPATH"] == COMPONENT_ROOT + os.pathsep + "."
    assert sys.path == old_sys_path


def test_inject_self_to_pythonpath_keeps_symbolic_link_root(tmp_path):
    # A process that imported the package through a symbolic link keeps the link in the root, so the entry that it
    # imported the package from counts as the root (test_definition.md, section 1.3.2.1).
    link = tmp_path / "link"
    link.symlink_to(COMPONENT_ROOT, target_is_directory=True)
    code = """
import json
import os
import harness
import harness.pythonpath

root = harness.pythonpath.inject_self_to_pythonpath()
print(json.dumps({"root": root, "pythonpath": os.environ["PYTHONPATH"], "file": harness.__file__}))
"""

    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(link)},
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "root": str(link),
        "pythonpath": str(link),
        "file": os.path.join(str(link), "harness", "__init__.py"),
    }


def test_package_import_is_isolated_in_another_working_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/not-the-package")
    inject_self_to_pythonpath()
    code = """
import json
import sys
import harness

print(json.dumps({
    "file": harness.__file__,
    "torch": "torch" in sys.modules,
    "xfuser": "xfuser" in sys.modules,
    "pytest": "pytest" in sys.modules,
    "harness_submodules": sorted(
        name for name in sys.modules
        if name.startswith("harness.")
    ),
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
    assert os.path.abspath(state["file"]) == os.path.join(COMPONENT_ROOT, "harness", "__init__.py")
    assert state == {
        "file": state["file"],
        "torch": False,
        "xfuser": False,
        "pytest": False,
        "harness_submodules": [],
    }
