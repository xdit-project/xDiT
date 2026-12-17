"""Import probe: the modules that an import loads, seen in a fresh interpreter.

The harness tests check import isolation (instance_a.md, sections 2.3.3 and 2.3.4; test_definition.md, section 1.3)
with this probe. A fresh interpreter is needed because the test process has already imported pytest and maybe torch.
"""

from dataclasses import dataclass
import json
import os
import subprocess
import sys
import tempfile

# The child gets the module names as arguments, so no name is ever pasted into code.
_PROBE_CODE = """
import importlib
import json
import os
import sys

names = sys.argv[1:]
files = {name: os.path.abspath(importlib.import_module(name).__file__) for name in names}
print(json.dumps({"modules": sorted(sys.modules), "files": files}))
"""


@dataclass(frozen=True)
class ImportProbe:
    """The state of a fresh interpreter after the imports of `probe_imports()`.

    `modules` holds the keys of `sys.modules`; `files` maps each imported module to the absolute path of its file.
    The state also holds the modules of the probe itself (`importlib`, `json`, `os`, `sys` and their dependencies).
    """

    modules: frozenset[str]
    files: dict[str, str]

    def loaded(self, *packages: str) -> list[str]:
        """Return the packages of `packages`, in their order, that are loaded themselves or through a submodule."""
        return [package for package in packages if package in self.modules or self.submodules(package)]

    def submodules(self, package: str) -> list[str]:
        """Return the sorted names of the loaded submodules of `package`, at any depth."""
        prefix = package + "."
        return sorted(name for name in self.modules if name.startswith(prefix))


def probe_imports(*module_names: str) -> ImportProbe:
    """Import `module_names` in order in a new interpreter and return its state.

    The child runs `sys.executable` with a copy of `os.environ`, so it finds `harness` through the `PYTHONPATH` that
    `harness/conftest.py` sets. Its working directory is a new empty directory, so the directory of the caller does
    not shadow a module. Raises `RuntimeError` with the module names and the stderr of the child if the child fails.
    """
    with tempfile.TemporaryDirectory() as cwd:
        completed = subprocess.run(
            [sys.executable, "-c", _PROBE_CODE, *module_names],
            cwd=cwd,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"the import of {list(module_names)!r} in a fresh interpreter failed with exit code "
            f"{completed.returncode}:\n{completed.stderr}"
        )
    state = json.loads(completed.stdout)
    return ImportProbe(frozenset(state["modules"]), state["files"])
