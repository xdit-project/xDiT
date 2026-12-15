# pytest: a conftest in a test subdirectory of a package-local session imports the package

## Facts

In pytest `9.0.3` (Python `3.12.3`), in a copy of the layout of `xDiT/tests/component` (with copies of
[pytest.ini](../../../../pytest.ini) and [tests/conftest.py](../../../conftest.py)), with a package `harness/` (with
`__init__.py`), `harness/pytest.ini` (`[pytest]`, `testpaths = harness_tests`, `addopts = --import-mode=importlib`,
`strict_markers = true`, marker `gloo`), `harness/conftest.py` (a module-level call of a `PYTHONPATH` helper of the
package, and `pytest_plugins = ["pytester"]`), `tests/component/conftest.py` (the same helper call and
`collect_ignore = ["harness", "_prototypes"]`), the test directories `harness/harness_tests/cpu/` and
`harness/harness_tests/gpu/` without `__init__.py`, and a file `harness/harness_tests/conftest.py` whose module level
runs `import harness` (code and commands in [pytest-subdir-conftest-import_code.md](pytest-subdir-conftest-import_code.md)):

1. The `import harness` of `harness/harness_tests/conftest.py` succeeds and gets `harness/__init__.py` in each of these
   runs:
   1. `python -m pytest` from `harness/harness_tests/`, without paths and with the path `cpu/test_x.py`;
   2. `python -m pytest harness/harness_tests/cpu/test_x.py` from `tests/component`;
   3. `python -m pytest test_c_demo.py harness/harness_tests/cpu/test_x.py` from `tests/component`, which uses the
      xDiT `pytest.ini` and the import mode `prepend`;
   4. `python -m pytest -o addopts= --import-mode=prepend cpu/test_x.py` from `harness/harness_tests/`.
2. In the import mode `importlib`, pytest imports this conftest as the module `harness_tests.conftest`; in the import
   mode `prepend`, as `conftest`.
3. The import works because `harness/conftest.py` loads first, as the module `harness.conftest`, and thus puts the
   package `harness` into `sys.modules` ([pytest-package-local-session.md](pytest-package-local-session.md), fact 2).
   The `ModuleNotFoundError` of fact 3 of [pytest-package-local-session.md](pytest-package-local-session.md) needs the
   ini file in `harness/harness_tests/`, so that `harness/conftest.py` does not load.

## Consequences

1. In a session whose ini file and conftest are in the package directory, a conftest in a test subdirectory can import
   the package. "It cannot import the package" is no reason to avoid such a conftest in this layout.

## How the facts were established

CPU probe on 2026-12-15 with `/venv/bin/python` (Python `3.12.3`, pytest `9.0.3`) under `/tmp`; the files, the
commands and the results are in [pytest-subdir-conftest-import_code.md](pytest-subdir-conftest-import_code.md).
