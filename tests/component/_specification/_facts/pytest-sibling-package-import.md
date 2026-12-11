# pytest: import of a sibling package and collection of its `test_*.py` modules

## Facts

In pytest `9.0.3` (Python `3.12.3`), with the settings of [pytest.ini](../../../../pytest.ini) (no `pythonpath`, no
`python_files`, no `--import-mode`, so the import mode is `prepend` and `python_files` is `test_*.py` and
`*_test.py`) and the root [conftest.py](../../../conftest.py) of the tests:

1. A test file `<dir>/pkg_tests/test_x.py` cannot import a package `<dir>/pkg/` when `<dir>` and `<dir>/pkg_tests`
   have no `__init__.py` and `<dir>` has no `conftest.py`: collection ends with an error for the test file
   (`ModuleNotFoundError`). pytest puts the directory of the test file on `sys.path`, not its parent.
2. With an empty `<dir>/conftest.py`, the same command passes: pytest puts the directory of each `conftest.py` that
   it loads on `sys.path`.
3. When `<dir>` is collected, a module `<dir>/pkg/test_definition.py` of the package is collected as a test module,
   and its module-level function `test_c` becomes the test `pkg/test_definition.py::test_c`.
4. The probe used `<dir>` = `tests/component`, `pkg` = `harness` and `pkg_tests` = `harness_tests` in a copy of the
   layout. It did not test other import modes, an installed package, or a run with `PYTHONPATH` set.

## Consequences

1. Tests in a directory next to the package they test need a `conftest.py` in the common parent directory, a
   `pythonpath` setting, or an installed package, from the first test on.
2. A module of a non-test package must not match `python_files`, or its module-level `test_*` functions and `Test*`
   classes are collected and its `pytest_*` functions act as hooks of that module.

## How the facts were established

CPU probe on 2026-12-11 with `/venv/bin/python` (Python `3.12.3`, pytest `9.0.3`) in a temporary copy of the layout;
the code is in [pytest-sibling-package-import_code.md](pytest-sibling-package-import_code.md).
