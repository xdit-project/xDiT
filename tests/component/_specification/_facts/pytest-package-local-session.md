# pytest: a session of its own for the tests inside a package directory

## Facts

In pytest `9.0.3` (Python `3.12.3`), in a copy of the layout of `xDiT/tests/component` (with copies of
[pytest.ini](../../../../pytest.ini) and [tests/conftest.py](../../../conftest.py)), with a package `harness/` (with
`__init__.py`), the files `harness/pytest.ini` and `harness/conftest.py`, and the test directories
`harness/harness_tests/cpu/` and `harness/harness_tests/gpu/` without `__init__.py`, each with a module `test_x.py`
(code and commands in [pytest-package-local-session_code.md](pytest-package-local-session_code.md)):

1. Each run whose command-line paths are all in `harness/` uses `harness/pytest.ini` and the root directory
   `harness/`, and loads `harness/conftest.py` but not `tests/component/conftest.py` and not `tests/conftest.py`.
   This held for `python -m pytest` from `tests/component` with the paths `harness/harness_tests` and
   `harness/harness_tests/cpu/test_x.py`; for `pytest` and `python -m pytest` from `harness/` without paths (the
   `testpaths` of `harness/pytest.ini` apply) and from `harness/harness_tests/cpu` without paths; and for `pytest`
   from `<root>` with the path `tests/component/harness/harness_tests`; and for `python -m pytest` from
   `harness/harness_tests` without paths and with the paths `cpu/test_x.py gpu/test_x.py`, and for `pytest` from
   there with `cpu/test_x.py::test_info`.
2. pytest imports `harness/conftest.py` as the module `harness.conftest`, because `harness/` has an `__init__.py`,
   and it imports the package `harness` before. In importlib mode, pytest does not change `sys.path` for this:
   `tests/component` was not on `sys.path`, and `import harness` and `import harness.testing.fake_runner` in the
   test modules still worked through `sys.modules["harness"]`. In prepend mode, pytest inserts `tests/component`
   into `sys.path`.
3. A `conftest.py` in `harness/harness_tests/` (no `__init__.py`), with the ini file in that directory, cannot import
   `harness` (`ModuleNotFoundError`) in a `pytest` run from that directory, in importlib mode and in prepend mode.
4. In importlib mode, a test module in a directory without `__init__.py` gets the module name of its path relative to
   the root directory, for example `harness_tests.cpu.test_x` and `harness_tests.gpu.test_x`, so both modules run in
   one session. In prepend mode, which a session with the xDiT `pytest.ini` uses, the same two files stop the
   collection with "import file mismatch", because the module name is the basename.
5. `pytest_plugins = ["pytester"]` in `harness/conftest.py` works in the runs of item: fact 1, and in a run from
   `tests/component` that names a test file of `tests/component` and a test file in `harness/harness_tests`, in
   either order: in both, `harness/conftest.py` loads before the configuration ends. With the plugin, an inner
   session of `pytester.runpytest()` and of `pytester.runpytest_subprocess()` whose test imports
   `harness.testing.fake_runner` passes; the subprocess gets `harness` from the `PYTHONPATH` that
   `harness/conftest.py` prepended.
6. A run whose paths are not all in `harness/` uses the xDiT `pytest.ini`, prepend mode, and the conftest files of
   `tests/` and `tests/component/` together with `harness/conftest.py`. A check in `pytest_configure(config)` of
   `harness/conftest.py` that `config.inipath` is `harness/pytest.ini`, which raises `pytest.UsageError` otherwise,
   stops such a run before the collection. It does not affect runs without paths in `harness/` or runs of item: fact 1.
7. When `harness/` is the root directory, `harness/` is a `Package` node, and pytest reads these attributes of the
   module `harness` through its module `__getattr__`: `__test__`, `__bases__`, `pytest_plugins`, `setUpModule`,
   `setup_module`, `tearDownModule` and `teardown_module`.
8. The cache plugin writes `harness/.pytest_cache/` (it contains a `.gitignore` with `*`). `testpaths =
   harness_tests/cpu` makes a run from `harness/` without paths collect only `harness_tests/cpu`.

## Consequences

1. A package runs its own tests in a separate session with an ini file in the package directory and a `conftest.py`
   that is a module of the package.
2. Such a session restates what it needs from the parent ini and conftest files, for example markers, strictness and
   environment variables.
3. importlib mode in that ini file lets test files with equal basenames in sibling directories run in one session.
4. A lazy module `__getattr__` of the package raises `AttributeError` for unknown names, because pytest reads them.

## How the facts were established

CPU probes on 2026-12-14 and 2026-12-15 with `/venv/bin/python` (Python `3.12.3`, pytest `9.0.3`) under `/tmp`; the files, the
commands and the results are in [pytest-package-local-session_code.md](pytest-package-local-session_code.md).
