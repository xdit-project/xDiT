# Code of the experiment of [pytest-package-local-session.md](pytest-package-local-session.md)

Layout under `/tmp/probe_dc/xDiT`: copies of [pytest.ini](../../../../pytest.ini) and
[tests/conftest.py](../../../conftest.py), a copy of [_prototypes/](../../_prototypes/), and these files in
`tests/component` (`C`):

```text
conftest.py          from harness.pythonpath import inject_self_to_pythonpath
                     inject_self_to_pythonpath()
                     collect_ignore = ["harness", "_prototypes"]
test_c_demo.py       import harness; one test: a subprocess with another cwd imports harness.testing.fake_runner
harness/__init__.py  empty (pytest-package-local-session.md: fact 7: a module __getattr__ that logs the name and raises AttributeError)
harness/pythonpath.py
    def inject_self_to_pythonpath() -> str:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        old = os.environ.get("PYTHONPATH", "")
        if not old: os.environ["PYTHONPATH"] = root; return root
        if any(os.path.isabs(e) and os.path.normpath(e) == root for e in old.split(os.pathsep)): return root
        os.environ["PYTHONPATH"] = root + os.pathsep + old; return root
harness/testing/__init__.py      empty
harness/testing/fake_runner.py   def factory(args): ...
harness/pytest.ini
    [pytest]
    testpaths = harness_tests
    addopts = --import-mode=importlib
    strict_markers = true
    markers =
        gloo: spawns multiple ranks over Gloo on CPU; no accelerator required
harness/conftest.py
    import os
    import pytest
    from harness.pythonpath import inject_self_to_pythonpath
    inject_self_to_pythonpath()
    pytest_plugins = ["pytester"]
    def pytest_configure(config):
        os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")
        # pytest-package-local-session.md: fact 6 only:
        if config.inipath is None or os.path.abspath(config.inipath) != <harness/pytest.ini>:
            raise pytest.UsageError("tests of the harness need their own session ...")
harness/harness_tests/cpu/test_x.py
    test_info: prints __name__, rootpath, inipath, import mode, the loaded conftest files, harness.__file__,
               PYTHONPATH, "tests/component in sys.path", HSA_DISABLE_COREDUMP_ON_EXCEPTION
    test_child_imports_harness: subprocess (cwd tmp_path) imports harness and harness.testing.fake_runner
    test_gloo_marker: @pytest.mark.gloo
    test_pytester_subprocess / test_pytester_inprocess: pytester.makepyfile(an inner test that imports
               harness.testing.fake_runner); runpytest_subprocess() / runpytest(); assert_outcomes(passed=1)
harness/harness_tests/gpu/test_x.py   one test that prints __name__
harness/_temp/test_strict_probe.py    one test with @pytest.mark.not_registered_marker
```

Runs (`PYTHONPATH` unset, `-p no:cacheprovider` except for pytest-package-local-session.md: fact 8, `PROBE_ROOT=$C`):

```text
baseline: without harness/pytest.ini and harness/conftest.py
  C$ python -m pytest -p pytester -q -s harness/harness_tests/cpu
       module=test_x, inifile=<root>/pytest.ini, prepend, conftests ../conftest.py + conftest.py: 5 passed
  C$ python -m pytest -p pytester -q harness/harness_tests/cpu harness/harness_tests/gpu
       import file mismatch: 1 error during collection
with harness/pytest.ini (first with addopts = --strict-markers -p pytester --import-mode=importlib)
  C$ python -m pytest -q -s harness/harness_tests/cpu/test_x.py     module=harness_tests.cpu.test_x,
       rootdir=harness, importlib, conftests [harness/conftest.py], HSA=1, child and pytester: 5 passed
  C$ python -m pytest -q harness/harness_tests                      6 passed (gpu: harness_tests.gpu.test_x)
  harness$ pytest -q ; harness$ python -m pytest -q                 6 passed each (testpaths)
  cpu$ pytest -q ; cpu$ python -m pytest -q                         5 passed each
  <root>$ pytest -q tests/component/harness/harness_tests           6 passed
  harness_tests$ python -m pytest -q ; ... cpu/test_x.py gpu/test_x.py   (2026-12-15, without _temp, test_x.py
       of cpu with test_info, a child import, the gloo marker and a pytester subprocess run; gpu with one test):
       rootdir=harness, inifile=harness/pytest.ini, importlib, PYTHONPATH=<C>, HSA=1: 5 passed each
  harness_tests$ pytest -q cpu/test_x.py::test_info                 same rootdir, inifile and mode: 1 passed
  C$ python -m pytest -q harness/_temp/test_strict_probe.py         addopts --strict-markers: 1 passed, 1 warning
                                                                    strict_markers = true: collection error
  C$ python -m pytest -q test_c_demo.py harness/harness_tests/cpu/test_x.py
       inifile=<root>/pytest.ini, prepend, three conftests; with -p pytester only in addopts: 2 errors
       (fixture 'pytester' not found); with pytest_plugins in harness/conftest.py: 6 passed (both orders)
  C$ python -m pytest -q test_c_demo.py harness/harness_tests      import file mismatch (prepend)
  C$ python -m pytest --collect-only -q .   and  <root>$ pytest --collect-only -q tests/component
       only tests/component/test_c_demo.py::test_c_child
  <root>$ pytest --collect-only -q tests/component tests/component/harness/harness_tests/cpu   (both orders)
       only test_c_demo.py; with --keep-duplicates the harness path stays
  harness$ pytest -q harness_tests/cpu/test_x.py::test_info         importlib: tests/component in sys.path False;
                                                                    prepend: True
pytest-package-local-session.md: fact 3: harness_tests/pytest.ini and harness_tests/conftest.py instead; harness_tests$ pytest -q
        --import-mode={importlib,prepend} cpu: ModuleNotFoundError: No module named 'harness' (both)
pytest-package-local-session.md: fact 6: with the inipath check: harness runs 6 passed; C$ python -m pytest -q test_c_demo.py
        harness/harness_tests/cpu/test_x.py: "ERROR: tests of the harness need their own session";
        test_c_demo.py alone and the directory run "." : 1 passed
pytest-package-local-session.md: fact 7: harness$ pytest -q harness_tests/cpu/test_x.py with the logging __getattr__: names read
        __bases__ (3), __test__ (6), pytest_plugins, setUpModule, setup_module, tearDownModule, teardown_module
pytest-package-local-session.md: fact 8: C$ python -m pytest -q harness/harness_tests/gpu (cache on): harness/.pytest_cache created
```
