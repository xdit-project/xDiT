# Changes to the pytest_integration prototype: additions

This document adds to [prototype_changes.md](prototype_changes.md). Where the two documents differ, this document
applies. The section numbers of the README refer to
[_prototypes/pytest_integration/README.md](../_prototypes/pytest_integration/README.md).

1. **Hidden from the component tests.** `collect_ignore` of `xDiT/tests/component/conftest.py` contains
   `_prototypes` ([test_definition.md](test_definition.md), section 1.3.1). Thus a run of the directory
   `xDiT/tests/component` or of a parent directory does not collect the prototype tests. The prototype tests are for
   manual runs only.
2. **A `pytest.ini` of the prototype.** The prototype gets the file `_prototypes/pytest_integration/pytest.ini` with
   only the line `[pytest]`. A manual run of the prototype tests starts in `_prototypes/pytest_integration/`, with
   the commands of README section 1.
   1. Reason: `xDiT/tests/component/conftest.py` imports the package `harness`, so a prototype test that runs
      `import harness` gets the package and not the prototype module `harness.py`. The ini file makes the prototype
      directory the root directory of the run, so the conftest files of the parent directories do not load
      ([pytest-conftest-scope.md](_facts/pytest-conftest-scope.md), fact 5 and consequence 1).
   2. The README section 2.6.4 ("No `pytest.ini`") changes to match.
3. **Ported tests.** The prototype tests that the harness takes (for example the tests in `terminal_tests/`,
   [prototype_changes.md](prototype_changes.md), section 1.3) become tests of the harness in
   `harness/harness_tests/cpu/` ([harness_tests.md](harness_tests.md), section 2). They do not use
   `sys.path.insert`: they import the modules of the package `harness`, which the session makes importable
   ([harness_tests.md](harness_tests.md), section 3.2).
4. **The `pytest.ini` files of the harness.** This item replaces [prototype_changes.md](prototype_changes.md), section
   2.12. The component tests have no `pytest.ini` of their own: they use [pytest.ini](../../../pytest.ini) of xDiT.
   `harness/pytest.ini` applies only to the tests of the harness ([harness_tests.md](harness_tests.md), section 3.1).
