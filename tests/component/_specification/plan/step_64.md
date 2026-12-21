# Step 64: TD70 registry, `@configuration`, and the lazy exports of `harness/__init__.py`

Plan rules: [plan.md](../plan.md). Stage overview: [stage_5_test_definition.md](stage_5_test_definition.md).

1. **Type and goal.** `code`. Implement the decorator `harness.configuration()` with all checks during collection,
   the TD70 ([requirements_TD.md](../requirements_TD.md)) registry of the session, the hook `pytest_generate_tests()` of the configuration class, the members that
   the decorator adds to the class, and the lazy exports of `harness/__init__.py`.
2. **Prerequisites.** Step 02 (`harness/__init__.py`, the names of Appendix A), Step 06 (`parse_component_path()`),
   Step 08 (the entry, the merge and the checks of the merged xDiT settings), Step 63. Step 01 (gate, passed: E01.1,
   E01.2, E01.3 and E01.7; the answer to Q05.2, which Step 05.5 holds) and Step 62 (gate, passed: E62.1 and
   E62.2, and the answer to Q64.1). The tests of this step do not need Step 74: they empty the registry themselves.
3. **Target files.**
   1. `xDiT/tests/component/harness/config_decorator.py` (mandated: [test_definition_1.md](../test_definition_1.md): 1.3.6).
   2. `xDiT/tests/component/harness/__init__.py` (mandated: test_definition_1.md: 1.3).
      The file exists from Step 02 on and imports nothing; this step adds the lazy exports.
   3. `<harness tests>/test_configuration_decorator.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: TD10, TD20, TD30, TD40, TD60, TD70, TD80, TD85, CP20 ([requirements_CP.md](../requirements_CP.md)), CP60,
      CP140, CP150, PI50 ([requirements_PI.md](../requirements_PI.md)), PI60.1, FD40 ([requirements_FD.md](../requirements_FD.md)), HL30 ([requirements_HL.md](../requirements_HL.md)), HL120, HL160; [requirements_appendix_a.md](../requirements_appendix_a.md)
      (`check_config_name()`, `tstcase_id()`, `metrics_file_path()`).
   2. Up-to-date specification: test_definition_1.md: 1.3-1.9, [test_definition_2_2.md](../test_definition_2_2.md): 2.2 and [test_definition_7.md](../test_definition_7.md): 7;
      [component_paths.md](../component_paths.md) sections 1.4 and 2; [instance_a.md](../instance_a.md) sections
      2.3.3 and 2.3.4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 1, 6 and 11;
      `harness_tests.md (new file)`: 8). Of item 8, this step holds the errors of the decorator, and Step 78 holds the
      tests in a pytest session.
   4. Facts: [pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md).
   5. Design basis: none. `make_test` of [pytest_integration.md](../pytest_integration.md) sections 2 and 3 does not
      apply (TD10; [spec_update.md](../../spec_update.md) `pytest_integration.md`: 1).
5. **Answers to single-step questions.**
   1. Q64.1: not answered (asked in Step 62).
6. **Scope and key invariants.**
   1. The configuration call is `harness.configuration(*, yaml_path=None, entry=None, overrides=None, components,
      fidelity_check_override=None, deadlines=None, reference=None)`. All parameters are keyword-only, and the call
      has no `name` parameter (test_definition_2_2.md: 2.2; TD60).
   2. `harness.configuration(...)` only stores its parameters and returns the decorator. The decorator checks the
      rules when it gets the class, in the order of test_definition_1.md: 1.9.1.1-1.9.1.8, and stops at the first error. The checks of `name` run at test_definition_1.md: 1.9.1.3 (present, a
      `str`) and at test_definition_1.md: 1.9.1.5 (TD80 with `check_config_name()`, chained), and the answer to Q64.1 gives the
      place of the rules that two sections state.
   3. The rules of the configuration class (test_definition_1.md: 1.4): the decorated
      object is a class; its name starts with `Test` (TD10); its only base class is `object`; the keys of
      `cls.__dict__` do not contain `__init__`, `__new__`, `__test__`, `test_c`, `pytest_generate_tests` or a name
      that starts with `xdittest_`; `cls.__qualname__` is equal to `cls.__name__`. The class can define all other
      members, and the harness does not check them (test_definition_1.md: 1.4.3).
   4. The decorator calls the checks of the parameter types of Step 63 (test_definition_1.md: 1.9.1.1, with the split that the
      answer to Q64.1 gives), the entry helper, the merge and the checks of the merged xDiT settings of Step 08, which
      hold the check and the copies of `overrides` (test_definition_1.md: 1.9.1.3), the other functions of Step 63 (test_definition_1.md:
      1.9.1.4), `parse_component_path()` of Step 06 for each key of
      `components` (test_definition_1.md: 1.9.1.6; CP60, CP140), and `metrics_file_path(".", <configuration name>, <case
      identifier>)` of Appendix A for each case (test_definition_1.md: 1.9.1.7; FD40). The entry helper of Step 08 resolves a
      relative `yaml_path` from `os.getcwd()`; the decorator calls it when it runs (test_definition_2_2.md: 2.2.1; TD20).
   5. Messages and exception types (test_definition_1.md: 1.9.3): a value of a wrong
      type raises `TypeError`, and every other error raises `ValueError`. The message names the module, the class and
      the rule. If a function that the decorator calls raises the error, the decorator raises an exception with this
      information, chained with `raise ... from` (test_definition_1.md: 1.9.3.2). The answer to Q05.2 (Step 05.5.2) gives the class of
      an error of the YAML reader of Step 05. Python itself raises the `TypeError` for a
      missing or an unknown parameter of `harness.configuration()` (test_definition_1.md: 1.9.3.3).
   6. The TD70 registry (test_definition_7.md: 7.4): one registry of the pytest
      session holds the name, the module and the class of each configuration.
      1. The decorator registers a configuration after all other checks, so the registry holds only configurations
         that passed them (test_definition_1.md: 1.9.1.8).
      2. If the registry has the name already, the decorator raises an error that names both classes and both
         modules (test_definition_7.md: 7.4.1).
      3. If the registry has a class with the same module and the same qualified name, the decorator raises an error
         (test_definition_7.md: 7.4.2).
      4. The module gives a function that empties the registry (suggested name: `reset_registry()`). The harness
         plugin calls it in `pytest_configure` (test_definition_7.md: 7.4.1); that call belongs to Step 74.
      5. Because the decorator registers during the import of the test module, the checks cover the configurations
         that `-k` deselects (TD70; test_definition_7.md: 7.4.4). Step 78 tests this with a pytest session.
   7. The decorator adds `test_c`, the class-scoped fixture `xdittest_configuration`, the function-scoped fixture
      `xdittest_case` and the hook `pytest_generate_tests()` to the class, and it returns the same class
      (test_definition_1.md: 1.5; TD10, TD40). The argument lists of these members
      follow E62.1 and E62.2. The members are the same for every configuration (test_definition_1.md: 1.6; HL30).
   8. `pytest_generate_tests()` (test_definition_1.md: 1.5.4, 1.9.2 and test_definition_7.md: 7.4.3):
      1. it raises an error if `metafunc.module.__name__` differs from `metafunc.cls.__module__`, or if
         `metafunc.definition.parent.name` differs from `metafunc.cls.__name__`;
      2. it gives `test_c` one case for each key of `components`, in the order of the keys (test_definition_2_2.md: 2.2.4), with the
         ID `tstcase_id(<configuration name>, <case identifier>)` (PI50, PI60.1, CP150), in the form that E62.1
         defines;
      3. it does not parametrize the other test functions of the class.
   9. Imports. The decorator runs during collection: it builds no model, does not import the xDiT runtime and starts
      no GPU work (test_definition_1.md: 1.8). The decorator module, and the modules
      that it imports at module level, import no torch and no xfuser. The decorator attaches the fixtures and `test_c`
      without an import of torch at collection time, for example with functions that import the runtime modules
      inside their bodies ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 11). Steps 76 and 77 give
      the runtime code of the bodies, and Step 77 completes the wiring. Until Step 77, the tests of this step stop at
      collection or call the decorator and the hook directly.
   10. This step adds no module-level function whose name pytest reads as a test or as a hook to the decorator
       module. Reason: if the name of a module of the package matches `python_files`, pytest collects its
       module-level `test_*` functions and `Test*` classes, and its `pytest_*` functions act as hooks of that module
       ([pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md) fact 3 and consequence 2;
       E01.3).
   11. `harness/__init__.py` exports `configuration`, `Tolerance`, `Deadlines` and `Reference`, the public names
       that [test_definition_2_1.md](../test_definition_2_1.md): 2.1, test_definition_2_2.md: 2.2, [test_definition_4.md](../test_definition_4.md): 4, [test_definition_5_1.md](../test_definition_5_1.md): 5.1 and [test_definition_6.md](../test_definition_6.md): 6 use, with a module
       `__getattr__` (PEP 562). It imports no harness module, no torch, no xfuser and no pytest at module level
       (test_definition_1.md: 1.3; [instance_a.md](../instance_a.md) sections 2.3.3 and
       2.3.4). The module `__getattr__` raises `AttributeError` for every other name, because pytest reads names
       such as `__test__` and `pytest_plugins` of the package through it
       ([pytest-package-local-session.md](../_facts/pytest-package-local-session.md), fact 7). No module of the
       package has the name of an exported name (test_definition_1.md: 1.3.6).
   12. Not in this step: the check for an added parametrization of `test_c` (the harness has none,
       test_definition_1.md: 1.6.1); the reset of the registry in `pytest_configure`
       and the session fixture (Step 74); the configuration fixture (Step 76); the case fixture and `test_c`
       (Step 77); the errors of the flags, which the launcher finds (test_definition_1.md: 1.9.6).
7. **Estimated production code lines.** About 150-170. The parts: the class rules (about 20), the ordered calls of
   the checks of Steps 06, 08 and 63 with the chained messages (about 50), the registry with its two checks and the
   reset (about 20), the four members with their deferred imports (about 25), `pytest_generate_tests()` (about 20),
   and the lazy exports (about 15).
8. **Required tests.** Each test empties the registry itself before it uses the decorator.
   1. Each error of test_definition_1.md: 1.9.1, and the order of two errors of different
      items: wrong parameter types; an object that is not a class; a class name without `Test`; a base class other than
      `object`; each forbidden member name; a class in a function and a class in a class; an error of the merged xDiT
      settings (for example no `model`), which arrives with the module, the class and the rule and with the chained
      cause; errors of the parameters of B, of the tolerances, of the deadlines and of the flags; a missing `name`
      (`ValueError`) and a `name` that is not a `str` (`TypeError`) at test_definition_1.md: 1.9.1.3; a configuration name that breaks
      TD80 (a chained `ValueError` at test_definition_1.md: 1.9.1.5); a path that breaks the syntax and the call number 0 on the last
      element; a metrics basename longer than 255 bytes; the same configuration name in two classes, with both classes
      and both modules in the message; the same module and qualified name two times.
   2. A configuration whose check fails is not in the registry: the same name is free for a later valid class.
   3. The permitted members stay permitted: helper methods, class attributes, other test functions, fixtures and
      `pytestmark` (test_definition_1.md: 1.4.3).
   4. `pytest_generate_tests()`, with a stand-in for `metafunc`: a class that another module imports is an error; a
      class under a second name (`TestB = TestA`) is an error; another test function of the class gets no
      parametrization; the IDs of `test_c` are equal to `tstcase_id()` and follow the order of `components`, also
      for a path with characters other than ASCII. Steps 77 and 78 hold these checks in a pytest session.
   5. Imports, each in a separate interpreter process: `import harness` loads no `harness.*` module, no torch, no
      xfuser and no pytest; the access to `harness.configuration`, `harness.Tolerance`, `harness.Deadlines` and
      `harness.Reference` loads no torch and no xfuser; the definition of a decorated class loads no torch and no
      xfuser (test_definition_1.md: 1.3, 1.8). The tests of the earlier steps that
      import a module of `harness` in a separate interpreter, for example those of Steps 02 and 14, still pass with
      the lazy exports.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_configuration_decorator.py`, with the working directory and the
      options that Step 01 records. Also run `python -m pytest --collect-only` on the directory `tests/component` as
      Step 01 records it, and check that pytest collects no test from a module of `harness/`.
   2. Checklist:
      1. the order of the checks agrees with test_definition_1.md: 1.9.1, with E01.7
         and with the answer to Q64.1;
      2. each message names the module, the class and the rule, and a wrapped error keeps its cause;
      3. the argument lists of the members and the parametrization agree with the locations that Step 62 records for
         E62.1 and E62.2;
      4. the registry holds only valid configurations, and no test depends on the order of the tests;
      5. `harness/__init__.py` passes the import checks of item 8.5, and the import checks of the earlier steps
         still pass.
