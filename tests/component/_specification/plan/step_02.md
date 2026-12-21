# Step 02: Package skeleton, `conftest.py`, and the names of Appendix A

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Create the package `harness` with an `__init__.py` that imports nothing, the helper
   that puts the package into `PYTHONPATH`, the `conftest.py` of `tests/component`, the session files of the tests
   of the harness, the `pytest.ini` of the prototype, and the module with the names, the encodings and the path
   helpers of [requirements_appendix_a.md](../requirements_appendix_a.md). After this step, a test of the harness
   can import `harness`.
2. **Prerequisites.** Step 01: E01.1, E01.2, E01.3 and E01.5 are defined.
3. **Target files.**
   1. `xDiT/tests/component/harness/__init__.py` (mandated: [test_definition.md](../test_definition.md), section
      1.3).
   2. `xDiT/tests/component/conftest.py` (mandated: [test_definition.md](../test_definition.md), section 1.3.1).
   3. `xDiT/tests/component/harness/pythonpath.py` (mandated: [test_definition.md](../test_definition.md), section
      1.3.2).
   4. `xDiT/tests/component/harness/conftest.py` and `xDiT/tests/component/harness/pytest.ini` (mandated:
      [harness_tests.md](../harness_tests.md), sections 3.1 and 3.2).
   5. `xDiT/tests/component/_prototypes/pytest_integration/pytest.ini`, and the line "No `pytest.ini`" of
      [README.md](../../_prototypes/pytest_integration/README.md), section 2.6.4 (mandated:
      [prototype_changes_new.md](../prototype_changes_new.md), item 2).
   6. `xDiT/tests/component/harness/names.py` (suggested).
   7. `xDiT/tests/component/harness/harness_tests/cpu/test_names.py` (suggested).
   8. `xDiT/tests/component/harness/harness_tests/cpu/test_package.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements_appendix_a.md](../requirements_appendix_a.md);
      TD75 ([requirements_TD.md](../requirements_TD.md)), TD80, RL10 ([requirements_RL.md](../requirements_RL.md)), PI20.2.2 ([requirements_PI.md](../requirements_PI.md)), PI50, FD10 ([requirements_FD.md](../requirements_FD.md)), FD20, FD40.
   2. Up-to-date specification: [test_definition.md](../test_definition.md), sections 1.2, 1.3 and 7.3;
      [component_paths.md](../component_paths.md), section 8; [instance_a.md](../instance_a.md), sections 2.3.3
      and 2.3.4; [harness_tests.md](../harness_tests.md), sections 2 and 3;
      [prototype_changes_new.md](../prototype_changes_new.md), items 1, 2 and 4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 9.5;
      `pytest_integration.md`: 11).
   4. Facts: [pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md),
      [pytest-conftest-scope.md](../_facts/pytest-conftest-scope.md),
      [pytest-package-local-session.md](../_facts/pytest-package-local-session.md),
      [pythonpath-child-processes.md](../_facts/pythonpath-child-processes.md),
      [pythonpath-order-and-isolated.md](../_facts/pythonpath-order-and-isolated.md),
      [pytest-addopts-ini-overrides.md](../_facts/pytest-addopts-ini-overrides.md).
   5. Step 01.6: the definitions of E01.1, E01.2, E01.3 and E01.5.
   6. Design basis: [pytest_integration.md](../pytest_integration.md), sections 1.3 and 1.5.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `harness/__init__.py` imports no harness module, no torch, no xfuser and no pytest at module level
      ([test_definition.md](../test_definition.md), section 1.3; [instance_a.md](../instance_a.md), section
      2.3.3). In this step it exports no public name. Step 64 adds the lazy exports (PEP 562).
   2. `xDiT/tests/component/conftest.py` first imports `harness.pythonpath` and calls
      `inject_self_to_pythonpath()` at module level. Then it sets `collect_ignore = ["harness", "_prototypes"]`
      ([test_definition.md](../test_definition.md), section 1.3.1). It defines no fixture, no option and no hook:
      Step 74 adds the plugin part.
   3. `harness/pythonpath.py` follows [test_definition.md](../test_definition.md), section 1.3.2: it imports only
      `os`, and `inject_self_to_pythonpath() -> str` changes only `os.environ`.
   4. `harness/conftest.py` and `harness/pytest.ini` hold the content of [harness_tests.md](../harness_tests.md),
      sections 3.1 and 3.2, and nothing else.
   5. `_prototypes/pytest_integration/pytest.ini` holds only the line `[pytest]`, and the README line changes to
      match ([prototype_changes_new.md](../prototype_changes_new.md), item 2).
   6. `harness/names.py` holds the code of [requirements_appendix_a.md](../requirements_appendix_a.md) with the
      same behavior: `NAME_MAX`, `CONFIG_NAME_MAX`, `_Codec`, `path_id_to_file_part()`,
      `path_id_from_file_part()`, `check_basename_length()`, `check_config_name()`, `TEST_ID_SEP`,
      `tstcase_id()`, `parse_tstcase_id()`, `INSTANCES`, `check_roots()`, `config_dir()`, `rank_log_name()`,
      `parse_rank_log_name()`, `data_file_name()`, `parse_data_file_name()`, `metrics_file_path()` and
      `parse_metrics_file_path()`.
   7. The name `tstcase_id` stays as Appendix A writes it. Appendix A distorts the name so that pytest does not
      detect the function as a test function.
   8. Both codecs keep the guarantees of `_Codec` in Appendix A: `decode(encode(x)) == x` for every non-empty
      `str`, and `decode()` raises `ValueError` for every string that `encode()` cannot produce. The file codec
      follows FD40, and the test ID codec follows PI50.
   9. `harness/names.py` imports only `os`, `re` and `string`, as Appendix A does.
   10. The module names follow [test_definition.md](../test_definition.md), sections 1.3.5.2 and 1.3.6.
   11. This step does not implement the fixtures, the options and the hooks of pytest (Step 74), and it does not
      implement the lazy exports of `harness/__init__.py` (Step 64).
7. **Estimated production code lines.** About 155: about 120 for the code of Appendix A, about 15 for
   `harness/pythonpath.py`, at most 5 for `conftest.py`, and about 15 for `harness/conftest.py`. The two
   `pytest.ini` files are configuration, not code.
8. **Required tests.**
   1. Round trips and rejections of `path_id_to_file_part()` / `path_id_from_file_part()` and of `tstcase_id()` /
      `parse_tstcase_id()`: ASCII paths, paths with other characters (also CJK), a first `.` or `-`, wrong
      escapes, and the empty string. An ASCII path that follows CP30 ([requirements_CP.md](../requirements_CP.md)) and CP50 does not change in a test case ID
      (PI50.1).
   2. `check_config_name()`: valid names, the limit of 200 characters, the empty name, `.`, `..`, a first `.` or
      `-`, a character that is not ASCII, and a value that is not a `str`.
   3. `check_basename_length()` and `metrics_file_path()` at the limit of 255 bytes, with ASCII names and with CJK
      names ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9.5).
   4. `check_roots()`: equal paths, one path inside the other, symlinks, and separate directories (FD10).
   5. `rank_log_name()` / `parse_rank_log_name()` and `data_file_name()` / `parse_data_file_name()`: a call part
      that contains `_`, wrong ranks (`bool`, negative, leading zeros), and a wrong content identifier.
   6. In a child process that inherits `PYTHONPATH` from the test and has another working directory: after
      `import harness`, `sys.modules` has no `torch` module, no `xfuser` module, no `pytest` module and no
      submodule of `harness` ([test_definition.md](../test_definition.md), sections 1.3 and 1.3.3).
   7. `inject_self_to_pythonpath()`, with `PYTHONPATH` set by the test: unset and empty give the root alone, with no
      empty entry; the root as the first entry, also in a form that `os.path.normpath` makes equal, changes
      nothing; the root as a later entry, a relative entry and another first entry give the root first and the
      old value unchanged after it; a second call changes nothing; the return value is the root; `sys.path` does
      not change ([test_definition.md](../test_definition.md), section 1.3.2).
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `python -m pytest cpu/test_names.py cpu/test_package.py` ([harness_tests.md](../harness_tests.md), section
      3.3).
   2. Command, started in `xDiT/tests/component/`: `python -m pytest --collect-only -q`. The output names no node
      below `_prototypes/` and no node below `harness/` ([test_definition.md](../test_definition.md), section
      1.3.5). No component test exists at this step, so pytest collects no test and exits with code 5; this exit
      code is expected.
   3. Command, started in `xDiT/tests/component/_prototypes/pytest_integration/`: `python -m pytest`. All 38 tests
      of the prototype pass ([prototype_changes_new.md](../prototype_changes_new.md), item 2).
   4. Checklist:
      1. the behavior of `harness/names.py` is the behavior of Appendix A;
      2. `harness/names.py`, `harness/pythonpath.py` and `harness/__init__.py` import no torch, no xfuser and no
         pytest;
      3. the two `conftest.py` files and the two `pytest.ini` files hold only the content of items 6.2, 6.4 and
         6.5;
      4. the file and module names agree with [harness_tests.md](../harness_tests.md), section 2, and
         [test_definition.md](../test_definition.md), sections 1.3.5.2 and 1.3.6.
