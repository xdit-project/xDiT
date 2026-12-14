# Step 02: Package skeleton, `conftest.py`, and the names of Appendix A

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Create the package `harness` with an `__init__.py` that imports nothing, the
   `conftest.py` of `tests/component`, and the module with the names, the encodings and the path helpers of
   [requirements_appendix_a.md](../requirements_appendix_a.md). After this step, a test of the harness can import
   `harness`.
2. **Prerequisites.** Step 01: E01.1, E01.2, E01.3 and E01.5 are defined.
3. **Target files.**
   1. `xDiT/tests/component/harness/__init__.py` (mandated: [test_definition.md](../test_definition.md), section
      1.3).
   2. `xDiT/tests/component/conftest.py` (design basis: [pytest_integration.md](../pytest_integration.md),
      sections 1.3 and 1.5). If E01.1 defines an import mechanism that needs another file, the session of Step 01
      adds that file to this item.
   3. `xDiT/tests/component/harness/names.py` (suggested).
   4. `<harness tests>/test_names.py` (suggested; location from Step 01).
   5. `<harness tests>/test_package.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements_appendix_a.md](../requirements_appendix_a.md);
      [requirements.md](../requirements.md) (TD75, TD80, RL10, PI20.2.2, PI50, FD10, FD20, FD40).
   2. Up-to-date specification: [test_definition.md](../test_definition.md), sections 1.2, 1.3 and 7.3;
      [component_paths.md](../component_paths.md), section 8; [instance_a.md](../instance_a.md), sections 2.3.3
      and 2.3.4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 9.5;
      `pytest_integration.md`: 11).
   4. Facts: [pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md).
   5. Step 01.6: the definitions of E01.1, E01.2, E01.3 and E01.5.
   6. Design basis: [pytest_integration.md](../pytest_integration.md), sections 1.3 and 1.5.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `harness/__init__.py` imports no harness module, no torch, no xfuser and no pytest at module level
      ([test_definition.md](../test_definition.md), section 1.3; [instance_a.md](../instance_a.md), section
      2.3.3). In this step it exports no public name. Step 64 adds the lazy exports (PEP 562).
   2. `conftest.py` excludes `_prototypes` from the collection with `collect_ignore = ["_prototypes"]` (design
      basis: [pytest_integration.md](../pytest_integration.md), section 1.5), as E01.5 defines. It gives pytest
      the import mechanism that E01.1 defines. It defines no fixture, no option and no hook: Step 74 adds the
      plugin part.
   3. `harness/names.py` holds the code of [requirements_appendix_a.md](../requirements_appendix_a.md) with the
      same behavior: `NAME_MAX`, `CONFIG_NAME_MAX`, `_Codec`, `path_id_to_file_part()`,
      `path_id_from_file_part()`, `check_basename_length()`, `check_config_name()`, `TEST_ID_SEP`,
      `tstcase_id()`, `parse_tstcase_id()`, `INSTANCES`, `check_roots()`, `config_dir()`, `rank_log_name()`,
      `parse_rank_log_name()`, `data_file_name()`, `parse_data_file_name()`, `metrics_file_path()` and
      `parse_metrics_file_path()`.
   4. The name `tstcase_id` stays as Appendix A writes it. Appendix A distorts the name so that pytest does not
      detect the function as a test function.
   5. Both codecs keep the guarantees of `_Codec` in Appendix A: `decode(encode(x)) == x` for every non-empty
      `str`, and `decode()` raises `ValueError` for every string that `encode()` cannot produce. The file codec
      follows FD40, and the test ID codec follows PI50.
   6. `harness/names.py` imports only `os`, `re` and `string`, as Appendix A does.
   7. The module names follow E01.3.
   8. This step does not implement the fixtures, the options and the hooks of pytest (Step 74), and it does not
      implement the lazy exports of `harness/__init__.py` (Step 64).
7. **Estimated production code lines.** About 125: about 120 for the code of Appendix A, and at most 5 for
   `conftest.py`.
8. **Required tests.**
   1. Round trips and rejections of `path_id_to_file_part()` / `path_id_from_file_part()` and of `tstcase_id()` /
      `parse_tstcase_id()`: ASCII paths, paths with other characters (also CJK), a first `.` or `-`, wrong
      escapes, and the empty string. An ASCII path that follows CP30 and CP50 does not change in a test case ID
      (PI50.1).
   2. `check_config_name()`: valid names, the limit of 200 characters, the empty name, `.`, `..`, a first `.` or
      `-`, a character that is not ASCII, and a value that is not a `str`.
   3. `check_basename_length()` and `metrics_file_path()` at the limit of 255 bytes, with ASCII names and with CJK
      names ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9.5).
   4. `check_roots()`: equal paths, one path inside the other, symlinks, and separate directories (FD10).
   5. `rank_log_name()` / `parse_rank_log_name()` and `data_file_name()` / `parse_data_file_name()`: a call part
      that contains `_`, wrong ranks (`bool`, negative, leading zeros), and a wrong content identifier.
   6. In a fresh interpreter that gets the package as E01.1 defines: after `import harness`, `sys.modules` has no
      `torch` module, no `xfuser` module, no `pytest` module and no submodule of `harness`
      ([test_definition.md](../test_definition.md), section 1.3).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_names.py <harness tests>/test_package.py` (suggested paths;
      location from Step 01), started from the working directory and with the options that E01.1 defines.
   2. Command: `python -m pytest --collect-only -q` on the directory `xDiT/tests/component`, started as E01.1
      defines. The output names no node below `_prototypes/` and no node from a module of the package `harness`
      (E01.3). If the location of E01.2 puts the tests of the harness below `harness/`, the nodes of these tests
      are the only nodes below `harness/`.
   3. Checklist:
      1. the behavior of `harness/names.py` is the behavior of Appendix A;
      2. `harness/names.py` and `harness/__init__.py` import no torch, no xfuser and no pytest;
      3. `conftest.py` holds only the content of item 6.2;
      4. the file and module names agree with E01.2 and E01.3;
      5. the tests follow the testing skill ([SKILL.md](../../../../.github/skills/testing/SKILL.md)) where the
         specification does not differ ([index.md](../index.md), section 1.2).
