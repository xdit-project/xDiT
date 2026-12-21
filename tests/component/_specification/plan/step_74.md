# Step 74: Plugin, command-line options, hooks and the session fixture

Plan rules: [plan.md](../plan.md). Stage overview: [stage_7_pytest_integration.md](stage_7_pytest_integration.md).

1. **Type and goal.** `code`. Implement the harness plugin: the options of PI20 ([requirements_PI.md](../requirements_PI.md)), the reset of the TD70 ([requirements_TD.md](../requirements_TD.md)) registry in
   `pytest_configure`, and the session fixture that resolves the two root directories (FD10 ([requirements_FD.md](../requirements_FD.md))), selects the run mode
   (PI40, PI60.2) and, in a fresh run, deletes the directories of the configurations that have cases to run
   (PI60.2.3). Extend `tests/component/conftest.py` of Step 02 as E62.4 requires.
2. **Prerequisites.** Step 02 (`conftest.py`, the names of Appendix A), Step 37 (the reader of the rank logs and the
   record model), Step 64 (the function that empties the registry, the configuration classes), Step 66 (the
   aggregator). Step 01 (gate, passed: E01.1, E01.2, E01.3, E01.5), Step 36 (gate, passed: E36.3, E36.5), Step 62 (gate,
   passed: E62.2, E62.4, E62.5, E62.6, E62.7, E62.9) and Step 73 (gate: Q74.1, Q74.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/plugin.py` (suggested; E62.4 gives the mechanism and can give another module).
   2. `xDiT/tests/component/conftest.py` (mandated: [test_definition.md](../test_definition.md), section 1.3.1; design
      basis of the additions: [pytest_integration.md](../pytest_integration.md) sections 1.3 and 1.5). The file exists
      from Step 02 on; this step adds only what E62.4 requires and keeps `collect_ignore = ["harness", "_prototypes"]`
      ([test_definition.md](../test_definition.md), section 1.3.1).
   3. `<harness tests>/test_session_mode.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: UC7 ([requirements_UC.md](../requirements_UC.md)), HL15 ([requirements_HL.md](../requirements_HL.md)), HL120, TD70, TM60 ([requirements_TM.md](../requirements_TM.md)), PI10, PI20, PI30, PI40,
      PI50, PI60.2, FD10, FD20; [requirements_appendix_a.md](../requirements_appendix_a.md) (`check_roots()`,
      `parse_tstcase_id()`, `config_dir()`).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 7.4.1; [index.md](../index.md)
      sections 3.6.1 and 4.2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 2, 3 and 6; `files.md`: 1, 2,
      4 and 16).
   4. Design basis: [pytest_integration.md](../pytest_integration.md) sections 1.3-1.5;
      [prototype_changes.md](../prototype_changes.md) sections 2.12 and 2.13. These parts do not apply:
      1. `make_test` and the configuration and case fixtures in `conftest.py`
         ([pytest_integration.md](../pytest_integration.md) section 1.3;
         [prototype_changes.md](../prototype_changes.md) section 2.6.2): TD10 and TD40 make them members of the
         configuration class ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 1);
      2. the module names `test_*.py` of [pytest_integration.md](../pytest_integration.md) section 1.1:
         [test_definition.md](../test_definition.md) section 1.2 gives `test_c_<model>.py`;
      3. the lock and the marker file ([pytest_integration.md](../pytest_integration.md) sections 3.4 and 3.6;
         [prototype_changes.md](../prototype_changes.md) section 2.8): FD10 and PI60 apply
         ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 2; `files.md`: 1), and E62.9 holds the
         open decision about the marker file.
5. **Answers to single-step questions.**
   1. Q74.1: not answered (asked in Step 73).
   2. Q74.2: not answered (asked in Step 73).
6. **Scope and key invariants.**
   1. Options (PI20): the flags `--xdit_no_cache_passed` and `--xdit_allow_rerun`, which are not set by default, and
      the paths `--xdit_data_dir` (default `./_data`) and `--xdit_metrics_dir` (default `./_metrics`).
   2. `pytest_configure` empties the TD70 registry with the function of Step 64. Reason: the tests of the harness
      run pytest several times in one process, and a registry of the process would give false errors
      ([test_definition.md](../test_definition.md) section 7.4.1).
   3. pytest loads the plugin as E62.4 defines. The answer to Q74.1 gives the handling of the pytest version (PI50).
   4. The session fixture (its name and the way it exposes its data: E62.2):
      1. It resolves `--xdit_data_dir` and `--xdit_metrics_dir` to absolute paths, relative paths from
         `os.getcwd()`, with `check_roots()` of Appendix A. Equal roots and a root inside the other root are errors.
         Other fixtures and test functions get only the absolute paths (FD10, PI20.2).
      2. It gets the configuration name and the case identifier of each selected case from `session.items` (E62.5;
         PI60.2.2). This step implements the recognition of E62.5 one time; Steps 75 and 76 use it.
      3. It selects the run mode. Without `--xdit_allow_rerun`, the mode is always the fresh run (PI40, PI60.2.1).
         With the option, the rule of PI60.2.2 applies, with the definitions of E62.6. The fixture reads the rank
         logs only through the reader of Step 37 and the aggregator of Step 66
         ([spec_update.md](../../spec_update.md) `files.md`: 16): N of an instance is the `world_size` value in the
         log of rank 0, and a rank log that does not exist is a log without records (HL120).
      4. It exposes the run mode as E62.2 defines, so that other test code can use it (PI60.2).
      5. In a fresh run, after it selected the mode and before the first configuration fixture runs, it deletes the
         directory `config_dir(<data root>, <configuration name>)` of each configuration that has a case to run in
         the session, with all its content. It deletes no other directory: the directories of the configurations
         without a case to run stay (PI60.2.3). It deletes nothing in `--xdit_metrics_dir` (TM60; the rationale of
         FD10). E62.9 and the answer to Q74.2 give the other conditions of the deletion.
      6. In a rerun, it deletes nothing: PI60.2.3 gives the deletion only for a fresh run, and a rerun uses the
         files of an earlier fresh run (PI10.2).
   5. The harness does not track the selection of earlier runs and gives no warning for a rerun after a changed `-k`
      value or node ID (HL15). No code prevents parallel sessions on the same directories (FD10).
   6. Suggested structure: the rule of item 4.3 is a function of the option, of the selected pairs of configuration
      name and case identifier, and of the data of the rank logs. Reason: the tests of the rule then need no pytest
      session.
   7. Not in this step: the creation of the directories and the check of a second start (Step 76); the effect of
      `--xdit_no_cache_passed` (Step 72 gets the value); the outcomes of the cases (Steps 67 and 77).
7. **Estimated production code lines.** About 120.
8. **Required tests.**
   1. The options exist with the defaults of PI20.
   2. FD10: equal roots, the data root inside the metrics root, the metrics root inside the data root, and an overlap
      through a symbolic link are errors; relative paths resolve from `os.getcwd()`; the exposed paths are absolute.
   3. Run mode (PI40, PI60.2.1, PI60.2.2): without the option and with rank logs, a fresh run; with the option and
      without a rank log, a fresh run; with the option and `pass=true` records of all selected cases in all rank logs
      of A and B, a fresh run; with one selected case without the record, or with one rank without the record, a
      rerun; a case that is not selected does not count; each case that E62.6 defines (for example an instance B
      without rank logs, and a directory without the log of rank 0).
   4. Deletion (PI60.2.3): in a fresh run, the directory of each configuration with a selected case is gone with its
      content before the first configuration fixture runs; the directory of a configuration without a selected case
      stays; the content of `--xdit_metrics_dir` stays; a rerun deletes nothing; the cases of E62.9 and of Q74.2.
   5. Recognition (E62.5): another test function of a configuration class and a test of another module are not
      cases of the harness.
   6. Registry: two sessions in one process that import the same test module give no error of a duplicate name
      ([test_definition.md](../test_definition.md) section 7.4.1; `pytester` as E62.7 defines).
   7. The handling of the pytest version, as the answer to Q74.1 gives it.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_session_mode.py`, with the working directory and the options
      that Step 01 records.
   2. Checklist:
      1. the plugin loads as the location of E62.4 says, and the options work for each supported form of the command
         line;
      2. the deletion runs in the session fixture, before any configuration fixture, and never touches
         `--xdit_metrics_dir`;
      3. the step has no second reader of the rank logs and no second rule for N;
      4. `collect_ignore = ["harness", "_prototypes"]` is still in `conftest.py`;
      5. the plugin module does not match `python_files` (E01.3).
