# Stage 7: pytest integration

Master index: [plan.md](../plan.md). This file holds Steps 73-79. Step 73 is the gate for the single-step questions of
the stage; the shared entities of the stage are in Step 62
([stage_5_test_definition.md](stage_5_test_definition.md)). Steps 74-77 build the pytest part of the harness: the
plugin with the options and the session fixture, the console output and the case selection, the configuration
fixture that runs the launchers of A and B, and the case fixture with `test_c`. Steps 78 and 79 test the whole pytest
part with `pytester` and the fake runner on CPU. At the end of the stage, one pytest session runs A and B of each
selected configuration through the launcher with live output and gives each case its outcome from the rank logs.

## Step 73: Specification gate: single-step questions of the pytest integration

1. **Type and goal.** `gate`. The step contains no coding. It gets the answers to the single-step questions of Steps
   74-79.
2. **Prerequisites.** Step 62 (Q74.2 and Q76.2 build on E62.2, E62.9 and E62.10). The step needs no code step.
3. **Shared entities.** This step defines none. Steps 74-79 use these entities of other gate steps:
   1. Step 62: E62.1-E62.10;
   2. Step 01: E01.1, E01.2, E01.3, E01.5;
   3. Step 17: E17.8;
   4. Step 32: E32.1, E32.3, E32.5, E32.6;
   5. Step 36: E36.3, E36.5;
   6. Step 46: E46.1, E46.2, E46.3, E46.4, E46.5;
   7. Step 52: E52.1, E52.2, E52.3, E52.4, E52.6, E52.7;
   8. Step 65: E65.1, E65.3, E65.7, E65.8, E65.10.

   If the agent that runs this step finds a point that more than one step uses and that no location table covers, it
   shows the point to the user as an entity for Step 62 and stops (item 5.3).
4. **Single-step questions.**
   1. Step 74:
      1. **Q74.1.** What does the harness do about the pytest version: a check in the plugin (with which message and
         which minimum), a declared dependency, or only documentation (Step 84)? Evidence: PI50 says "The harness
         needs pytest 7.0 or later" and names no check. `console_writer()` uses the internal pytest function
         `CaptureManager.global_and_fixture_disabled()`, and the prototype ran only with pytest 9.0.3
         ([pytest_integration.md](../pytest_integration.md) section 6.2).
      2. **Q74.2.** What does the session fixture do when the path of a configuration directory in
         `--xdit_data_dir` exists and is a symbolic link or is not a directory? Evidence: PI60.2.3 says only "it
         deletes the directories ... with all their content". FD10 resolves the symbolic links of the two roots, not
         of their entries.
   2. Step 75: none.
   3. Step 76:
      1. **Q76.1.** What is the exact text of the header line before each launcher? Evidence: the design basis fixes
         only what the line names: the configuration name, the instance and the selected cases
         ([pytest_integration.md](../pytest_integration.md) section 3.7;
         [prototype_changes.md](../prototype_changes.md) section 2.10). The line of the prototype
         ([harness.py:99](../../_prototypes/pytest_integration/harness.py#L99-L99)) names the module, the script
         and the cases. No higher source speaks of the line.
      2. **Q76.2.** What are the exception type and the exact message of the check of a second start? Evidence: TD70
         and [test_definition.md](../test_definition.md) section 7.4.5 say only that the check "stops" the
         configuration. The design basis gives the content: the configuration started a second time in this session,
         because pytest ran its cases in two parts, for example with `--ff`
         ([pytest_integration.md](../pytest_integration.md) section 3.2). TD85 also names `--nf`, `pytest-xdist` and
         random-order plugins, and it names an added parametrization of the test function as one more cause.
   4. Step 77: none.
   5. Step 78: none.
   6. Step 79: none. E46.1 holds the open points of the fault injection, also the selection of the "random
      rank" of HL140 (E46.1.1.5).
5. **Procedure.**
   1. The agent that runs this step reads the location tables of the gate steps of item 3 and shows the user the
      entities of item 3 that have no location. This list does not block the step: each of Steps 74-79 waits only
      for the entities that its prerequisites name ([plan.md](../plan.md) section 3.3.5).
   2. The agent asks the user each question of item 4 and writes each answer into item 5 of the step that uses it.
   3. If an answer shows that more than one step uses it, the answer goes into the specification first
      ([plan.md](../plan.md) section 3.2.4): the agent shows the point to the user as an entity for Step 62, and the
      step that needs it is blocked until the specification defines it.
   4. Each edit of a plan document or of a specification document goes through the modification gate of the user
      ([plan.md](../plan.md) section 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | (none; the tables of the gate steps of item 3 apply) | |

7. **Pass criteria.** Item 5 of Steps 74 and 76 holds an answer for each question of item 4. Steps 75, 77, 78 and 79
   have no question, so they do not wait for this step.

## Step 74: Plugin, command-line options, hooks and the session fixture

1. **Type and goal.** `code`. Implement the harness plugin: the options of PI20, the reset of the TD70 registry in
   `pytest_configure`, and the session fixture that resolves the two root directories (FD10), selects the run mode
   (PI40, PI60.2) and, in a fresh run, deletes the directories of the configurations that have cases to run
   (PI60.2.3). Extend `tests/component/conftest.py` of Step 02 as E62.4 requires.
2. **Prerequisites.** Step 02 (`conftest.py`, the names of Appendix A), Step 37 (the reader of the rank logs and the
   record model), Step 64 (the function that empties the registry, the configuration classes), Step 66 (the
   aggregator). Step 01 (gate, passed: E01.1, E01.2, E01.3, E01.5), Step 36 (gate, passed: E36.3, E36.5), Step 62 (gate,
   passed: E62.2, E62.4, E62.5, E62.6, E62.7, E62.9) and Step 73 (gate: Q74.1, Q74.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/plugin.py` (suggested; E62.4 gives the mechanism and can give another module).
   2. `xDiT/tests/component/conftest.py` (design basis: [pytest_integration.md](../pytest_integration.md) sections
      1.3 and 1.5). The file exists from Step 02 on; this step adds only what E62.4 requires and keeps
      `collect_ignore = ["_prototypes"]`.
   3. `<harness tests>/test_session_mode.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) UC7, HL15, HL120, TD70, TM60, PI10, PI20, PI30, PI40,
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
      4. `collect_ignore = ["_prototypes"]` is still in `conftest.py`;
      5. the plugin module does not match `python_files` (E01.3).

## Step 75: Console writer and case selection (port of the prototype `harness.py`)

1. **Type and goal.** `code`. Port the console functions of the prototype
   [harness.py](../../_prototypes/pytest_integration/harness.py) with their tests: `console_writer()`,
   `_capture_suspended()`, `_console_size()` and `run_process()`. Adapt `selected_cases()` to configuration classes.
2. **Prerequisites.** Step 54 (`terminal.py` of the harness: `run_in_pty()`, the default size and the grace period),
   Step 74 (the recognition of the items of the harness). Step 01 (gate, passed: E01.1, E01.2, E01.5) and Step 62
   (gate, passed: E62.1, E62.5, E62.7). Step 73 has no question for this step.
3. **Target files.**
   1. `xDiT/tests/component/harness/console.py` (suggested).
   2. `<harness tests>/test_console_output.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) HL130, TD110, UC8.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) section 2.2.3 (the field `cases`).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`prototype_changes.md`: 5).
   4. Design basis: [pytest_integration.md](../pytest_integration.md) sections 3.3, 6 and 7.1;
      [prototype_changes.md](../prototype_changes.md) sections 1.1, 1.2, 2.2, 2.11, 2.13 and 3; the prototype
      [harness.py](../../_prototypes/pytest_integration/harness.py) and
      [test_harness_output.py](../../_prototypes/pytest_integration/harness_output_tests/test_harness_output.py).
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `console_writer(config)` ([harness.py:42-52](../../_prototypes/pytest_integration/harness.py#L42-L52)) returns
      a function that writes bytes to the console at once, past the output capture of pytest: it suspends the
      capture, flushes `sys.stdout` so that text that pytest wrote before comes first, writes the bytes to
      `sys.stdout.buffer` and flushes it. The harness keeps this function
      ([prototype_changes.md](../prototype_changes.md) section 1.2).
   2. `_capture_suspended()`
      ([harness.py:107-112](../../_prototypes/pytest_integration/harness.py#L107-L112)) uses the internal pytest
      function `CaptureManager.global_and_fixture_disabled()`. With `-p no:capture` there is no capture manager and
      nothing to suspend. The internal function is a limitation that stays
      ([prototype_changes.md](../prototype_changes.md) section 3.1;
      [pytest_integration.md](../pytest_integration.md) section 6.2).
   3. `_console_size(config)` ([harness.py:115-122](../../_prototypes/pytest_integration/harness.py#L115-L122)) reads
      the size of the console while the capture is off. If stdout is not a terminal, or the size has a zero, it
      returns the default size of `terminal.py`.
   4. `run_process()` ([harness.py:55-74](../../_prototypes/pytest_integration/harness.py#L55-L74)) runs a command
      through `run_in_pty()` of Step 54 with the console writer and the console size, and returns the exit status.
      It passes on the parameters of `run_in_pty()` that the prototype function passes on: the working directory and
      the grace period.
   5. `selected_cases()` ([harness.py:27-39](../../_prototypes/pytest_integration/harness.py#L27-L39);
      [prototype_changes.md](../prototype_changes.md) section 1.1), adapted:
      1. it returns the case identifiers of the selected cases of one configuration, from `request.session.items`.
         This is the final selection of pytest, after `-k`, `-m`, node IDs, `--deselect` and `--lf`
         ([pytest_integration.md](../pytest_integration.md) sections 3.3 and 7.1; TD110);
      2. it takes the cases of one configuration class, not of one module, and it uses the recognition of Step 74
         (E62.5);
      3. the result has no duplicates and follows the order of `components`
         ([instance_a.md](../instance_a.md) section 2.2.3).
   6. The port has no weaker guarantees for the visibility of the console output than the prototype (HL130;
      [spec_update.md](../../spec_update.md) `prototype_changes.md`: 5). The differences from the prototype are the
      imports from the package `harness`, the adaptation of item 5, and what E01.5 requires: the prototype module
      `harness.py` has the name of the package ([prototype_changes.md](../prototype_changes.md) section 2.13), and
      the prototype test puts the prototype directory on `sys.path`
      ([test_harness_output.py:14-21](../../_prototypes/pytest_integration/harness_output_tests/test_harness_output.py#L14-L21)).
   7. All ranks share one pseudo-terminal, so progress bars can mix their `\r` updates. This is a limitation that
      stays ([pytest_integration.md](../pytest_integration.md) section 6.3;
      [prototype_changes.md](../prototype_changes.md) section 3.2).
   8. Not in this step: `run_a()`, `run_b()` and `_run_mock()` of the prototype, which serve the mock processes and
      the shared result files ([prototype_changes.md](../prototype_changes.md) sections 2.2 and 2.11); the header
      line and the start of the launchers (Step 76); `terminal.py` (Steps 53 and 54).
7. **Estimated production code lines.** About 50.
8. **Required tests.**
   1. The port of the six tests of
      [test_harness_output.py](../../_prototypes/pytest_integration/harness_output_tests/test_harness_output.py):
      the stdout text, the stderr text and the terminal size of a program that a fixture runs reach the output of
      the session before the summary line, without a terminal for the default capture, `-s`, `--capture=sys`,
      `--capture=tee-sys` and `-p no:capture`, and in a terminal, where the program sees the size of the console of
      pytest. The inner sessions run in a separate process, as the tests of the prototype do, unless the location of
      E62.7 says otherwise.
   2. `selected_cases()`: a selection with `-k`, with a node ID and with `--deselect`; two configuration classes in
      one module (each gets only its own cases); another test function of the class is not a case; the order of
      `components`; no duplicates.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_console_output.py`, with the working directory and the options
      that Step 01 records.
   2. Checklist:
      1. a comparison with the prototype file shows only the differences of item 6.6;
      2. all six output tests of the prototype have a port, and none is weaker;
      3. no test and no module imports the prototype module `harness.py` (E01.5).

## Step 76: Configuration fixture

1. **Type and goal.** `code`. Implement the runtime code of the class-scoped fixture `xdittest_configuration`: the
   check of a second start (TD70), the selected cases (TD110), and for a fresh run the configuration directory
   (PI60.3), the xDiT settings of A and of B, the launcher of A, the decision of TD115, the launcher of B, and the
   reason of a failed launcher (TD140). The fixture returns its results to the case fixtures (TD40).
2. **Prerequisites.** Step 08 (layer 2, `expected_flags`, `expected_fields`), Step 33 (layer 3 of B), Step 37 (the
   reader), Step 58 (the launcher), Step 63, Step 64 (the decorator and the member `xdittest_configuration`), Step 66
   (the aggregator), Step 74 (the session fixture), Step 75 (the console functions and `selected_cases()`). For the
   tests: Step 22 (the fake runner), if the tests use the launcher of Step 58; such tests follow E17.8 (Step 17) for
   the master address and the master port, and E01.2.1.6 and E46.5 (Step 46) for the marker and the selection
   of the tests that start ranks. Step 01 (gate, passed: E01.1, E01.2), Step 32 (gate, passed: E32.1, E32.3,
   E32.5, E32.6), Step 36 (gate, passed: E36.3, E36.5), Step 52 (gate, passed: E52.1, E52.2, E52.3, E52.4, E52.7),
   Step 62 (gate, passed: E62.1, E62.2, E62.3, E62.5, E62.7, E62.9, E62.10), Step 65 (gate, passed: E65.7) and Step
   73 (gate: Q76.1, Q76.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/fixtures.py` (suggested).
   2. `<harness tests>/test_config_fixture.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) HL110, HL120, HL130, HL160, TD40, TD50, TD70, TD85, TD90,
      TD110, TD115, TD140, IB10.6, PI10, PI60.3, PM10, FD20;
      [requirements_appendix_a.md](../requirements_appendix_a.md) (`config_dir()`).
   2. Up-to-date specification: [index.md](../index.md) section 4.3; [test_definition.md](../test_definition.md)
      sections 1.5.2, 3.2, 6.3 and 7.4.5; [instance_a.md](../instance_a.md) sections 2.2.1, 2.2.3 and 2.2.6.3.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 1, 2, 5, 8 and 10;
      `processes.md`: 9.1, 12 and 22; `prototype_changes.md`: 1, 4 and 5; `statuses.md`: 5; `files.md`: 16).
   4. Design basis: [pytest_integration.md](../pytest_integration.md) sections 2.3, 2.4, 3.2, 3.3, 3.7 and 6.1;
      [prototype_changes.md](../prototype_changes.md) sections 1.3-1.5, 2.1, 2.3 and 2.10;
      [processes.md](../processes.md) sections 1.1-1.3 and 2. These parts do not apply:
      1. the indirect parameter with module scope and the rules for `make_test`
         ([pytest_integration.md](../pytest_integration.md) section 3.1;
         [prototype_changes.md](../prototype_changes.md) section 2.6): TD10 and TD40 apply
         ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 1; `prototype_changes.md`: 3), with the
         definition of E62.1;
      2. the lock, the marker file and the state ABOUT_TO_START that the fixture writes
         ([pytest_integration.md](../pytest_integration.md) sections 3.4-3.6;
         [prototype_changes.md](../prototype_changes.md) sections 2.2 and 2.8): PI60 and FD10 apply
         ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 2; `prototype_changes.md`: 2), with
         E62.9 for the marker file;
      3. "B only if the instance status of A is CLEAN" ([pytest_integration.md](../pytest_integration.md) section
         3.5.3; [prototype_changes.md](../prototype_changes.md) section 2.4): TD115 applies
         ([spec_update.md](../../spec_update.md) `prototype_changes.md`: 1; `statuses.md`: 5);
      4. the case IDs of [pytest_integration.md](../pytest_integration.md) section 2.2: PI50 applies
         ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 4).
5. **Answers to single-step questions.**
   1. Q76.1: not answered (asked in Step 73).
   2. Q76.2: not answered (asked in Step 73).
6. **Scope and key invariants.**
   1. Each configuration class has its own configuration fixture with class scope. The fixture gives its results to
      the case fixtures through its return value, not through `self` and not through class attributes (TD40;
      [test_definition.md](../test_definition.md) section 1.5.2). E62.3 defines the result object, and E65.7 says
      how it carries the aggregate of Step 66.
   2. **Second start** (TD70; [test_definition.md](../test_definition.md) section 7.4.5). The fixture keeps the names
      of the configurations that started (E62.2 says where). At its start, it raises an exception if its
      configuration is in the set. Every case of this second start then gets the outcome "error"
      ([pytest_integration.md](../pytest_integration.md) section 3.2). The answer to Q76.2 gives the exception and
      its message. The check is the only handling of `--ff`, `--nf`, `pytest-xdist` and random-order plugins, which
      are not supported (TD85).
   3. **Selected cases.** The fixture gets the selected cases of its configuration with `selected_cases()` of Step 75
      (TD110).
   4. **Rerun.** The fixture runs no launcher (PI10.2). PI60.3 gives the creation of the directories only for a
      fresh run.
   5. **Fresh run.** The steps, in this order:
      1. It creates `--xdit_data_dir`, if it does not exist, and the directory of its configuration in it (PI60.3;
         `config_dir()` of Appendix A). E62.9 says if it writes a marker file.
      2. It makes the xDiT settings of A from the merged xDiT settings and layer 2, with the code of Step 08
         ([test_definition.md](../test_definition.md) section 3.2; TD90), and the fields `expected_flags` and
         `expected_fields` in the same code ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 8;
         [instance_a.md](../instance_a.md) section 2.2.3).
      3. It writes the header line of A with the console writer of Step 75. The line names the configuration, the
         instance and the selected cases ([pytest_integration.md](../pytest_integration.md) section 3.7;
         [prototype_changes.md](../prototype_changes.md) section 2.10). The answer to Q76.1 gives the text.
      4. It runs the launcher of A through `run_process()` of Step 75, so through `run_in_pty()`: the output of the
         launcher and of the ranks goes live to the console in every capture mode, and no process of the run stays
         (HL130; [pytest_integration.md](../pytest_integration.md) section 6.1;
         [processes.md](../processes.md) sections 1.2 and 1.3). The input of the launcher holds the instance,
         `config_dir`, the xDiT settings of the instance, `expected_flags`, `expected_fields`, the selected cases,
         the deadlines, and in B the field `reference` ([spec_update.md](../../spec_update.md) `processes.md`: 12).
         The xDiT settings go to the launcher as strict JSON (`allow_nan=False`, HL160;
         [spec_update.md](../../spec_update.md) `processes.md`: 9.1). E52.1 gives the schema and the transport, E52.2
         the deadlines, E52.3 the code that stops the process tree of the instance, and E52.4 the grace period.
      5. The environment of the launcher is the environment of pytest: the launchers and the ranks inherit it
         (design basis: [processes.md](../processes.md) section 3.1). The fixture does not remove
         `XDITTEST_RUNNER_FACTORY` ([instance_a.md](../instance_a.md) section 2.2.6.3). E01.1 says how the launcher
         and the ranks import `harness`.
      6. A nonzero exit status of the launcher: the fixture takes the reason that the launcher printed to stderr
         (TD140; E52.7 gives the channel) for the message of the error of PM10.1
         ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 10; `processes.md`: 22). E62.10 says which
         fixture raises the error and if B still runs.
      7. **TD115.** The fixture reads the rank logs of A through the reader of Step 37 and the aggregator of
         Step 66. N of A is the `world_size` value in the log of rank 0 of A (HL120). If at least one call on any
         rank of A has the status DUMPED, the fixture runs B. Otherwise it does not. The instance status CLEAN of
         the design basis does not apply ([spec_update.md](../../spec_update.md) `prototype_changes.md`: 1; `statuses.md`: 5).
      8. For B, it makes the xDiT settings with layers 2 and 3 (Step 33;
         [test_definition.md](../test_definition.md) section 3.2), `expected_flags`, `expected_fields` and the field
         `reference` (E32.3). It gives the fields of `harness.Reference` to the builder of Step 33 in the form that
         E32.1.2.8 defines. It takes the deadlines of B from `reference.deadlines`
         ([test_definition.md](../test_definition.md) section 6.3), writes the header line of B, and runs the
         launcher of B as items 4-6 say. B gets the same selected cases as A (TD115, IB10.6; E32.6). E32.5 says
         where the harness checks that N of B is N of A.
   6. A and B of one configuration run one after another, and the configurations run one after another (TD110;
      [pytest_integration.md](../pytest_integration.md) section 2.3; [prototype_changes.md](../prototype_changes.md)
      section 1.5).
   7. Not in this step: the deadlines, the kill of the instance and the records that the launcher appends (Steps
      55-58); the lock and the state ABOUT_TO_START of the design basis, which do not exist
      ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 2); the mapping of the statuses to outcomes
      (Step 67); the case fixture and `test_c` (Step 77).
7. **Estimated production code lines.** About 130.
8. **Required tests.** The implementing agent selects how a test gets the result of a launcher: the launcher of Step
   58 with the fake runner of Step 22, or a stand-in program that writes rank logs. The path through the launcher
   and the fake runner in a full session is the scope of Steps 78 and 79.
   1. Second start: the second set-up of one configuration in one session raises the exception of Q76.2, and the
      first set-up does not; a later session in the same process starts the configuration again without an error, as
      E62.2 defines.
   2. Rerun: no launcher starts.
   3. Fresh run: the fixture creates `--xdit_data_dir` and the configuration directory before the launcher of A
      starts.
   4. The input of each launcher: the settings of A with layer 2 and of B with layers 2 and 3, `expected_flags`,
      `expected_fields`, the selected cases in the order of `components`, the deadlines of A and of B, and
      `reference` only in B. B gets the cases of A.
   5. TD115: B runs when at least one call on any rank of A has DUMPED, also when only one rank has it; B does not
      run when no call has DUMPED, for example after an instance-level UNSUPPORTED or a crash before the first call.
   6. A nonzero exit of the launcher of A, and of the launcher of B: the reason reaches the place that E62.10
      defines, and B runs or does not run as E62.10 defines.
   7. The header line comes before the output of each launcher, with the text of Q76.1, and it is visible with the
      default capture.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_config_fixture.py`, with the working directory and the options
      that Step 01 records.
   2. Checklist:
      1. the data of a configuration leaves the fixture only through its return value (TD40);
      2. the TD115 decision reads all ranks 0 to N-1 through the reader and the aggregator, with N from the log of
         rank 0;
      3. the launcher runs only through `run_in_pty()`, and no test leaves a process behind (HL130);
      4. the fixture has no copy of the layer code, of the flag builder or of the launcher input schema;
      5. the behavior after a nonzero exit agrees with the location of E62.10.

## Step 77: Case fixture and `test_c` wiring

1. **Type and goal.** `code`. Implement the runtime code of the function-scoped fixture `xdittest_case` and of
   `test_c`, and connect them, with the configuration fixture of Step 76, to the members that the decorator of Step 64
   adds to the class.
2. **Prerequisites.** Step 64, Step 66 (the aggregator), Step 67 (the outcome resolver with the messages and the
   warnings), Step 71 (the check runner), Step 72 (the pass caching), Step 74, Step 76. For the tests that use a
   fresh run: Step 22 (the fake runner), E17.8 (Step 17), and E01.2.1.6 and E46.5 (Step 46), as in Step 76. Step
   01 (gate, passed: E01.1, E01.2, E01.3), Step 62 (gate, passed: E62.1, E62.2, E62.3, E62.7, E62.8, E62.10) and Step 65
   (gate, passed: E65.1, E65.7, E65.8, E65.10). Step 73 has no question for this step.
3. **Target files.**
   1. `xDiT/tests/component/harness/fixtures.py` (suggested).
   2. `xDiT/tests/component/harness/<decorator module>.py` (suggested; the name is E01.3): the wiring of the
      members.
   3. `<harness tests>/test_case_fixture_wiring.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) HLS40, TD10, TD40, TD140, IA50, PI30, PI50, PI60.3, PM10,
      PM20, PM30, PM70, PM80, PM85, PM90.
   2. Up-to-date specification: [index.md](../index.md) sections 3.6.3, 3.6.4, 4.6 and 4.7;
      [test_definition.md](../test_definition.md) sections 1.5, 1.8 and 8.5; [instance_a.md](../instance_a.md)
      section 9.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 1, 9, 10, 11 and 12;
      `statuses.md`: 2 and 10; `checks.md`: 3).
   4. Design basis: [pytest_integration.md](../pytest_integration.md) sections 4 and 5;
      [prototype_changes.md](../prototype_changes.md) section 2.7. These parts do not apply:
      1. the outcomes of the outdated `statuses.md`, to which [pytest_integration.md](../pytest_integration.md)
         sections 4.2 and 4.3 refer: PM10, PM20 and PM30 apply
         ([spec_update.md](../../spec_update.md) `statuses.md`: 2);
      2. `record_property` ([pytest_integration.md](../pytest_integration.md) section 5.3): the decision is open
         ([spec_update.md](../../spec_update.md) `checks.md`: 7), and E65.10 holds it.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `xdittest_case` has function scope and runs before the test function of each selected case (TD40;
      [test_definition.md](../test_definition.md) section 1.5.3; [index.md](../index.md) section 3.6.3). It gets the
      result object of the configuration fixture (E62.3) and the case identifier (E62.1).
   2. The fixture has no outcome rule of its own. It uses the aggregator of Step 66 and the outcome resolver of Step
      67 for the statuses, the messages (PM70; E65.1) and the texts of the warnings, through the interfaces of
      E65.7. The resolver raises nothing and issues nothing; this step turns its result into the pytest error, the
      skip and the pytest warnings.
   3. **Warnings.** Whatever the outcome of the case is, also in a rerun, the fixture issues:
      1. one warning for each call and instance where the call has FIDELITY_FAILED on at least one rank of the
         instance and the fidelity check override flag of the instance is set, with the message of PM80 word for
         word (PM80, IA50; [test_definition.md](../test_definition.md) section 8.5);
      2. one warning for each instance of the configuration whose rank logs have the instance-level status CRASHED or
         HANGED (PM85; [spec_update.md](../../spec_update.md) `pytest_integration.md`: 9);
      3. one warning for each call, instance and warning text in the `warnings=` fields of the records of the call
         (PM90; [spec_update.md](../../spec_update.md) `pytest_integration.md`: 12).

      E62.8 gives the channel. The fixture issues the warnings before it skips the case or raises an exception.
      Reason: a skip and an exception end the fixture, and the warnings do not depend on the outcome.
   4. **Order of the rules** (PM10). The first rule that applies gives the outcome:
      1. a launcher exited with a nonzero code: error, with the reason of the launcher in the message (TD140;
         [spec_update.md](../../spec_update.md) `pytest_integration.md`: 10). E62.10 says which fixture raises it;
      2. PM30: in a rerun, when all ranks of the case have the record `case=<case_id> pass=true`, the fixture skips
         the case with the message "Passed in previous run" (PI30, PM30.2). PM30.1 does not occur in version 1;
      3. PM20: when no pair of ranks has DUMPED in A and REPLAYED in B for the case, the fixture raises an
         exception, which pytest shows as "error". The message lists every rank with its status and the other data
         of PM70 (HLS40). An instance-level problem thus shows as an error of each case (PM20), and an UNSUPPORTED
         case gets the outcome error, not skipped ([spec_update.md](../../spec_update.md) `statuses.md`: 2);
      4. otherwise the test function runs (PM40, PM50). This also applies when only some ranks have the pass record
         (PM30.2) or only some pairs of ranks have the data (PM20): the test function then fails.
   5. `test_c` calls the check runner of Step 71 with the data of the case, the run mode and the metrics root
      (E65.7). It has no check of its own ([index.md](../index.md) section 4.7). Its argument list is the one of
      E62.1. This step connects the pass caching of Step 72 at the place that E65.8 defines, with the value of
      `--xdit_no_cache_passed` (PI30).
   6. **Wiring.** The members that the decorator adds call this runtime code. The decorator module still imports no
      torch and no xfuser at module level: the bodies of the members import the runtime modules. The modules of the
      fixtures and of `test_c` can import pytest and torch at module level
      ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 11;
      [test_definition.md](../test_definition.md) section 1.8).
   7. The node ID of a case is `<module path>::<class name>::test_c[<test case ID>]`
      ([test_definition.md](../test_definition.md) section 1.5; PI50).
   8. Not in this step: the rules of PM10-PM50 and the texts of the messages (Step 67); the metrics and the checks
      (Steps 69-71); the pass records and the deletion of the data files (Step 72); `record_property`, which follows
      E65.10.
7. **Estimated production code lines.** About 100.
8. **Required tests.** The tests can use prepared rank logs and data files in a rerun session, which runs no
   launcher (PI10.2), or a fresh run with the fake runner of Step 22.
   1. One test for each rule of item 6.4: the error after a nonzero exit of a launcher with the reason in the
      message; the skip with the text "Passed in previous run" in a rerun; the error of PM20 with a message that
      names the ranks and their statuses; a case with data that reaches `test_c`. Where prepared rank logs make two
      rules apply, the earlier rule of PM10 gives the outcome.
   2. A case with the pass record on some ranks only is not skipped: the test function runs and the case fails
      (PM30.2, PI30).
   3. The warnings of PM80, PM85 and PM90 come for a case that ends as error, skipped, passed and failed, in a fresh
      run and in a rerun, with the channel of E62.8. For the error of PM10.1 and for a second start, the test
      expects what the location of E62.10 defines.
   4. A decorated class runs through the configuration fixture, the case fixture and `test_c` to the outcome passed:
      the metrics file of the case exists, and each rank log has the pass record, unless `--xdit_no_cache_passed` is
      set (PI30). Step 78 checks the records of the metrics file.
   5. The node IDs of the cases follow PI50.
   6. In a separate interpreter process, `python -m pytest --collect-only` on a test module with a decorated class
      loads no torch and no xfuser ([test_definition.md](../test_definition.md) section 1.8).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_case_fixture_wiring.py`, with the working directory and the
      options that Step 01 records. Also run the tests of Step 64 again.
   2. Checklist:
      1. the warnings come before the skip and before each exception of the fixture;
      2. the fixture and `test_c` hold no copy of a rule of PM10-PM50 and no message text of their own;
      3. the collection stays free of torch and xfuser;
      4. the argument lists agree with the locations of E62.1 and E62.2.

## Step 78: `pytester` workflow tests

1. **Type and goal.** `test`. Test the workflows of the pytest part in full sessions: the fresh run, the rerun, the
   pass caching, the selection of cases, the errors during collection and the second start. Each inner session runs
   configuration classes with the launcher and the fake runner on CPU.
2. **Prerequisites.** Step 22 (the fake runner), Step 47 (the content of the fake runner that E46.4 defines and
   that Step 22 does not hold), Step 58 (the launcher), Steps 74-77. Step 01 (gate, passed: E01.1, E01.2), Step 17
   (gate, passed: E17.8), Step 46 (gate, passed: E46.2, E46.4, E46.5; E46.3 only if its location gives this step a
   part of the status permutations), Step 62 (gate, passed: E62.4, E62.6, E62.7, E62.8) and Step 65 (gate, passed:
   E65.1, E65.3, E65.8, E65.10). Step 73 has no question for this step.
3. **Target files.**
   1. `<harness tests>/test_pytest_workflow.py` (suggested; location from Step 01).
   2. Support code that Steps 78 and 79 share, if there is any, at the place that E01.2 gives for the helpers of
      the tests (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) UC7, UC8, HL15, HL140, TD70, TD85, TD110, TM60, CP150,
      PI10, PI20, PI30, PI40, PI50, PI60, PM30.
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 1.9.4, 1.9.5, 5.1.4 and 7.4;
      [index.md](../index.md) section 4; [instance_a.md](../instance_a.md) section 2.2.6.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 5, 8, 9.5 and 16;
      `pytest_integration.md`: 3, 4, 5 and 6). The test list of E46.2, at the location that Step 46 records.
   4. Design basis: [pytest_integration.md](../pytest_integration.md) section 7.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Form of the tests.** Each test writes a test module with configuration classes and runs an inner pytest
      session as E62.7 defines. The configurations use the fake runner through `XDITTEST_RUNNER_FACTORY`, which HL20
      permits for the tests of the harness ([instance_a.md](../instance_a.md) section 2.2.6;
      [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 5). The tests run on CPU (HL140). An
      instance has at least 2 ranks. Reason: PI30 and PM30.2 state rules for "all ranks", and one rank cannot show
      them. The master address and the master port of the instances follow E17.8, and the content of the fake runner
      (the difference between the outputs of A and of B, the number of cases) follows E46.4.
   2. **Source of the list.** The list of E46.2 is authoritative for the `pytester` tests that it names. Items 3-7
      are the workflows that the requirements and [spec_update.md](../../spec_update.md) state. The step does not
      test combinations beyond them.
   3. **Fresh run** (UC7, PI10.1, PI30, TM60):
      1. a session without harness options runs A and B; the cases pass; each case has one record in its metrics
         file; each rank log of A and of B has `case=<case_id> pass=true`; the data files of the passed cases are
         deleted (the files that E65.8 names); the test reports its metric values as E65.10 defines (TM30);
      2. with `--xdit_no_cache_passed`, the rank logs get no pass record and the data files stay.
   4. **Rerun** (UC7, PI10.2, PI30, PI40, PI60.2, PM30.2):
      1. after a fresh run with one failed case and other passed cases, a session with `--xdit_allow_rerun` and a
         changed tolerance starts no launcher; it skips the passed cases with "Passed in previous run"; the test
         function of the failed case runs on the stored data and passes; the metrics file of that case has one more
         record. A tolerance of 0 gives a failed case, because it never passes
         ([test_definition.md](../test_definition.md) section 5.1.4);
      2. the next session with `--xdit_allow_rerun`, when all selected cases have the pass record in all rank logs,
         is a fresh run (PI60.2.2);
      3. after a fresh run with `--xdit_no_cache_passed`, a session with `--xdit_allow_rerun` runs the test
         functions in full on the stored data (PI30);
      4. a session without `--xdit_allow_rerun` is a fresh run in each of these states. It deletes the directories
         of the configurations with selected cases, keeps the directory of a configuration without a selected case,
         and keeps the metrics files (PI40, PI60.2.3, TM60).
   5. **Selection** (UC8, PI50, TD110, CP150):
      1. `-k` with a configuration name, and with a test case ID in brackets, which selects exactly one case (PI50);
      2. the node ID of one case whose path has brackets, and the node ID `<module path>::<class name>`, which
         selects all cases of one configuration (PI50). The design basis did not verify a node ID with nested
         brackets ([pytest_integration.md](../pytest_integration.md) section 7.3); this test does;
      3. a path with a character other than ASCII: `-k` selects it by its encoded form, and the raw text does not
         match (PI50; [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9.5;
         `pytest_integration.md`: 4);
      4. `--lf` after a failure ([pytest_integration.md](../pytest_integration.md) section 7.1);
      5. in each of these sessions, the rank logs have records only of the selected cases, and a configuration
         without a selected case starts no instance (TD110;
         [pytest_integration.md](../pytest_integration.md) section 3.3).
   6. **Errors during collection** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 8):
      1. an error of the decorator in one module: pytest runs no test of the session, and no launcher starts
         ([test_definition.md](../test_definition.md) sections 1.9.4 and 1.9.5; [index.md](../index.md) section 4.1);
      2. the same configuration name in two test modules is an error that names both classes and both modules, also
         when `-k` deselects one of them (TD70; [test_definition.md](../test_definition.md) sections 7.4.1 and 7.4.4);
      3. a configuration class that another test module imports, and a class under a second name, are errors of
         `pytest_generate_tests()` ([test_definition.md](../test_definition.md) sections 1.9.2 and 7.4.3).
   7. **Second start** (TD70, TD85): an order that runs the cases of one configuration in two parts, for example
      with `--ff` after a failure ([pytest_integration.md](../pytest_integration.md) section 7.4), gives the outcome
      error, with the message of Step 76, to the cases of the second part.
   8. The step has no test for a rerun after a changed selection: HL15 makes the user responsible for it.
   9. Not in this step: the fault scenarios (Step 79); the permutations of the statuses (Step 68), unless the
      location of E46.3 (Step 46) puts a part of them into a pytest session and gives that part to this step; the
      tests of the launcher (Steps 59 and 60); the tests of single functions of Steps 74-77, also the test of two
      sessions in one process (Step 74).
7. **Estimated production code lines.** 0. The step is test code, about 350-500 lines.
8. **Required tests.** The tests of items 6.3-6.7.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_pytest_workflow.py`, with the working directory and the options
      that Step 01 records.
   2. Checklist:
      1. each test names the requirement or the item of [spec_update.md](../../spec_update.md) that it tests, and
         each `pytester` test of the list of E46.2 that belongs to these workflows has a test;
      2. the tests assert the pytest outcomes and the files (rank logs, data files, metrics files), not internal
         calls;
      3. the tests run on CPU, use only temporary directories, and leave no process behind;
      4. the tests carry the marker that E01.2.1.6 gives, and they follow the selection of E46.5.

## Step 79: `pytester` fault scenarios

1. **Type and goal.** `test`. Test, in full sessions, that a fault on one rank gives the correct pytest outcome to
   every case of the configuration (HL140), with the warnings of PM80, PM85 and PM90 and the errors of TD140 and
   TD115.
2. **Prerequisites.** Step 47 (the fault injection of the fake runner), Step 58, Step 77, Step 78 (the form of the
   tests and the shared support code). Step 01 (gate, passed: E01.1, E01.2), Step 17 (gate, passed: E17.8), Step 46
   (gate, passed: E46.1, E46.2, E46.4, E46.5; E46.3 only if its location gives this step a part of the status
   permutations), Step 52 (gate, passed: E52.4, E52.6), Step 62 (gate, passed: E62.7, E62.8, E62.10) and Step 65
   (gate, passed: E65.1). Step 73 has no question for this step.
3. **Target files.**
   1. `<harness tests>/test_pytest_faults.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) UC2, UC10, HL50, HL60, HL130, HL140, HLS17, IA50, IA60,
      IA80, TD100, TD115, TD120, TD140, TD200, RL125, FD30.5, FD30.6, PM10, PM20, PM40, PM50, PM70, PM80, PM85, PM90.
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 6 and 8;
      [instance_a.md](../instance_a.md) sections 2.2.6 and 9.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 2, 15, 16, 20, 21.6
      and 24.1; `statuses.md`: 2, 9, 10 and 11; `pytest_integration.md`: 9, 10 and 12; `processes.md`: 17 and 22).
      The test list of E46.2, at the location that Step 46 records.
   4. Other: [SKILL.md](../../../../.github/skills/testing/SKILL.md) (no test repeats implementation logic).
   5. Design basis: [prototype_changes.md](../prototype_changes.md) sections 1.3 and 2.1.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Form of the tests.** As Step 78.6.1, with the fault injection of Step 47 (E46.1). Each configuration of
      a scenario has more than one case, and the test asserts the outcome of every case of the configuration
      (HL140). E46.1 gives the control of the faults, also how a test selects the "random rank" and how a failed test
      runs again with the same rank.
   2. **Source of the list.** The list of E46.2 is authoritative for the `pytester` tests that it names. Items 4-10
      are the scenarios that the requirements and [spec_update.md](../../spec_update.md) state. HL140 names the
      events (a failed fidelity check, a crash, a hang) and not each phase; the step does not test every phase and
      not every combination. The permutations of the statuses belong to Step 68.
   3. **Expected outcomes.** Each test states the expected outcome of each case by hand, from PM10-PM50 and HLS17.
      It does not call the outcome resolver of Step 67 to get the expected value. Reason: a test must not repeat
      implementation logic ([SKILL.md](../../../../.github/skills/testing/SKILL.md)). A case without a failed call
      keeps its outcome (HL50).
   4. **Failed fidelity check on one rank** (IA50, IA60, PM40.4, PM50, PM80, UC10;
      [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.1):
      1. in A, without the flag of A: the case fails;
      2. in A, with the flag of A set: the failed check does not fail the case, and the case fixture issues the
         warning of PM80 with the call identifier, the ranks and the instance;
      3. in B: the flag of B decides, and without a flag of B the flag of A applies
         ([test_definition.md](../test_definition.md) section 8.3).
   5. **Exception in a replay on one rank** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`:
      24.1): the case fails, also when the flag of the instance is set (IA50).
   6. **Crash of one rank** (IA80, TD120):
      1. in A before the first DUMPED record: B does not start (TD115), and every case gets the outcome error (PM20);
      2. in phase=replay of B: each case gets the outcome that PM20, PM40 and PM50 give for its records;
      3. in both scenarios, each case gets the warning of PM85 for the instance that crashed.
   7. **Hang of one rank**, also a hang inside a replay
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.1), with short deadlines in
      `harness.Deadlines` of the configuration ([test_definition.md](../test_definition.md) section 6; TD100): the
      launcher kills the instance, the records have HANGED, the outcomes follow as in item 6, and each case gets
      the warning of PM85. E52.4 and E52.6 decide how long such a test runs.
   8. **Crash and hang in phase=cleanup** (RL125; [spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 15; `statuses.md`: 9): each case of the configuration gets the warning of PM85
      and no outcome from the crash, so a case that passes without the fault still passes.
   9. **Warnings in a rerun and with failed cases** ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 20; `statuses.md`: 10): after a scenario of item 6, 7 or 8, a session with
      `--xdit_allow_rerun` gives the warning of PM85 again, for cases that fail and for cases that are skipped.
   10. **Warnings of a call** (PM90, FD30.6; [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`:
       21.6; `statuses.md`: 11): a call with a text in a `warnings=` field gives one pytest warning with the call
       identifier, the instance, the ranks and the text. The warning text comes from a call of the fake runner
       whose inputs share memory as FD30.5 describes, if the fake runner of Step 47 has such a call. Otherwise the
       test uses prepared rank logs in a rerun session.
   11. **Failed launcher** (TD140, PM10.1): with a condition that makes the launcher exit with a nonzero code,
       for example `PET_MAX_RESTARTS=1` in the environment
       ([spec_update.md](../../spec_update.md) `processes.md`: 17), every case of the configuration gets the outcome
       error, and the message has the reason of the launcher
       ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 10). E62.10 gives the details.
   12. **Unsupported instance** (TD200, TD120.1): with `profile: true` in `args`, every case gets the outcome error
       through PM20, not skipped ([spec_update.md](../../spec_update.md) `statuses.md`: 2), and B does not start
       (TD115).
   13. After each scenario, no process of the instance is alive (HL130).
   14. Not in this step: the records of single ranks in these scenarios (Steps 48 and 49); the launcher in these
       scenarios (Steps 59 and 60); every permutation of logged statuses (HL140, Step 68), unless the location of
       E46.3 (Step 46) puts a part of them into a pytest session and gives that part to this step.
7. **Estimated production code lines.** 0. The step is test code, about 350-500 lines.
8. **Required tests.** The tests of items 6.4-6.13.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_pytest_faults.py`, with the working directory and the options
      that Step 01 records.
   2. Checklist:
      1. each scenario asserts the outcome of every case of its configuration, and the rank with the fault follows
         E46.1;
      2. no test gets its expected outcome from the outcome resolver;
      3. the message of PM80 is compared word for word, and the messages of PM85 and PM90 have the parts that the
         requirements name;
      4. each `pytester` fault test of the list of E46.2 has a test;
      5. the tests run on CPU, use only temporary directories, carry the marker that E01.2.1.6 gives, follow
         the selection of E46.5, and leave no process behind.
