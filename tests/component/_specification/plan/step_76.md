# Step 76: Configuration fixture

Plan rules: [plan.md](../plan.md). Stage overview: [stage_7_pytest_integration.md](stage_7_pytest_integration.md).

1. **Type and goal.** `code`. Implement the runtime code of the class-scoped fixture `xdittest_configuration`: the
   check of a second start (TD70 ([requirements_TD.md](../requirements_TD.md))), the selected cases (TD110), and for a fresh run the configuration directory
   (PI60.3 ([requirements_PI.md](../requirements_PI.md))), the xDiT settings of A and of B, the launcher of A, the decision of TD115, the launcher of B, and the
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
   1. Requirements: HL110 ([requirements_HL.md](../requirements_HL.md)), HL120, HL130, HL160, TD40, TD50, TD70, TD85, TD90,
      TD110, TD115, TD140, IB10.6 ([requirements_IB.md](../requirements_IB.md)), PI10, PI60.3, PM10 ([requirements_PM.md](../requirements_PM.md)), FD20 ([requirements_FD.md](../requirements_FD.md));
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
