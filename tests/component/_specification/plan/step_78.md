# Step 78: `pytester` workflow tests

Plan rules: [plan.md](../plan.md). Stage overview: [stage_7_pytest_integration.md](stage_7_pytest_integration.md).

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
   1. Requirements: UC7 ([requirements_UC.md](../requirements_UC.md)), UC8, HL15 ([requirements_HL.md](../requirements_HL.md)), HL140, TD70 ([requirements_TD.md](../requirements_TD.md)), TD85, TD110, TM60 ([requirements_TM.md](../requirements_TM.md)), CP150 ([requirements_CP.md](../requirements_CP.md)),
      PI10 ([requirements_PI.md](../requirements_PI.md)), PI20, PI30, PI40, PI50, PI60, PM30 ([requirements_PM.md](../requirements_PM.md)).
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
