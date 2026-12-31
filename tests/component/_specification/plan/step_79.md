# Step 79: `pytester` fault scenarios

Plan rules: [plan.md](../plan.md). Stage overview: [stage_7_pytest_integration.md](stage_7_pytest_integration.md).

1. **Type and goal.** `test`. Test, in full sessions, that a fault on one rank gives the correct pytest outcome to
   every case of the configuration (HL140 ([requirements_HL.md](../requirements_HL.md))), with the warnings of PM80 ([requirements_PM.md](../requirements_PM.md)), PM85, PM90 and PM95 and the errors of TD140 ([requirements_TD.md](../requirements_TD.md)) and
   TD115.
2. **Prerequisites.** Step 47 (the fault injection of the fake runner), Step 58, Step 77, Step 78 (the form of the
   tests and the shared support code). Step 01 (gate, passed: E01.1, E01.2), Step 17 (gate, passed: E17.8), Step 46
   (gate, passed: E46.1, E46.2, E46.4, E46.5; E46.3 only if its location gives this step a part of the status
   permutations), Step 52 (gate, passed: E52.4, E52.6), Step 62 (gate, passed: E62.7, E62.8, E62.10) and Step 65
   (gate, passed: E65.1). Step 73 has no question for this step.
3. **Target files.**
   1. `<harness tests>/test_pytest_faults.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: UC2 ([requirements_UC.md](../requirements_UC.md)), UC10, HL50, HL60, HL130, HL140, HLS17 ([requirements_HLS.md](../requirements_HLS.md)), IA50 ([requirements_IA.md](../requirements_IA.md)), IA60,
      IA80, TD100, TD115, TD120, TD140, TD200, RL125 ([requirements_RL.md](../requirements_RL.md)), FD30.5 ([requirements_FD.md](../requirements_FD.md)), FD30.6, PM10, PM20, PM40, PM50, PM70, PM80, PM85, PM90, PM95, IB35 ([requirements_IB.md](../requirements_IB.md)).
   2. Up-to-date specification: [test_definition_6.md](../test_definition_6.md): 6 and [test_definition_8.md](../test_definition_8.md): 8;
      [instance_a_2_2.md](../instance_a_2_2.md): 2.2.6, [instance_a_9.md](../instance_a_9.md): 9.
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 2, 15-16, 20, 21.6, 24.1; [su_statuses.md](../../su_statuses.md): 2, 9-11; [su_pytest_integration.md](../../su_pytest_integration.md): 9-10, 12; [su_processes.md](../../su_processes.md): 17, 22.
      The test list of E46.2, at the location that Step 46 records.
   4. Other: none. The testing skill does not apply ([index.md](../index.md): 1.4).
   5. Design basis: [prototype_changes.md](../prototype_changes.md) sections 1.3 and 2.1.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Form of the tests.** As [step_78.md](step_78.md): 6.1, with the fault injection of Step 47 (E46.1). Each configuration of
      a scenario has more than one case, and the test asserts the outcome of every case of the configuration
      (HL140). E46.1 gives the control of the faults, also how a test selects the "random rank" and how a failed test
      runs again with the same rank.
   2. **Source of the list.** The list of E46.2 is authoritative for the `pytester` tests that it names. item: 6.4-6.10, 6.15
      are the scenarios that the requirements and [spec_update.md](../../spec_update.md) state. HL140 names the
      events (a failed fidelity check, a crash, a hang) and not each phase; the step does not test every phase and
      not every combination. The permutations of the statuses belong to Step 68.
   3. **Expected outcomes.** Each test states the expected outcome of each case by hand, from PM10-PM50 and HLS17.
      It does not call the outcome resolver of Step 67 to get the expected value. Reason: a test must not repeat
      implementation logic. A case without a failed call
      keeps its outcome (HL50).
   4. **Failed fidelity check on one rank** (IA50, IA60, PM40.4, PM50, PM80, UC10;
      su_harness_tests_new_file.md: 24.1):
      1. in A, without the flag of A: the case fails;
      2. in A, with the flag of A set: the failed check does not fail the case, and the case fixture issues the
         warning of PM80 with the call identifier, the ranks and the instance;
      3. in B: the flag of B decides, and without a flag of B the flag of A applies
         (test_definition_8.md: 8.3).
   5. **Exception in a replay on one rank** (su_harness_tests_new_file.md: 24.1): the case fails, also when the flag of the instance is set (IA50).
   6. **Crash of one rank** (IA80, TD120):
      1. in A before the first DUMPED record: B does not start (TD115), and every case gets the outcome error (PM20);
      2. in phase=replay of B: each case gets the outcome that PM20, PM40 and PM50 give for its records;
      3. in both scenarios, each case gets the warning of PM85 for the instance that crashed.
   7. **Hang of one rank**, also a hang inside a replay
      (su_harness_tests_new_file.md: 24.1), with short deadlines in
      `harness.Deadlines` of the configuration (test_definition_6.md: 6; TD100): the
      launcher kills the instance, the records have HANGED, the outcomes follow as in item: 6.6, and each case gets
      the warning of PM85. E52.4 and E52.6 decide how long such a test runs.
   8. **Crash and hang in phase=cleanup** (RL125; su_harness_tests_new_file.md: 15; su_statuses.md: 9): each case of the configuration gets the warning of PM85
      and no outcome from the crash, so a case that passes without the fault still passes.
   9. **Warnings in a rerun and with failed cases** (su_harness_tests_new_file.md: 20; su_statuses.md: 10): after a scenario of item: 6.6, 6.7 or 6.8, a session with
      `--xdit_allow_rerun` gives the warning of PM85 again, for cases that fail and for cases that are skipped. After item: 6.8,
      this session must be a rerun, so one case fails its tolerances in the first session. If all cases had a pass
      record, [requirements_PI.md](../requirements_PI.md): PI60.2.2 would select a fresh run.
   10. **Warnings of a call** (PM90, FD30.6; su_harness_tests_new_file.md: 21.6; su_statuses.md: 11): a call with a text in a `warnings=` field gives one pytest warning with the call
       identifier, the instance, the ranks and the text. The warning text comes from a call of the fake runner
       whose inputs share memory as FD30.5 describes, if the fake runner of Step 47 has such a call. Otherwise the
       test uses prepared rank logs in a rerun session.
   11. **Failed launcher** (TD140, PM10.1): with a condition that makes the launcher exit with a nonzero code,
       for example `PET_MAX_RESTARTS=1` in the environment
       (su_processes.md: 17), every case of the configuration gets the outcome
       error, and the message has the reason of the launcher
       (su_pytest_integration.md: 10). E62.10 gives the details.
   12. **Unsupported instance** (TD200, TD120.1): with `profile: true` in `args`, every case gets the outcome error
       through PM20, not skipped (su_statuses.md: 2), and B does not start
       (TD115).
   13. After each scenario, no process of the instance is alive (HL130).
   14. Not in this step: the records of single ranks in these scenarios (Steps 48 and 49); the launcher in these
       scenarios (Steps 59 and 60); every permutation of logged statuses (HL140, Step 68), unless the location of
       E46.3 (Step 46) puts a part of them into a pytest session and gives that part to this step.
   15. **Audit issues outside of the captured calls** (PM95, IB35.5): a fresh run without a fault gives no warning of PM95. Then the test inserts the record `audit_issues=` ([files_new_2.md](../files_new_2.md): 2.5) with `since_start` and `duration_excluded` into the log of one rank of B, directly before the record `phase=after_run`, where a rank writes it, and starts a session with `--xdit_allow_rerun`. This session must be a rerun, because a fresh run deletes the prepared log. Thus one case fails its tolerances in the first session: if all cases had a pass record, PI60.2.2 would select a fresh run. Each case of the configuration gets one warning with the instance, the rank and the text of the record, and keeps the outcome that it has without the record: failed for this case, and for each other case skipped, or passed if `--xdit_no_cache_passed` is set in both sessions. Reason for the prepared record: the fault injection of Step 47 acts in the fake runner and not in the code of the audit.
7. **Estimated production code lines.** 0. The step is test code, about 350-500 lines.
8. **Required tests.** The tests of item: 6.4-6.13, 6.15.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_pytest_faults.py`, with the working directory and the options
      that Step 01 records.
   2. Checklist:
      1. each scenario asserts the outcome of every case of its configuration, and the rank with the fault follows
         E46.1;
      2. no test gets its expected outcome from the outcome resolver;
      3. the message of PM80 is compared word for word, and the messages of PM85, PM90 and PM95 have the parts that the
         requirements name;
      4. each `pytester` fault test of the list of E46.2 has a test;
      5. the tests run on CPU, use only temporary directories, carry the marker that E01.2.1.6 gives, follow
         the selection of E46.5, and leave no process behind.
