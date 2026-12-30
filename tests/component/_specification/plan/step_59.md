# Step 59: Launcher tests: crash, hang, deadline, barriers

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `test`. Test the launcher with the real torchrun, 2 `gloo` ranks on CPU and the fake runner:
   the rank logs after a crash, a hang and a missed deadline in each phase, and the effect of the barriers on the
   deadlines ([requirements_HL.md](../requirements_HL.md): HL140).
2. **Prerequisites.** Steps 01 (E01.2), 17 (E17.8), 28, 33, 39, 43, 46 (E46.1, E46.2, E46.4, E46.5), 47, 52
   (E52.1-E52.6, E52.8, E52.9), 58.
3. **Target files.**
   1. `<harness tests>/test_launcher_crash_hang.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL50, HL140, [requirements_HLS.md](../requirements_HLS.md): HLS16, HLS17, [requirements_IA.md](../requirements_IA.md): IA80, [requirements_RL.md](../requirements_RL.md): RL10, RL65, RL80, RL90,
      RL100, RL120, RL125, RL130, [requirements_TD.md](../requirements_TD.md): TD100-TD150.
   2. Up-to-date specification: [instance_a_2_1.md](../instance_a_2_1.md): 2.1.2, [instance_a_2_7.md](../instance_a_2_7.md): 2.7, [instance_a_2_8.md](../instance_a_2_8.md): 2.8, [instance_a_5_6.md](../instance_a_5_6.md): 5.6, [instance_a_6.md](../instance_a_6.md): 6, [instance_a_7.md](../instance_a_7.md): 7 (paragraph
      "Deadlines"), [instance_a_7_3.md](../instance_a_7_3.md): 7.3, [instance_a_8.md](../instance_a_8.md): 8, [processes_new.md](../processes_new.md): 3.
   3. Handover notes: [su_processes.md](../../su_processes.md): 10, 13-14, 20, 23, 25; [su_statuses.md](../../su_statuses.md): 9; [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 2-3, 14-16, 23, 24.1.
   4. The locations of E46.1, E46.2, E46.4 and E46.5 in the table of Step 46, of E52.1-E52.6, E52.8 and E52.9 in
      the table of Step 52, of E17.8 in the table of Step 17, and of E01.2 in the table of Step 01. E46.4 gives the
      number of the cases and the calls of the test configurations (item: 6.2) and the components without a
      collective of `torch.distributed` (item: 6.10).
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. Each test starts the launcher process (Step 58) as E52.3 defines, with a launcher input of E52.1, short
      deadlines, the short polling interval that E52.6 gives to the tests, the grace period of processes_new.md: 3, and the fake
      runner through `XDITTEST_RUNNER_FACTORY`. The fault injection of Step 47 makes the fault, and the control of
      the fault reaches the ranks through the launcher as the location of E46.1 says (E46.1.1.6). The tests
      run on CPU (HL140; instance_a_2_8.md: 2.8).
   2. Each scenario uses a configuration with more than one case and checks the records of every case in each of the
      N rank logs (HL140: "for all cases of the configuration"). The faulty rank is not only rank 0 (HL140: "random
      rank"); the location of E46.1 says how a test selects the rank and how a failed test runs again with the same
      rank (E46.1.1.5).
   3. Each scenario checks: the exit code 0 of the launcher (TD140); if TD120 requires an instance-level record for the scenario, this record with its reason
      (E52.9), and otherwise that no such record exists; the call-level and case-level records that TD120 requires for the scenario; that each case has a record in each rank log
      (TD125); that settled calls keep their status; and that no process of the instance is left (TD110, HL130).
   4. **Baseline.** A, then B, without a fault: exit 0, no record of the launcher (TD120.3), no file of a DUMPED
      record of B left after B, and the files of `file=` of the REPLAYED records present (TD150, RL120;
      [instance_a_5_8.md](../instance_a_5_8.md): 5.8.3, [instance_a_9.md](../instance_a_9.md): 9.3).
   5. **Crash** (a rank that ends early) and **hang** (a rank that waits), each at least in: phase=initialization,
      phase=loading, phase=run inside a call and inside nested calls, phase=after_run, phase=replay inside a
      fidelity check and in B inside a replay of the inputs of A, and phase=cleanup. A hang gives HANGED, and its
      reason names the deadline of the phase or `call` or `since_last_record` (instance_a_2_1.md: 2.1.2). Rationale for the list of the phases: the reason of HANGED names a different deadline in each
      of them (TD120.2.1), and the open calls differ. The location of E46.2 can change the list.
   6. **Barriers** (su_harness_tests_new_file.md: 23): a rank that ends
      `runner.run()` later than the deadline `after_run` after the other rank does not end the instance as a hang
      (RL80); a rank that ends phase=after_run early waits in the barrier before `phase=replay` and misses no
      deadline (RL80, RL90).
   7. **Cleanup** (su_harness_tests_new_file.md: 15): a crash and a hang in
      phase=cleanup give only the instance-level record, also when the rank that crashes is the first to pass the
      barrier at the end of phase=replay and another rank is the last to log its last status of phase=replay. With
      the fault of Step 47 that leaves a call open with ABOUT_TO_START as its last status (code of the pipeline
      catches an exception that is not an `Exception`; instance_a_8.md: 8.4.2), the
      crash and the hang in phase=cleanup also give the call-level CRASHED or HANGED to that call (TD120.2.2).
   8. **CALL_A_NOT_APPROPRIATE** (su_harness_tests_new_file.md: 14): with a call
      that a rank of A did not dump, and with a call that has CASE_CALLS_MISMATCH in A, a crash in phase=replay of B
      before the fidelity check of that call gives FAILED_TO_START to its case when no call of the case has CRASHED or
      HANGED; a call that already has CALL_A_NOT_APPROPRIATE stays settled.
   9. **After `finished=true`:** a rank that does not exit is stopped after `since_last_record`, and the instance
      ended normally (TD120.3).
   10. **Lock step.** A hang of one rank in a replay: the other rank waits, the deadline ends the instance as
       HANGED (RL100, limitation of version 1), and each open call gets HANGED. A case with a pending call gets FAILED_TO_START only if it has no call with HANGED or CRASHED in this rank log (TD120.2.3).
       The scenario has both kinds of cases: one whose pending call comes with a HANGED call of the same case, and one without a HANGED call.
   11. No test expects HANGED for a wait above 10 minutes in an NCCL collective (E52.8). The tests use `gloo`.
   12. The master address and the master port of each test follow the location of E17.8. Without an `args` key
       `master_port`, torchrun gets the default port 29500 (su_processes.md: 21).
   13. The tests start `gloo` ranks. If they get the marker `gloo` follows the location of E01.2 (E01.2.1.6), and how a
       run of the CPU tests of the harness selects them follows the location of E46.5. The list of
       the tests of this step follows the location of E46.2.
   14. Not in this step: the pytest outcomes of these scenarios (Step 79); the failure paths of the rank program
       without the launcher (Steps 48 and 49); the unit tests of the rules (Steps 56 and 57).
7. **Estimated production code lines.** 0 (test code; about 300 to 400 test lines).
8. **Required tests.** The scenarios of item: 6.4-6.10, with the checks of item: 6.2-6.3.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_launcher_crash_hang.py`, from the directory and with the
      import mechanism of E01.1.
   2. Checklist: each scenario checks every case in each rank log; the expected records come from TD120 and HLS17,
      not from a copy of the code of Step 57; the faulty rank varies; the tests run on CPU and leave no process
      behind; the deadlines are short, and the time of the file is reported to the user.
