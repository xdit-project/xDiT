# Step 67: Outcome resolver (PM10-PM50, PM70-PM95)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md).

1. **Type and goal.** `code`. The step adds the pure function that gives, for one case, the warning texts, the
   decision of the case fixture (PM10.1-PM10.3 ([requirements_PM.md](../requirements_PM.md))) and, for the test function, the comparable pairs and the failure
   reasons that come from the statuses (PM40.1-PM40.4).
2. **Prerequisites.** Step 66. Gates: Step 62 (E62.10) and Step 65 (E65.1, E65.5, E65.7; Q67.1, Q67.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/statuses.py` (suggested).
   2. `<harness tests>/test_statuses_outcomes.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL50 ([requirements_HL.md](../requirements_HL.md)), HL60, HLS17 ([requirements_HLS.md](../requirements_HLS.md)), HLS40, IA50 ([requirements_IA.md](../requirements_IA.md)), IA60, IB10.6 ([requirements_IB.md](../requirements_IB.md)), TD115 ([requirements_TD.md](../requirements_TD.md)),
      TD140, RL125 ([requirements_RL.md](../requirements_RL.md)), PI30 ([requirements_PI.md](../requirements_PI.md)), PM10, PM20, PM30, PM40, PM50, PM70, PM80, PM85, PM90, PM95.
   2. Up-to-date specification: [instance_a_9.md](../instance_a_9.md): 9;
      [test_definition_8.md](../test_definition_8.md): 8; [index.md](../index.md): 4.6-4.7.
   3. Handover notes: [su_statuses.md](../../su_statuses.md): 2-3, 6, 9-11; [su_checks.md](../../su_checks.md): 2;
      [su_pytest_integration.md](../../su_pytest_integration.md): 9-10, 12; [su_processes.md](../../su_processes.md): 22.
   4. Entities: E65.1, E65.5 and E65.7 (Step 65); E62.10 (Step 62).
   5. Design basis: [prototype_changes.md](../prototype_changes.md) section 2.7.
5. **Answers to single-step questions.**
   1. Q67.1: not answered (asked in Step 65).
   2. Q67.2: not answered (asked in Step 65).
6. **Scope and key invariants.**
   1. **Inputs.** The aggregate of Step 66 for the case; the exit code and the stderr reason of each launcher that
      the configuration fixture ran (TD140); the run mode (PI10); the fidelity check override flag of A and the flag
      that applies to B for the case. The resolver gets the two effective flags: B uses the flag of A when the
      configuration does not set the flag of B (IA50; test_definition_8.md: 8.3), and
      the configuration types hold that rule. E65.7 gives the signature, in agreement with the result object of
      the configuration fixture (E62.3).
   2. **Warnings.** The resolver returns the warning texts for every decision and every run mode, because the case
      fixture issues them "whatever the pytest outcome is" (PM80, PM85, PM90, PM95;
      su_pytest_integration.md: 9, 12):
      1. PM80: one text for each call and instance where the call has FIDELITY_FAILED on at least one rank of the
         instance and the flag of the instance is set. The text is that of PM80;
      2. PM85: one text for each instance whose rank logs have the instance-level CRASHED or HANGED. A crash or a
         hang in phase=cleanup gives this warning and no outcome (RL125);
      3. PM90: one text for each call, instance and warning text of the `warnings=` fields of the records of the
         call;
      4. PM95: one text for each instance whose rank logs have the record `audit_issues=`. The record gives this warning
         and no outcome (IB35.5).
   3. **Decision, in the order of PM10.**
      1. A launcher exited with a nonzero code: error, with the reason of the launcher in the text (TD140). E62.10
         says which fixture raises this error. If the configuration fixture raises it, Step 76 holds this rule, the
         resolver starts at item: 6.3.2, and the launcher data are no input of the resolver.
      2. PM30.2, only in rerun mode: each rank log of A and of B has `case=<case_id> pass=true`: skip with the text
         `Passed in previous run` (PI30). If only some rank logs have the record, the case is not skipped: the test
         function runs and fails (PM30.2, PM40.3).
      3. PM20: no rank r has a call of the case with DUMPED in the log of rank r of A and REPLAYED in the log of rank
         r of B (instance_a_9.md: 9): error, with the PM70 text. This rule also gives the
         error to each case of an UNSUPPORTED instance (su_statuses.md: 2), of a
         configuration whose B did not start (TD115), and of an instance without records (HL120). An error of the
         configuration or of an instance is reported as the error of each case (PM20).
      4. Otherwise the test function runs.
   4. **For the test function.** The resolver returns:
      1. the comparable pairs: each call and rank r with DUMPED in A and REPLAYED in B, with the two basenames of
         [step_66.md](step_66.md): 6.5.3 (instance_a_9.md: 9);
      2. every failure reason of PM40.1-PM40.4, without a stop at the first one (PM50):
         1. PM40.1: each violation that Step 66 reports for the case;
         2. PM40.2: each case-level status record of the case in a rank log of A or B;
         3. PM40.3: a `pass=true` record of the case on some ranks, with the text of PI30;
         4. PM40.4: for each call of the case with a record in at least one rank log of A or B, each rank of A whose
            last status of the call is not FIDELITY_PASSED, or FIDELITY_FAILED with the flag of A set; and each rank
            of B where the call has neither FIDELITY_PASSED nor FIDELITY_FAILED with the flag of B set, or where the
            last status of the call is not REPLAYED. A call without records on a rank fails this condition, so a call
            that only A has, that only B has (IB10.6), or that only some ranks have, gives a reason (PM40.4).
            FIDELITY_READ_FAILED and FIDELITY_EXCEPTION give a reason also when the flag is set (IA50, HLS17 rows 8
            and 9). FIDELITY_FAILED without the flag gives a reason also when REPLAYED follows in B (IA60, HLS17
            row 7).
   5. The texts follow E65.1. The values that the metrics file record needs from the statuses follow E65.5. The
      resolver copies each `reason=` text from the records that Step 66 gives it and does not depend on the content
      of a reason, so the step uses no entity that defines such a content.
   6. **Limits of the step.** The resolver raises nothing and issues nothing: Step 77 turns its result into the
      pytest error, the skip and the pytest warnings. The conditions PM40.5 and PM40.6 are in Steps 69 and 71. The
      resolver needs no import of pytest or torch (same choice and reason as step_66.md: 6.7).
7. **Estimated production code lines.** About 160.
8. **Required tests.** The expected results are literal values that come from PM10-PM95.
   1. The order of PM10: a nonzero launcher exit wins over a skip, only if the resolver holds this rule (E62.10;
      item: 6.3.1); a skip wins over the error of PM20; the error of PM20 for a case without a pair; the test function
      runs when at least one pair exists while other ranks or calls failed.
   2. PM30 applies in rerun mode only; a `pass=true` record on some ranks gives the reason with the PI30 text and
      no skip.
   3. The flags (IA50, IA60): the flag of A only, the flag of B only, both; FIDELITY_FAILED against
      FIDELITY_READ_FAILED and FIDELITY_EXCEPTION with the flag set; FIDELITY_FAILED and REPLAYED in B without the
      flag.
   4. PM40.4: a call only in A, only in B, only on one rank; FIDELITY_PASSED as the last status in B (HLS17 row 6).
   5. An UNSUPPORTED instance gives the error of PM20 to each case, and no skip.
   6. A crash in phase=cleanup with all calls settled: the PM85 text for each case and no reason from the crash,
      also in rerun mode and also when the case fails
      ([su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 15, 20).
   7. PM80: the text of the requirement; one text for each call and instance; no text when the flag is not set.
   8. PM90: one text for each call, instance and warning text, with the ranks; two texts in one record give two
      warnings (su_harness_tests_new_file.md: 21.6, the part of PM90).
   9. A case with a violation of PM40.1, a case-level status and a failed condition of PM40.4 gives three reasons.
   10. One test for each case of the answers of Q67.1 and Q67.2, and the texts of E65.1.
   11. PM95: the record `audit_issues=` on one rank and on several ranks of B gives one text that names these ranks and the text of each record, for each case of the configuration, also in rerun mode; a case that otherwise passes still passes.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_statuses_outcomes.py`, started as the packaging of Step 01
      defines.
   2. Checklist: the texts of PM30, PI30 and PM80 are those of the requirements; the order of PM10 is exact; all
      reasons of PM40.1-PM40.4 are collected; the resolver reads no file and raises no pytest exception; the result
      type follows E65.7; the module has no import of torch or pytest (item: 6.6).
