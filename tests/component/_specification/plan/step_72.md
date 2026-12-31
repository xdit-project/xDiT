# Step 72: Pass caching (PI30)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md).

1. **Type and goal.** `code`. The step adds the pass caching: for a passed case, the `case=<case_id> pass=true`
   records in the rank logs and the deletion of the data files of the case, unless `--xdit_no_cache_passed` is set.
2. **Prerequisites.** Step 37 (append helper), Steps 66 and 71. Gates: Step 13 (E13.1, E13.2: the key and the
   JSON type of `pass`), Step 36 (E36.4) and Step 65 (E65.7, E65.8). The step has no single-step question.
3. **Target files.**
   1. `xDiT/tests/component/harness/checks.py` (suggested).
   2. `<harness tests>/test_pass_caching.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: UC7 ([requirements_UC.md](../requirements_UC.md)), HL120 ([requirements_HL.md](../requirements_HL.md)), RL10 ([requirements_RL.md](../requirements_RL.md)), TM60 ([requirements_TM.md](../requirements_TM.md)), PI20.1 ([requirements_PI.md](../requirements_PI.md)), PI30, PM30.2 ([requirements_PM.md](../requirements_PM.md)), PM40.3.
   2. Up-to-date specification: [instance_a_2_5.md](../instance_a_2_5.md): 2.5.1, [instance_a_9.md](../instance_a_9.md): 9; [index.md](../index.md): 4.7.
   3. Handover notes: [su_checks.md](../../su_checks.md): 5; [su_files.md](../../su_files.md): 6;
      [su_pytest_integration.md](../../su_pytest_integration.md): 3.
   4. Entities: E36.4 (Step 36); E65.7 and E65.8 (Step 65); E13.1 and E13.2 (Step 13).
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Rule** (PI30). If `--xdit_no_cache_passed` is not set, for a case that passed in a fresh run or in a rerun,
      the harness appends the record `case=<case_id> pass=true` to each rank log of A and of B and deletes the data
      files of the case. If the option is set, or if the case did not pass, it appends nothing and deletes nothing.
   2. **Records.** The step appends with the helper of Step 37 (E36.4) and not with the writer of the rank, which
      creates its file with the mode `"x"` (instance_a_2_5.md: 2.5.1). Each record has
      `since_start=`, which the helper adds, and the field `case=` (RL10) in the record format of gate Step 13. The step only appends (PI30): it
      never changes or deletes a line of a rank log. This rule is derived; RL10 states it for the rank and the
      launcher only.
   3. **Ranks.** The ranks are 0 to N-1 of each instance, from N of [step_66.md](step_66.md): 6.2 (HL120).
   4. **Deletion.** The files, the order of the two actions and the result of a failed action follow E65.8. The
      step never deletes a metrics file (TM60) or a file of another case.
   5. **Place of the decision.** The step gives the function, and it connects the function at the place that E65.8
      defines. If that place is in the fixtures or in `test_c`, Step 77 makes the connection.
   6. The option value comes as an argument; Step 74 defines the option.
7. **Estimated production code lines.** About 55.
8. **Required tests.**
   1. A passed case without the option: each rank log of A and of B has the record with `since_start=`; the data files
      of the case that E65.8 names are deleted; the files of another case and the metrics file stay.
   2. A passed case with the option, and a failed case: no record, and all files stay.
   3. After item: 8.1, the resolver of Step 67 in rerun mode gives the skip `Passed in previous run`; with the record
      on some ranks only, it gives the PI30 failure reason.
   4. The order and the failure handling of E65.8.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_pass_caching.py`, started as the packaging of Step 01
      defines.
   2. Checklist: the append goes through the helper of Step 37, and the step has no second encoder, line decoder,
      fold or rule for N; the ranks come from N; only the files that E65.8 names are deleted; no metrics file is
      deleted; a failed case changes nothing.
