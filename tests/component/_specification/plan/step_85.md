# Step 85: Closure check

Plan rules: [plan.md](../plan.md). Stage overview: [stage_8_wan22_and_closure.md](stage_8_wan22_and_closure.md).

1. **Type and goal.** `test`. The step checks that the plan is complete: all gate steps are passed, no deferred
   part is open, and each harness-test item of [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md) has the evidence of item: 6.3.
2. **Prerequisites.** Steps 01-84. Gates: Step 46 (E46.2, E46.5) and Step 80 (Q85.1, Q85.2).
3. **Target files.** None, unless the answer of Q85.1 names a file.
4. **Authoritative references.**
   1. Requirements: [requirements_HL.md](../requirements_HL.md): HL90, HL140.
   2. Handover notes: su_harness_tests_new_file.md: 1-3, 5-6, 8-24.
   3. Plan: [plan_step_gate.md](../plan_step_gate.md): 3.3 (gate rules), [tracker.md](tracker.md) and the step files.
   4. Entities: E46.2 (Step 46, the list of the tests of the harness with its table of items and steps) and E46.5
      (Step 46).
5. **Answers to single-step questions.**
   1. Q85.1: not answered (asked in Step 80).
   2. Q85.2: not answered (asked in Step 80).
6. **Scope and key invariants.**
   1. **Gate steps.** For each step of the type `gate` in tracker.md:
      1. each row of its location table has a file and a section, and the text at that location defines the entity;
      2. each single-step question has its answer in the step that uses it: item 5 of a `code`, `test` or `doc`
         step, item 8 of a `spike` or `milestone` step (plan_step_gate.md: 3.3.4.4.5). No step file holds
         the mark of an open question.
   2. **Deferred parts.** For each statement in item 6 of a step that the step does not implement a part and that
      another step does: the named step has the status `done`, and its scope and its tests cover the part. Step 51
      (xDiT changes) is done, or it is closed as not needed with a result that lists each candidate and the decision
      of the user for it ([step_51.md](step_51.md): 6.5). Each stop for an xDiT change (HL90) has a decision of the user.
   3. **Harness-test items.** For each item and sub-item of su_harness_tests_new_file.md: 2-3, 5, 8-24, the check names one of these: the test (file and test name) that
      covers it; for an item that states a rule for the tests (for example su_harness_tests_new_file.md: 5, 16), the place that meets the
      rule; or the recorded decision of the user (Q85.2). The list of the tests of the harness at the location of
      E46.2, and the table of E46.2 that gives each item to steps, are the start; the check compares them with the
      test code of the named steps. The check of the gate locations of E46.2 and E46.4 (item: 6.1) covers su_harness_tests_new_file.md: 1. su_harness_tests_new_file.md: 6 needs no action. The check
      looks at these parts with special care, because a test of the item as a whole can leave them out:
      1. su_harness_tests_new_file.md: 9.3: the limitations of [component_paths_5.md](../component_paths_5.md): 5.2.6; the attribute wrapper
         for a method that a wrapper with `__getattr__` forwards (the interception, not only the path check); the
         path errors for a classmethod and for a bound method stored on another object than its `__self__`
         (`holder.cb = other.method`), which the path check covers with the test wrapper and its undo, not with a
         permanent wrapper ([component_paths_4.md](../component_paths_4.md): 4.2; [step_10.md](step_10.md): 8.5);
      2. su_harness_tests_new_file.md: 10: CALL_A_NOT_FOUND also for a call that A dumped and marked CASE_CALLS_MISMATCH, and no such record for a call already recorded in B or a case with a case-level status in B;
      3. su_harness_tests_new_file.md: 12: no record `exception=` for the end after `finished=true`;
      4. su_harness_tests_new_file.md: 15: the call-level status for an open call from a caught `BaseException` that is not an `Exception`, after
         a crash or a hang in phase=cleanup;
      5. su_harness_tests_new_file.md: 16: the list of the tests that need a GPU, with the reason for each (Steps 50 and 82);
      6. su_harness_tests_new_file.md: 17: in a separate interpreter, `import harness.support` and `import harness.rank_input` load no `pytest`
         module;
      7. su_harness_tests_new_file.md: 19: an abbreviation of the flag of a forced setting gives UNSUPPORTED; in B, `gemm_quantization` `none`
         and a removed `cross_attention_backend` match, and an `args` key `cross-attention-backend` with another backend than the cross-attention backend of B gives
         UNSUPPORTED;
      8. su_harness_tests_new_file.md: 21.2: two storages that start at the same address with different dtypes;
      9. su_harness_tests_new_file.md: 21.4: each kind of value that [requirements_FD.md](../requirements_FD.md): FD30.3 does not permit gives UNSUPPORTED;
      10. su_harness_tests_new_file.md: 21.6: two warnings of one call in one record, no warning in the next record of the call, and the warnings
          of [requirements_PM.md](../requirements_PM.md): PM90 (Steps 66 and 67 hold the parts of the pytest side);
      11. su_harness_tests_new_file.md: 24.7: a read with `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` in ranks that the test starts with torchrun, without the
          launcher.
   4. **Document items.** Each item that Q84.4 lists is done or has a recorded decision of the user.
   5. **Temporary scripts.** When the checks of item: 6.1-6.4 pass, the agent deletes `harness/_temp/`, with the
      approval of the user ([harness_tests.md](../harness_tests.md): 4.1).
   6. **Result.** Apart from item: 6.5, the check changes no code and no test. For each open point it reports the step
      that owns it. The user decides the next action. The record of the result follows the answer of Q85.1.
7. **Estimated production code lines.** 0.
8. **Required tests.**
   1. The checks of item: 6.1-6.4.
   2. The complete test run of the harness on CPU, `python -m pytest cpu`, started in
      `xDiT/tests/component/harness/harness_tests/` (harness_tests.md: 3.3.4), and the
      GPU-only tests of Steps 50 and 82 through `/opt/brr/brr run --gpus 1`. A skipped or deselected test does not
      count as a test of its item.
9. **Verification command and reviewer checklist.**
   1. Command: `grep -n -E "Q[0-9]+\.[0-9]+: not answered" _specification/plan/step_*.md`, started in
      `xDiT/tests/component`, finds no line.
   2. Command: the test runs of item: 8.2.
   3. Checklist: each gate step has a complete location table; each deferred part names a step with the status
      `done`; each item of item: 6.3 has a test that ran and passed, a place that meets its rule, or a recorded decision of the user; each item of item: 6.4
      is done or decided; the report lists every open point with its step.
