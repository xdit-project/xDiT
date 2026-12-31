# Step 26: `phase=after_run`

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement `harness/after_run.py` with `after_run_phase()`: the NOT_REACHED records, the
   one gather of RL80 ([requirements_RL.md](../requirements_RL.md)), the CASE_CALLS_MISMATCH records, the lists of A, and the CALL_A_NOT_FOUND records.
2. **Prerequisites.** Steps 07 (`compare_replay_lists()`, `ListsOfA`), 15 (the writer), 24 (`ExtensionPoints`), 25
   (`Capture`) and 23 (gate: E23.5). Gate entities of an earlier gate: E13.1 (the keys of the records) and E13.4
   (Step 13).
3. **Target files.**
   1. `xDiT/tests/component/harness/after_run.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_after_run.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: RL80, RL120, IA30 ([requirements_IA.md](../requirements_IA.md)), HLS17 rows 19, 20 and 26 ([requirements_HLS.md](../requirements_HLS.md)).
   2. Up-to-date specification: instance_a_2_3.md: 2.3, [instance_a_2_4.md](../instance_a_2_4.md): 2.4, [instance_a_5_8.md](../instance_a_5_8.md): 5.8, [instance_a_6_1.md](../instance_a_6_1.md): 6.1, [instance_a_6_3.md](../instance_a_6_3.md): 6.3, [files_new_2.md](../files_new_2.md): 2; the location of E23.5 in the table
      of Step 23; the location of E13.4 (`warnings=`).
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 23.
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `after_run_phase()` has the interface of the location of E23.5. It gets the capture with its state after the
      run, the `set[str]` of the case identifiers of the UNRESOLVABLE_PATH records, the extension-point object, the
      writer, the rank number `int(LOCAL_RANK)` and W (instance_a_6_1.md: 6.1).
   2. It does the steps of instance_a_6_1.md: 6.1 in this order:
      1. For each case of the unseen cases set, in the order of `cases`, it writes `status=NOT_REACHED
         case=<case_id>` (instance_a_6_1.md: 6.1.1).
      2. `replay_items` is the replay list as a list of `(call_id, case_id)` tuples, with the case identifier from
         the call-to-case map. `local_shared, local_state = points.after_run_shared(rank)` (instance_a_6_1.md: 6.1.2).
      3. `gathered` is a list of W items `None`. The rank calls `torch.distributed.all_gather_object(gathered,
         (replay_items, local_shared))` once, on the default process group (instance_a_6_1.md: 6.1.3; RL80 requires one call).
      4. `comparison = compare_replay_lists([pair[0] for pair in gathered])` (instance_a_6_1.md: 6.1.4).
      5. For each `mark` of `comparison.marks[rank]`, in order: it writes `status=CASE_CALLS_MISMATCH case=<case_id>
         call=<call_id>`, with `reason=<reason>` only when `mark.reason is not None` (no `reason=null`), and then it
         calls `points.dumped_call_settled(mark.call_id, capture.dumped_paths(mark.call_id))` (instance_a_6_1.md: 6.1.5, instance_a_6_3.md: 6.3.1).
      6. `lists = points.lists_of_a(comparison.final, [pair[1] for pair in gathered], local_state, recorded_calls,
         case_level_cases)`. `recorded_calls` is the set of the keys of the call-to-case map. `case_level_cases` is
         the set of the case identifiers of the UNRESOLVABLE_PATH and NOT_REACHED records of the rank (instance_a_6_1.md: 6.1.6).
      7. For each `(call_id, case_id)` of `lists.not_found`, in its order, it writes `status=CALL_A_NOT_FOUND
         case=<case_id> call=<call_id>`. It calls no `dumped_call_settled()` for these calls (instance_a_6_1.md: 6.1.7).
      8. It returns `(comparison.final, lists.calls, lists.not_appropriate)` (instance_a_6_1.md: 6.1.8).
   3. No record of this phase carries a warning. NOT_REACHED has no field `warnings=`; the two call records have the
      form of E13.4 for a record without warnings (instance_a_6_1.md: 6.1.9).
   4. `after_run_phase()` catches no exception. An exception of the gather, of an extension point or of
      `dumped_call_settled()` ends the rank through the top level of Step 28 (instance_a_6_1.md: 6.1.10).
   5. The function has no check of the instance: in A, the methods of `ExtensionPoints` return `(None, None)` and an
      empty `ListsOfA`, so A writes no CALL_A_NOT_FOUND (instance_a_2_4.md: 2.4.1, instance_a_6_1.md: 6.1.6).
   6. `after_run.py` imports no pytest (instance_a_2_3.md: 2.3).
   7. This step does not implement: the barrier before `phase=after_run` and the barrier at the end of
      phase=after_run, which `main()` owns (Step 28; [instance_a_6.md](../instance_a_6.md): 6); the variant of B (Step 38); the tests
      with `gloo` and two ranks (Steps 30, 48 and 49).
7. **Estimated production code lines.** About 60.
8. **Required tests.** The tests run in the test process, with a stand-in for `torch.distributed.all_gather_object()`
   that fills the list with the pairs of two ranks, a `Capture` or a stand-in with the interface of E23.5, and a
   subclass of `ExtensionPoints` that records its calls and returns the lists that the test gives.
   1. The order of the records: NOT_REACHED in the order of `cases`, then CASE_CALLS_MISMATCH, then
      CALL_A_NOT_FOUND. A NOT_REACHED record has no field `warnings=` (item: 6.3).
   2. CASE_CALLS_MISMATCH: `reason=` only on a mark with a reason, and no field `reason` on the other marks; one
      `dumped_call_settled()` call directly after each record, with the paths of `dumped_paths()`.
   3. `all_gather_object()` is called once, with the pair `(replay_items, local_shared)`.
   4. The arguments of `lists_of_a()`: `recorded_calls` and `case_level_cases` as item: 6.2.6 says, also with a case
      that has UNRESOLVABLE_PATH and a case that has NOT_REACHED.
   5. The result tuple with the lists of A (all empty) and with the lists that the stand-in returns.
   6. An exception of the stand-in gather or of `dumped_call_settled()` leaves `after_run_phase()`.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_after_run.py`.
   2. Checklist:
      1. One `all_gather_object()` call.
      2. The field `reason` is absent, not `null`, when `mark.reason is None`.
      3. The steps and their order agree with instance_a_6_1.md: 6.1.
      4. No check of the instance, and no pytest import.
