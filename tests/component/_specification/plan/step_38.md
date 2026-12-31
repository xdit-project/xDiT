# Step 38: `InstanceB` RL80 and RL120 hooks

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `code`. The step implements `after_run_shared()`, `lists_of_a()` and `dumped_call_settled()`
   of `InstanceB`.
2. **Prerequisites.** Steps 02, 07, 34 and 37. Gate: Step 36 (E36.1-E36.3; Q38.1, Q38.2). Step 01 for E01.1 and
   E01.2 (the packaging and the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_instance_b_after_run.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements_RL.md](../requirements_RL.md): RL80, RL120; [requirements_IB.md](../requirements_IB.md): IB10.6; [requirements_HLS.md](../requirements_HLS.md): HLS17.20, HLS17.26-HLS17.27.
   2. Up-to-date specification: instance_a_2_3.md: 2.3, [instance_a_2_4.md](../instance_a_2_4.md): 2.4.1-2.4.3, [instance_a_5_8.md](../instance_a_5_8.md): 5.8.1.4, [instance_a_6_1.md](../instance_a_6_1.md): 6.1, [instance_a_6_4.md](../instance_a_6_4.md): 6.4, [files_new_4.md](../files_new_4.md): 4, [instance_b_new.md](../instance_b_new.md): 8; [index.md](../index.md): 3.4.2.2.
   3. Handover notes: [su_instance_b.md](../../su_instance_b.md): 8, 12, 13.6-13.7.
   4. Gate locations: E36.1-E36.3 ([step_36.md](step_36.md): 6); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q38.1: If the file does not exist, the method prints a warning to stderr and continues. Another `OSError` leaves the method and ends the rank (instance_b_new.md: 8; User's decision).
   2. Q38.2: `ValueError` in each of these cases, also for a CASE_CALLS_MISMATCH record whose `call` or `case` is absent or not a `str` (instance_a_6_4.md: 6.4.1.1; User's decision).
6. **Scope and key invariants.**
   1. `after_run_shared(rank)` (instance_a_6_4.md: 6.4.1):
      1. It reads the rank log of rank `rank` of A one time, with the read of a whole file of Step 37. The path
         is `config_dir` joined with `rank_log_name("A", rank)` of Step 02.
      2. It takes the records whose `record.get("status")` is `"DUMPED"` or `"CASE_CALLS_MISMATCH"`. First it validates
         that `"call"` and `"case"` of each of them exist and are `str`. Q38.2 gives the exception.
      3. From the DUMPED records, it makes the list of the pairs `(record["call"], record["case"])` in file order, and
         validates that no call identifier comes two times (Q38.2). From the CASE_CALLS_MISMATCH records, it collects
         the call identifiers.
      4. It returns `((dumped_call_ids, mismatched_call_ids), dumped_pairs)`. The first item goes into the gather
         of RL80, so pickle must be able to save it (instance_a_2_4.md: 2.4.1). The second
         item stays on the rank.
      5. The read skips the truncated lines (files_new_4.md: 4.2). It raises for a file that does not exist, for an
         I/O error and for an unexpected corrupt record (locations of E36.2 and E36.3). The method does not catch
         the exception, so the rank ends as a crash (instance_a_6_4.md: 6.4.1.2, instance_a_2_4.md: 2.4.2).
   2. `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases)`
      (instance_a_6_4.md: 6.4.2) calls `calls_of_a(final_replay_list, gathered_shared)` and
      `calls_not_found(local_state, recorded_calls, case_level_cases)` of `replay_lists.py` (Step 07) and returns
      `ListsOfA(calls, not_appropriate, not_found)`. The method holds no logic of RL80 of its own.
   3. `dumped_call_settled(call_id, paths)` deletes the files of `paths` (RL120;
      instance_a_2_4.md: 2.4.1). `paths` holds absolute path strings
      (instance_a_5_8.md: 5.8.1.4). instance_b_new.md: 8 and the answer to Q38.1 give the behavior for a file that does not exist and after a failed
      deletion.
   4. `instance_b.py` still imports no torch and no xfuser at module level.
   5. The step does not implement: the places that call these methods (Steps 26 and 27), and the deletion of
      [requirements_TD.md](../requirements_TD.md): TD150 by the launcher (Step 57).
7. **Estimated production code lines.** About 70.
8. **Required tests.**
   1. `after_run_shared()` on rank logs of A that the test writes with the writer of Step 15 and the append helper
      of Step 37:
      1. DUMPED records of two cases, in file order;
      2. a call with DUMPED and then CASE_CALLS_MISMATCH: the call is in both lists of the first item and in the
         second item (su_instance_b.md: 12.4);
      3. a log with a truncated line and with records of the launcher after it;
      4. a log that the launcher created, with `started=false` only: three empty lists;
      5. two DUMPED records with one call identifier; for each of the two statuses, a record with a wrong `call` and a correct `case`, and the reverse, where a wrong value is absent, a list or an `int`: the exception of Q38.2 for each of these logs;
      6. a file that does not exist: the read raises;
      7. `pickle.loads(pickle.dumps(shared_value))` is equal to `shared_value`.
   2. `lists_of_a()`: one example with a call that a rank of A did not dump, a call that a rank of A marked with
      CASE_CALLS_MISMATCH, a call that A dumped and B did not make, and a case with a case-level status. The test
      checks the three fields of `ListsOfA`. Step 07 tests the pure functions in full.
   3. `dumped_call_settled()`: it deletes the files of `paths` and no other file of the directory; the behavior of
      the answer to Q38.1: for a file that does not exist, a warning on stderr, and the other files of `paths` are deleted; another `OSError` leaves the method.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_instance_b_after_run.py`, with the packaging of Step 01.
   2. Checklist:
      1. The code agrees with instance_a_6_4.md: 6.4.
      2. One read of the rank log of A; no decoder of a line in `instance_b.py`.
      3. Q38.1 and Q38.2 have answers in item: 5, and the code follows them.
      4. No module-level import of torch or xfuser.
