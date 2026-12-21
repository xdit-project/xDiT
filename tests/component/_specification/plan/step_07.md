# Step 07: Pure RL80 replay-list functions

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Implement `harness/replay_lists.py`: the pure functions `compare_replay_lists()`,
   `calls_of_a()` and `calls_not_found()`, and the dataclasses `Mark`, `Comparison` and `ListsOfA`.
2. **Prerequisites.** Step 01: E01.1, E01.2 and E01.3 are defined. Step 02.
3. **Target files.**
   1. `xDiT/tests/component/harness/replay_lists.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_replay_lists.py` (suggested).
4. **Authoritative references.**
   1. Requirements: RL80 ([requirements_RL.md](../requirements_RL.md)), RL100, HLS17 rows 20, 26 and 27 ([requirements_HLS.md](../requirements_HLS.md)), HL50 ([requirements_HL.md](../requirements_HL.md)), HL120.
   2. Up-to-date specification: instance_a_2_3.md: 2.3, [instance_a_6_2.md](../instance_a_6_2.md): 6.2, [instance_a_6_3.md](../instance_a_6_3.md): 6.3, [instance_a_6_4.md](../instance_a_6_4.md): 6.4.2-6.4.3, 6.4.6, [instance_a_6_5.md](../instance_a_6_5.md): 6.5.2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 10, 14).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. The dataclasses (instance_a_6_2.md: 6.2.2, instance_a_6_4.md: 6.4.6):
      `Mark(call_id: str, case_id: str, reason: str | None)`;
      `Comparison(final: list[str], marks: list[list[Mark]])`;
      `ListsOfA(calls, not_appropriate, not_found)` with the fields `calls: list[str]`,
      `not_appropriate: dict[str, tuple[list[int], list[int]]]` and `not_found: list[tuple[str, str]]`.
   2. `compare_replay_lists(lists: list[list[tuple[str, str]]]) -> Comparison`
      (instance_a_6_2.md: 6.2):
      1. empty `lists`, or a `call_id` that occurs two times in one `lists[i]`, raises `ValueError` (instance_a_6_2.md: 6.2.1);
      2. the steps of RL80 run as instance_a_6_2.md: 6.2.3 says: a step appends the call to `final` if each rank has a
         current call and all current calls have the same call identifier; otherwise it marks the current call of
         each rank with the reason, and then it marks without a reason, in the order of `lists[i]`, each other
         item of `lists[i]` that is not in `final`, has no mark, and has the case identifier of the current call
         of some rank;
      3. the reason is `RL80: the current calls of the ranks differ: rank 0: <call_id>; rank 1: no current call;
         ...`, with one part for each rank in the order of the ranks; all marks with a reason in one step have
         the same text (instance_a_6_2.md: 6.2.4);
      4. when every list is empty, the result is `Comparison([], [[] for _ in lists])` (instance_a_6_2.md: 6.2.3);
      5. the marks of the items that are not current calls follow the order of `lists[i]`, not the order of the
         cases, and the work stays inside the bound of instance_a_6_2.md: 6.2.5.5.
   3. `calls_of_a(final_replay_list: list[str], a_rank_calls: list[tuple[list[str], list[str]]]) ->
      tuple[list[str], dict[str, tuple[list[int], list[int]]]]` (instance_a_6_4.md: 6.4.2.1): empty `a_rank_calls` raises `ValueError`. The first result holds the calls of `final_replay_list`
      that are in `dumped_ids` and not in `mismatched_ids` for every rank of A, in the order of
      `final_replay_list`. The second result maps each other call of `final_replay_list`, in its order, to
      `(missing_dumped_ranks, mismatched_ranks)`, each in ascending order.
   4. `calls_not_found(dumped_of_a: list[tuple[str, str]], recorded_calls: set[str], case_level_cases: set[str])
      -> list[tuple[str, str]]` (instance_a_6_4.md: 6.4.2.2): a `call_id` that occurs two
      times in `dumped_of_a` raises `ValueError`. The result holds the items of `dumped_of_a` whose call
      identifier is not in `recorded_calls` and whose case identifier is not in `case_level_cases`, in the order
      of `dumped_of_a`.
   5. The module holds only pure functions (instance_a_6_2.md: 6.2.6). It imports no
      torch, no xfuser, no rank log code and no pytest (instance_a_2_3.md: 2.3, 2.3.3, instance_a_6_4.md: 6.4.6).
   6. This step does not implement the gather, the records of the marks and the calls of the extension points
      (Step 26), and it does not implement the read of the rank log of A (Step 38).
7. **Estimated production code lines.** About 130.
8. **Required tests.**
   1. `compare_replay_lists()` ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 10): equal
      lists; one rank (`W == 1`); all lists empty; one rank with an empty list; a call that one rank does not
      have; a call that only one rank has; two calls in different orders on two ranks; items of several cases
      that interleave in one mismatch step (the marks follow the order of `lists[i]`); a matching call that goes
      into `final` after a mismatch step; the calls of the cases of a step that are in `final` already keep their
      place; a case that gets a mark only because of the current call of another rank (HL50; the example of
      instance_a_6_5.md: 6.5.2); the reason only on the mark of the current call, and the
      mark of the current call first in a step (instance_a_6_3.md: 6.3.2); `ValueError` for empty `lists` and for a
      `call_id` that occurs two times.
   2. `calls_of_a()`: all ranks of A dumped all calls; some rank of A has no DUMPED for a call; some rank of A
      has CASE_CALLS_MISMATCH for a call; both for one call; the ranks in the second result in ascending order
      (RL100, HLS17 row 27); `ValueError` for empty `a_rank_calls`.
   3. `calls_not_found()`: the calls without a record come back in the order of `dumped_of_a`; a call that is in
      `recorded_calls`, also an open call, does not come back; a call of a case in `case_level_cases` does not
      come back; `ValueError` for a `call_id` that occurs two times.
   4. A call that A dumped and marked with CASE_CALLS_MISMATCH, and that B did not make: `calls_of_a()` does not
      put it into the list of A's calls, and `calls_not_found()` returns it
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 10; RL80).
   5. In a fresh interpreter: `import harness.replay_lists` loads no `torch`, no `xfuser` and no `pytest` module.
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `python -m pytest cpu/test_replay_lists.py` ([harness_tests.md](../harness_tests.md): 3.3).
   2. Checklist:
      1. the signatures, the fields and the `ValueError` rules agree with instance_a_6_2.md: 6.2, instance_a_6_4.md: 6.4;
      2. the order of the marks is the order of `lists[i]`;
      3. the bound of instance_a_6_2.md: 6.2.5.5 holds;
      4. no import of torch, xfuser, rank log code or pytest.
