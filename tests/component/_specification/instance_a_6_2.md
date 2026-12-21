# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 6. phase=after_run

See [instance_a_6.md](instance_a_6.md)

### 6.2 Comparison of the replay lists

`compare_replay_lists(lists: list[list[tuple[str, str]]]) -> Comparison` of `harness/replay_lists.py` is a pure
function: it uses only its argument, and it uses no torch, no rank log and no process group.

1. **Input.** `lists` must have at least one rank (`len(lists) >= 1`; reason: `N >= 1` per [requirements_HL.md](requirements_HL.md): HL120, and guarding empty
   `lists` prevents vacuous-truth bugs in `all(...)`) and each `lists[i]` must contain no duplicate `call_id`;
   violating either rule raises `ValueError`. `lists[i]` is the list of the `(call_id, case_id)` items of rank i, in
   the order of its replay list.
2. **Output.** `Comparison` and `Mark` are dataclasses of `harness/replay_lists.py`. `Comparison(final, marks)` has:
   1. `final: list[str]`: the final replay list ([index.md](index.md): 3.4.2.1), as call identifiers in the
      order in which the steps of item: 6.2.3 add them. On each rank, the case of a call of `final` comes from the
      call-to-case map of the rank ([instance_a_5_8.md](instance_a_5_8.md): 5.8.1.2).
   2. `marks: list[list[Mark]]`: for each rank i, the CASE_CALLS_MISMATCH marks of the calls of `lists[i]`, in the
      order in which rank i writes them ([instance_a_6_3.md](instance_a_6_3.md): 6.3). `Mark` has the fields `call_id: str`, `case_id: str`, and
      `reason: str | None`.
3. **Steps** ([requirements_RL.md](requirements_RL.md): RL80). The function runs the steps of RL80 on the lists of all ranks. At the start of each step, the
   current call of rank i is the first item of `lists[i]` that is not in `final` and has no mark (if no such item
   exists, rank i has no current call). If no rank has a current call, the steps end and the function returns.
   Otherwise:
   1. If each rank has a current call and all current calls have the same call identifier, the function appends this
      call identifier to `final`.
   2. Otherwise, for each rank i, the function marks the current call of rank i, if it exists, with the reason of
      item: 6.2.4. Then it marks, without a reason, each other item of `lists[i]` that is not in `final`, has no mark, and
      has the case identifier of the current call of some rank, in the order of `lists[i]`.

   item: 6.2.3.1 compares only the call identifiers (RL80). The case identifiers select the items that item: 6.2.3.2 marks. When
   every list in `lists` is empty, the loop ends immediately before item: 6.2.3.1 and returns
   `Comparison([], [[] for _ in lists])`.
4. **Reason.** `RL80: the current calls of the ranks differ: rank 0: <call_id>; rank 1: no current call; ...`, with
   one part for each rank, in the order of the ranks (RL80). All marks with a reason in one step have the same text. A
   call identifier contains no space and no `;` ([requirements_CP.md](requirements_CP.md): CP30, CP100), so the separators and the text `no current call` cannot
   be part of a call identifier.
5. **Properties.** The implementation and its tests rely on them:
   1. Each rank gets the same `final` and the same `marks`, because the function uses only the gathered lists (RL80).
   2. Each item of each list ends either in `final` or with exactly one mark. A call identifier occurs at most once
      in a list (CP100), so `final` gets no call identifier twice.
   3. Each step appends a call to `final` or marks at least one item, so the function ends after at most as many
      steps as the lists have items in total.
   4. A step of item: 6.2.3.2 marks, on all ranks, each item of the cases of its current calls that is not in `final`.
      Thus the current calls of a later step belong to other cases, and each case takes part in at most one step of
      item: 6.2.3.2.
   5. Because item: 6.2.3.2 marks a rank's non-current items of the step's cases in the order of `lists[i]`, an
      implementation that indexes each rank's items by case identifier must emit those items in ascending index order
      within `lists[i]` (for example, by merging or sorting the index lists of the step's cases for that rank), not
      case by case: walking a per-case index case by case emits marks grouped by case when multiple cases interleave
      in `lists[i]`. With one advancing position per list and a per-rank case index, each case enters at most one
      mismatch step and each item is marked at most once, so total work (including inspecting all W ranks and
      constructing the `reason` string in each mismatch step) is bounded by `O(W * (C + 1) + M * (1 + log W))` when
      merging per-case index lists, or `O(W * (C + 1) + M * (1 + log M))` when sorting them, where W is the number of
      ranks, M is the total number of items across all lists, and C is the number of distinct cases.
   6. The first mark of a rank has a reason. In a step of item: 6.2.3.2, a rank without a current call has no item that is
      not in `final` and has no mark, so the step marks no item of that rank. In a step that marks items of a rank,
      the mark of its current call comes first. Thus the first CASE_CALLS_MISMATCH record of a rank names the first
      call of the rank that differed (RL80).
6. **Reason for a pure function.** The comparison has many edge cases, and a pure function lets the tests of the
   harness check them without ranks and without `torch.distributed`. For the same reason, `replay_lists.py` holds
   only pure functions, and the steps with the gather and the records are in `after_run.py`.
