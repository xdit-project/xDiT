# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 6. phase=after_run

See [instance_a_6.md](instance_a_6.md)

### 6.4 Variant of B

`InstanceB` of `harness/instance_b.py` does the work of B in [requirements_RL.md](requirements_RL.md): RL80 at two extension points ([instance_a_2_4.md](instance_a_2_4.md): 2.4).
Reasons for two extension points: RL80 requires one gather, so B needs one place before the gather, for the data that
it shares, and one place after it, for the lists that it computes from the gathered data. A has no data of its own
for these places, so its methods return `(None, None)` and an empty `ListsOfA`.

1. **`after_run_shared(rank) -> tuple[object, object]`.** B reads the rank log of rank `rank` of A with `read_records()`
   ([files_new_4.md](files_new_4.md): 4.1). The path of the file is `config_dir` joined with `rank_log_name("A", rank)`
   of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases).
   1. B takes the records whose `record.get("status")` is `"DUMPED"` or `"CASE_CALLS_MISMATCH"`. It raises `ValueError` if `"call"` or `"case"` of such a record is absent or not a `str`,
      or if two DUMPED records have the same call identifier. It collects the `(record["call"], record["case"])` pairs of the DUMPED records in file order as `local_state`
      (so rank `rank`'s log of A is read once and `case_id` stays local instead of going into the gather). It also
      collects the call identifiers of the CASE_CALLS_MISMATCH records. The method
      returns `((dumped_call_ids, mismatched_call_ids), dumped_pairs)` as `(shared_value, local_state)`.
   2. If A was killed while it wrote a record, after it dumped one or more calls ([requirements_TD.md](requirements_TD.md): TD115), its rank log can have a truncated line. `read_records()` skips this line (files_new_4.md: 4.2). It raises for a missing file, an I/O error and each other line that is not a record. If the read fails, the method
      raises, and the rank ends as a crash (instance_a_2_4.md: 2.4.2). A and B have the same N ([requirements_IB.md](requirements_IB.md): IB10, [requirements_HL.md](requirements_HL.md): HL120; [instance_b_new.md](instance_b_new.md): 6.1 gives an exception), and the launcher of
      A creates each rank log of A that a rank of A did not create (RL10). Thus the file of rank `rank` of A exists if the launcher of A finished this work, or if each rank of A completed in a run without the launcher.
2. **`lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases)`.** B calls two
   pure functions of `replay_lists.py` and returns `ListsOfA(calls, not_appropriate, not_found)`:
   1. `calls_of_a(final_replay_list: list[str], a_rank_calls: list[tuple[list[str], list[str]]]) -> tuple[list[str], dict[str, tuple[list[int], list[int]]]]`,
      with `gathered_shared` as `a_rank_calls`: `a_rank_calls` must have at least one rank (`len(a_rank_calls) >= 1`;
      reason: `N >= 1` per HL120, avoiding vacuous truth in `all(...)`); if empty, the function raises `ValueError`.
      `a_rank_calls[r]` is `(dumped_ids, mismatched_ids)` of rank r of A; the function converts each rank's lists to
      `set`s, so that each membership check takes constant time. The first result is the list of A's calls: the calls of `final_replay_list` that are in
      `dumped_ids` and not in `mismatched_ids` for every rank r of A, in the order of `final_replay_list` (RL80;
      [index.md](index.md): 3.4.2.2). The second result maps each other call of
      `final_replay_list`, in its order, to `(missing_dumped_ranks, mismatched_ranks)` — the ranks of A without DUMPED
      for the call and the ranks of A with CASE_CALLS_MISMATCH for the call, each in ascending order. [instance_a_7.md](instance_a_7.md): 7 writes
      CALL_A_NOT_APPROPRIATE for these calls, and its `reason=` names these ranks (RL100, [requirements_HLS.md](requirements_HLS.md): HLS17.27).
   2. `calls_not_found(dumped_of_a: list[tuple[str, str]], recorded_calls: set[str], case_level_cases: set[str]) -> list[tuple[str, str]]`,
      with `local_state` as `dumped_of_a` (validating unique `call_id`s with `ValueError`). The result is the items of
      `dumped_of_a` whose call identifier is not in `recorded_calls` and whose case identifier is not in
      `case_level_cases`, in the order of `dumped_of_a`. This checks all DUMPED records of rank `rank` of A regardless
      of whether A later marked a call CASE_CALLS_MISMATCH. The case identifier comes from the DUMPED
      record of A, because the call-to-case map of B has no entry for such a call (RL80).
3. **Inputs of item: 6.4.2.2.**
   1. A call without a record in the rank log of B is a call identifier that is not a key of the call-to-case map:
      the rank adds each call to the map before it writes its ABOUT_TO_START ([instance_a_5_2.md](instance_a_5_2.md): 5.2.3.2), and each other record
      of a call follows ABOUT_TO_START (HLS17). Thus a call that stays open in B ([instance_a_8.md](instance_a_8.md): 8.4.2) has a record and gets
      no CALL_A_NOT_FOUND.
   2. When the rank is in phase=after_run, the case-level statuses in its rank log are UNRESOLVABLE_PATH and
      NOT_REACHED (HLS15.2). The launcher writes FAILED_TO_START and the case-level UNSUPPORTED only after the
      instance ends (TD120; HLS17.21-HLS17.22).
4. The list of A's calls is the same on all ranks of B, because `final_replay_list` and `gathered_shared` are the same
   on all ranks (RL80).
5. Calls that any rank of A marked with CASE_CALLS_MISMATCH are excluded from the list of A's calls, so B does not
   replay potentially divergent cross-rank inputs from A through collectives and risk crashing or hanging subsequent
   healthy cases. When such a call is in B's final replay list, it receives CALL_A_NOT_APPROPRIATE
   after its fidelity check ([instance_a_7_1.md](instance_a_7_1.md): 7.1.1.1).
6. `ListsOfA` is a dataclass of `replay_lists.py` with the fields `calls: list[str]`, `not_appropriate: dict[str,
   tuple[list[int], list[int]]]` and `not_found: list[tuple[str, str]]`. `extension_points.py` uses it in the signature
   of `lists_of_a()`, and the rank imports `extension_points.py` before `process_setup()` ([instance_a_2_3.md](instance_a_2_3.md): 2.3.3). Thus
   `replay_lists.py` imports no torch.
7. Reason for three pure functions and not one function with the inputs of B: A has no value for the inputs that
   only B has, for example the DUMPED records of A. Each function has one task, so its tests stay small.
