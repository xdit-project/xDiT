# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 6. phase=after_run

See [instance_a_6.md](instance_a_6.md)

### 6.1 Steps of the phase

`after_run_phase(capture, unresolvable_cases, points, writer, rank, world_size)` of `after_run.py` gets, in this order, the capture with its state after the run ([instance_a_5_8.md](instance_a_5_8.md): 5.8), the `set[str]` of case identifiers of
the UNRESOLVABLE_PATH records ([instance_a_5_1.md](instance_a_5_1.md): 5.1.5), the object of the extension points ([instance_a_2_4.md](instance_a_2_4.md): 2.4), the writer of the rank
log ([instance_a_2_5.md](instance_a_2_5.md): 2.5), the rank number `int(LOCAL_RANK)`, and W ([instance_a_2_6.md](instance_a_2_6.md): 2.6.1.2). It does these steps in this order:

1. **NOT_REACHED** ([requirements_RL.md](requirements_RL.md): RL80, [requirements_IA.md](requirements_IA.md): IA30, [requirements_HLS.md](requirements_HLS.md): HLS17.19). For each case of the unseen cases set (instance_a_5_8.md: 5.8.1.1), in the order
   of `cases`, the rank writes `status=NOT_REACHED case=<case_id>`. A case with UNRESOLVABLE_PATH is not in this set
   (instance_a_5_1.md: 5.1.1), so it gets no NOT_REACHED (RL60).
2. **What the rank shares.** `replay_items` is the replay list (instance_a_5_8.md: 5.8.1.3) as a list of `(call_id, case_id)`
   tuples, with the case identifier from the call-to-case map (RL60.1, RL80). `local_shared, local_state =
   points.after_run_shared(rank)` (instance_a_2_4.md: 2.4): `(None, None)` in A, and in B the DUMPED/CASE_CALLS_MISMATCH data of
   [instance_a_6_4.md](instance_a_6_4.md): 6.4.1.
3. **Gather** (RL80). The rank calls `torch.distributed.all_gather_object(gathered, (replay_items, local_shared))` once,
   with the default process group (whose rank numbers and world size W were verified in [instance_a_4.md](instance_a_4.md): 4.3). `gathered` is a
   list of W items `None`. After the call, `gathered[i]` is the pair of rank i.
   1. Reason for one pair: RL80 requires one `all_gather_object()` call, also in B.
   2. Reason for the default process group: the contract of the runner initializes it, and it holds all ranks of the
      instance ([instance_a_2_2.md](instance_a_2_2.md): 2.2.6.1.3). xDiT also makes other groups ([instance_a_2_8.md](instance_a_2_8.md): 2.8.2.3), but a fake runner has only the
      default group.
   3. `all_gather_object()`
      ([distributed_c10d.py:3439](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L3439-L3439),
      torch 2.13) chooses the tensor device with `_get_object_coll_device(group)`
      ([distributed_c10d.py:3500-3501](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L3500-L3501),
      [distributed_c10d.py:865-928](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L865-L928))
      and packs each object into a `uint8` payload tensor and an `int64` size tensor with pickle in
      `_object_to_tensor()`
      ([distributed_c10d.py:3402-3421](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L3402-L3421)),
      moving both tensors to that device
      ([distributed_c10d.py:3410](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L3410-L3410),
      [distributed_c10d.py:3420](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L3420-L3420)).
      For a single-backend NCCL group, `_get_object_coll_device()` returns `"cuda"`
      ([distributed_c10d.py:913-915](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L913-L915)),
      so the tensors go to `torch.cuda.current_device()`, which the runner sets by the end of `initialize()`
      (instance_a_2_2.md: 2.2.6.1.3; the xDiT runner sets it at
      [parallel_state.py:271](../../../xfuser/core/distributed/parallel_state.py#L271-L271)). For `gloo` (or when `cpu`
      is among multiple backends,
      [distributed_c10d.py:921-925](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L921-L925)),
      it returns `"cpu"`, so the tensors stay on the CPU (instance_a_2_8.md: 2.8.2.2). A probe with torch 2.13, `gloo` and 2 ranks
      on the CPU, inside `torch.inference_mode()`, gathered lists of tuples of `str`, and the tuples stayed tuples.
4. **Comparison.** `comparison = compare_replay_lists([pair[0] for pair in gathered])` ([instance_a_6_2.md](instance_a_6_2.md): 6.2).
5. **CASE_CALLS_MISMATCH.** For each `mark` of `comparison.marks[rank]`, in order, the rank writes the record of
   [instance_a_6_3.md](instance_a_6_3.md): 6.3 and then calls `dumped_call_settled(mark.call_id, capture.dumped_paths(mark.call_id))` (instance_a_2_4.md: 2.4, instance_a_5_8.md: 5.8).
6. **Lists of A.** The rank calls `lists = points.lists_of_a(comparison.final, [pair[1] for pair in gathered],
   local_state, recorded_calls, case_level_cases)` (instance_a_2_4.md: 2.4):
   1. `recorded_calls` is the set of the keys of the call-to-case map (instance_a_5_8.md: 5.8.1.2);
   2. `case_level_cases` is the set of the case identifiers of the UNRESOLVABLE_PATH and NOT_REACHED records of the
      rank (instance_a_6_4.md: 6.4.3.2).

   In A, `lists` is `ListsOfA([], {}, [])`. instance_a_6_4.md: 6.4.2 gives the result in B.
7. **CALL_A_NOT_FOUND** (RL80, HLS17.26). For each `(call_id, case_id)` of `lists.not_found`, in its order, the
   rank writes `status=CALL_A_NOT_FOUND case=<case_id> call=<call_id>`. These are the last records of the phase
   (RL80). These calls have no DUMPED in B, so the rank calls no `dumped_call_settled()` for them.
8. **Result.** `after_run_phase()` returns the 3-tuple `(comparison.final, lists.calls, lists.not_appropriate)`, and
   `main()` waits in the end-of-`after_run` barrier before writing `phase=replay` and giving the tuple to [instance_a_7.md](instance_a_7.md): 7.
   `lists.not_found` was already consumed in item: 6.1.7, so it is not passed to instance_a_7.md: 7. [instance_a_7_1.md](instance_a_7_1.md): 7.1 runs the fidelity
   checks over `comparison.final` (RL90, RL100), replays the inputs of A over `lists.calls`, and writes
   CALL_A_NOT_APPROPRIATE for the keys of `lists.not_appropriate`, not for the calls that are missing in `lists.calls`.
   Thus A, with the empty `ListsOfA` of item: 6.1.6 (`[]` and `{}`), replays no inputs of A and writes no
   CALL_A_NOT_APPROPRIATE, without a check of the instance (instance_a_2_4.md: 2.4.1).
9. **Warnings.** None of the records of this phase carry warnings:
   1. `NOT_REACHED` is a case-level status, so it has no `warnings=` field ([requirements_FD.md](requirements_FD.md): FD30.6 defines `warnings=` only on
      call-level status records).
   2. `CASE_CALLS_MISMATCH` carries no warnings because the call's warning list was emptied after its `DUMPED` record
      ([instance_a_5_2.md](instance_a_5_2.md): 5.2.4, FD30.6) and this phase adds no warning.
   3. `CALL_A_NOT_FOUND` carries no warnings because the call never ran in B and thus collected no warnings.

   Thus none of these records has the key `warnings` ([files_new_2.md](files_new_2.md): 2.4).
10. **Errors.** An exception of these steps ends the rank as a crash (instance_a_2_4.md: 2.4.2, [instance_a_2_7.md](instance_a_2_7.md): 2.7.2, IA80), for example an
    exception of the gather, of the read of instance_a_6_4.md: 6.4.1 or of `dumped_call_settled()`. A rank that hangs, for
    example in the gather or in the end-of-`after_run` barrier, misses the deadline `after_run`, and the instance ends
    as a hang ([requirements_TD.md](requirements_TD.md): TD120.2). No rank opens `PRE_FIDELITY` before all ranks reach this barrier. If the instance ends before that, a call can
    be open only from phase=run in the case of [instance_a_8.md](instance_a_8.md): 8.4.2 (a non-`Exception` `BaseException` caught by the
    pipeline). Thus the launcher gives CRASHED or HANGED only to such a call (TD120.2.2), and FAILED_TO_START to the
    cases of TD120.2.3, for example a case with a DUMPED call without CASE_CALLS_MISMATCH, or an unseen case without a
    record when the rank ends before its NOT_REACHED record. After the barrier, a rank can open `PRE_FIDELITY` before another rank writes `phase=replay`. If the instance ends then, TD120.2.2 also applies to this open call.
