# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 7. phase=replay

After `after_run_phase()` returns and all ranks pass the end-of-`after_run` barrier ([instance_a_6.md](instance_a_6.md): 6, [requirements_RL.md](requirements_RL.md): RL80, RL90), the rank
writes `phase=replay` with `start_phase("replay")` (RL20). Then
`replay_phase(lists, capture, tracker, points, writer, instance, config_dir, rank)` of `harness/replay.py` does the
steps of [instance_a_7_1.md](instance_a_7_1.md): 7.1:

- `lists` is the 3-tuple `(final, calls, not_appropriate)` of [instance_a_6_1.md](instance_a_6_1.md): 6.1.8: the final replay list, the list of A's
  calls, and the map from each call for CALL_A_NOT_APPROPRIATE to `(missing_dumped_ranks, mismatched_ranks)` ([instance_a_6_4.md](instance_a_6_4.md): 6.4.2.1);
- `capture` is the capture with its state after the run ([instance_a_5_8.md](instance_a_5_8.md): 5.8);
- `tracker` is the `CallTracker` that `run_phase()` returns ([instance_a_5_1.md](instance_a_5_1.md): 5.1.5);
- `points` is the object of the extension points ([instance_a_2_4.md](instance_a_2_4.md): 2.4), and `writer` is the writer of the rank log ([instance_a_2_5.md](instance_a_2_5.md): 2.5);
- `instance` and `config_dir` are fields of the rank input ([instance_a_2_2.md](instance_a_2_2.md): 2.2.3), and `rank` is `int(LOCAL_RANK)`.

The rank is still inside the `torch.inference_mode()` block of [instance_a_2_6.md](instance_a_2_6.md): 2.6.1.4, so the replays, with the reads and the casts of RL100.2, run under `torch.inference_mode()` (RL90). Only the call `target(*args, **kwargs)` in RL100.4 enters `points.model_execution_context()` ([instance_a_7_2.md](instance_a_7_2.md): 7.2.4), so B's dtype audit ([requirements_IB.md](requirements_IB.md): IB30) checks component execution without seeing harness data-file reads, casts, barriers, saves, or comparisons. When `replay_phase()` returns, the rank continues with [instance_a_8.md](instance_a_8.md): 8.1.

**Deadlines.** phase=replay has no phase deadline ([requirements_TD.md](requirements_TD.md): TD100.1, TD100.2). The deadline `call` (TD100.3) runs from
PRE_FIDELITY or PRE_REPLAY to the record that ends the procedure of the call (instance_a_7_2.md: 7.2.8): FIDELITY_PASSED,
FIDELITY_FAILED, REPLAYED or a failure status ([instance_a_7_3.md](instance_a_7_3.md): 7.3). TD100.4 (`since_last_record`) applies to all other steps,
for example to the synchronization of RL65.2 and to the synchronizations and the barriers of RL100.3 and RL100.5 after
a failure status, to CALL_A_NOT_APPROPRIATE, and to the deletions of RL120. Do not configure `since_last_record` smaller
than `call` ([test_definition_6.md](test_definition_6.md): 6.4), or a rank waiting under `since_last_record` can
time out while peer ranks legitimately execute under `call`. The records of this phase have no `duration_excluded`
(instance_a_2_5.md: 2.5.4.2).

### 7.1 Steps of the phase

See [instance_a_7_1.md](instance_a_7_1.md)

### 7.2 Procedure for one call

See [instance_a_7_2.md](instance_a_7_2.md)

### 7.3 Failures and the lock step

See [instance_a_7_3.md](instance_a_7_3.md)

### 7.4 Reads of the data files

See [instance_a_7_4.md](instance_a_7_4.md)

### 7.5 Alignment check ([requirements_FD.md](requirements_FD.md): FD30.4)

See [instance_a_7_5.md](instance_a_7_5.md)

### 7.6 Random-number states

See [instance_a_7_6.md](instance_a_7_6.md)

### 7.7 Comparison of the outputs

See [instance_a_7_7.md](instance_a_7_7.md)

### 7.8 Limitations

See [instance_a_7_8.md](instance_a_7_8.md)
