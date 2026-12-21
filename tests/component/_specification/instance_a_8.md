# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 8. phase=cleanup and the end of the rank

1. **Barrier.** After its last record of phase=replay (and in B also after the deletions of [requirements_RL.md](requirements_RL.md): RL120), the rank waits in
   `torch.distributed.barrier()` on the default process group for all ranks of the instance (RL125). The rank is still
   in phase=replay, so [requirements_TD.md](requirements_TD.md): TD100.4 (`since_last_record`) applies while it waits. Then it writes `phase=cleanup` (RL125).
   The deadline is `cleanup` (TD100.1, TD100.2).
   1. Reason for the barrier: without it, a crash or an exit of one rank in the cleanup can make torchrun stop
      another rank before that rank logs its last status of phase=replay. RL100.5 is the last barrier of a call,
      and the statuses of [instance_a_7_2.md](instance_a_7_2.md): 7.2.6-7.2.7 and CALL_A_NOT_APPROPRIATE come after it. The call of the stopped rank would
      then get CRASHED, or its case FAILED_TO_START (TD120.2), although the call did nothing wrong.
   2. Reason for the barrier before `phase=cleanup`: if a rank hangs in its last step of phase=replay, the other ranks
      wait under TD100.4. The launcher then gives HANGED to any open call of the rank that hangs (or FAILED_TO_START to
      a case with a pending call, for example if the hang occurs before CALL_A_NOT_APPROPRIATE), and the reason of the
      instance-level HANGED does not name the deadline `cleanup`.
   3. The barrier runs outside `model_execution_context()`, so the dtype audit of B ([requirements_IB.md](requirements_IB.md): IB30) does not see the tensors of
      the barrier.
2. The rank calls `runner.cleanup()`, as `main()` does at its end
   ([runner.py:214](../../../xfuser/runner.py#L214-L214)). `cleanup()` resets the compiler, synchronizes the device,
   deletes the reference of the runner to the pipeline, releases the device caches, and destroys the distributed
   state ([runner.py:154-164](../../../xfuser/runner.py#L154-L164)). The modules of the pipeline stay in memory,
   because the tables of the rank keep strong references to the objects of the listed paths, and the interceptions
   stay installed until the rank ends ([component_paths_3.md](component_paths_3.md): 3.3 and [component_paths_5.md](component_paths_5.md): 5.1). This is
   harmless, because the process ends next.
3. Then the rank writes `finished=true` (RL130), and `main()` returns 0. `end_rank(0, writer)` closes the rank log and
   ends the process ([instance_a_2_7.md](instance_a_2_7.md): 2.7).
4. **A crash or a hang in the cleanup.** The barrier of item: 8.1 makes sure that each rank has written all its records
   of phase=replay before any rank starts the cleanup. At that time, no call of a rank is pending, and the rank has
   no open call from the rank program:
   1. each call that a rank dumped gets a settled status in phase=after_run or in phase=replay: CASE_CALLS_MISMATCH
      (RL80), or a status of the fidelity check in A, or in B a status of the replay of the inputs of A or
      CALL_A_NOT_APPROPRIATE (RL100);
   2. a call can stay open only when an exception that is not an `Exception`, for example `KeyboardInterrupt`, passes
      the interception without `call_ended()`, and code of the pipeline catches it
      (component_paths_5.md: 5.5.6). Its ABOUT_TO_START is then the last status, and
      the case cannot pass anyway ([requirements_HLS.md](requirements_HLS.md): HLS17.1).

   Thus after a crash or a hang in the cleanup, the launcher appends the instance-level CRASHED or HANGED (TD120.2),
   which gives no outcome by itself (HLS15.3), and appends a call-level status only to an open call of item: 8.4.2. The
   case fixtures issue the warning of [requirements_PM.md](requirements_PM.md): PM85 for the instance-level status (RL125).
5. **After `finished=true`.** Only the end of the Python process is left. A phase deadline ends at `finished=true`,
   so only TD100.4 applies (TD100). If a rank does not exit, the launcher kills it after this deadline. A nonzero exit
   code or a kill after `finished=true` in all N rank logs is a normal end (TD120.3).
