# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 6. phase=after_run

See [instance_a_6.md](instance_a_6.md)

### 6.5 Limitations

1. The same final replay list on all ranks does not guarantee that the same code runs in the calls ([requirements_RL.md](requirements_RL.md): RL80).
2. A case can get CASE_CALLS_MISMATCH only because, in the same step, another rank has a call of another case as its
   current call, for example when one rank misses a call (RL80, [requirements_HL.md](requirements_HL.md): HL50). Example: the replay list of rank 0 is
   `[a1, a2, b1]`, and the replay list of rank 1 is `[a1, b1]`, where a1 and a2 are calls of case a, and b1 is a call
   of case b. Step 1 appends a1 to the final replay list. In step 2, the current calls are a2 and b1, so rank 0 marks
   a2 with the reason and b1 without it, and rank 1 marks b1 with the reason. Case b cannot pass, although it has no
   problem of its own.
3. **Default 10-minute NCCL process-group timeout**. xDiT initializes the default NCCL process group
   without passing `timeout=` ([parallel_state.py:278-283](../../../xfuser/core/distributed/parallel_state.py#L278-L283)),
   so PyTorch uses `default_pg_nccl_timeout` (10 minutes in torch 2.13), and `ProcessGroupNCCL::barrier()`
   [ignores `BarrierOptions.timeout`](_facts/torch-nccl-barrier-timeout.md). Therefore, if ranks wait in the
   pre-`after_run` barrier longer than 10 minutes (possible in B under its 20-minute `run` deadline, or in A when
   `duration_excluded` extends wall-clock run time past 10 minutes), the NCCL watchdog aborts waiting ranks as a crash
   before `Deadlines.run` expires. Addressing this is future work ([future_work/index.md](future_work/index.md)).
