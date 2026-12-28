# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 7. phase=replay

See [instance_a_7.md](instance_a_7.md)

### 7.1 Steps of the phase

`replay_phase()` does these steps in this order. The case of each call comes from the call-to-case map ([instance_a_5_8.md](instance_a_5_8.md): 5.8.1.2): each call of `final` is in the replay list of the rank ([instance_a_6_2.md](instance_a_6_2.md): 6.2.2.1), and `calls` is a part of `final`
([instance_a_6_4.md](instance_a_6_4.md): 6.4.2.1).

1. **Fidelity checks** ([requirements_RL.md](requirements_RL.md): RL90, [requirements_IA.md](requirements_IA.md): IA40). For each call of `final`, in its order, the rank runs the procedure of [instance_a_7_2.md](instance_a_7_2.md): 7.2
   as a fidelity check.
   1. **CALL_A_NOT_APPROPRIATE** (RL100, [requirements_HLS.md](requirements_HLS.md): HLS17.27). If the call is a key of `not_appropriate`,
      directly after the procedure and before the procedure of the next call:
      1. the rank writes `status=CALL_A_NOT_APPROPRIATE case=<case_id> call=<call_id> reason=<reason>`. The procedure
         ends with the status of instance_a_7_2.md: 7.2.6, or with the barrier of instance_a_7_2.md: 7.2.5 when a failure status replaced instance_a_7_2.md: 7.2.6 ([instance_a_7_3.md](instance_a_7_3.md): 7.3.3.4), so the record comes at the place that RL100 gives. `<reason>` names the ranks of A without DUMPED
         and/or with CASE_CALLS_MISMATCH from `not_appropriate[call_id]`, in the format of this example:
         `RL100: ranks of A without DUMPED: 0, 2; ranks of A with CASE_CALLS_MISMATCH: 1` (omitting an empty part);
      2. then the rank calls `dumped_call_settled(call_id, capture.dumped_paths(call_id))` ([instance_a_2_4.md](instance_a_2_4.md): 2.4).
2. **Replays of the inputs of A** (RL90). Then, for each call of `calls`, in its order, the rank runs the procedure of
   instance_a_7_2.md: 7.2 as a replay of the inputs of A. The record that ends the procedure, REPLAYED or a failure status, settles
   the call (HLS17.11-HLS17.15). The rank calls `dumped_call_settled(call_id, capture.dumped_paths(call_id))` directly
   after REPLAYED (instance_a_7_2.md: 7.2.7), or after RL65.2 synchronization (and RNG restoration in instance_a_7_2.md: 7.2.4) on a failure status
   (instance_a_7_2.md: 7.2.4, instance_a_7_3.md: 7.3.3.3).
3. **Lock step** (RL100). All ranks run the same procedures in the same order. `final` (instance_a_6_2.md: 6.2.5.1), `calls`
   (instance_a_6_4.md: 6.4.4) and `not_appropriate` come from the data that all ranks gather in [instance_a_6_1.md](instance_a_6_1.md): 6.1.3, so they are the same
   on all ranks. Thus all ranks run the same barriers of instance_a_7_2.md: 7.2.3, 7.2.5.
4. **A.** In A, `calls` is `[]` and `not_appropriate` is `{}` (instance_a_6_1.md: 6.1.6), so A runs only the fidelity checks,
   without a check of the instance (instance_a_2_4.md: 2.4.1).
5. **The fidelity check override flag** (IA50). The rank does not read the flag. The flag changes only the outcome,
   which the pytest part gives ([requirements_PM.md](requirements_PM.md): PM40, PM80). B replays the inputs of A also for a call whose fidelity check gave
   FIDELITY_FAILED or a failure status, because the result of the fidelity check does not decide which calls a rank
   replays (RL90).
6. **The data files of B.** The fidelity check of a call in B reads the files of the DUMPED record of the call. They
   stay until the call settles (RL120): a call of `calls` settles in its replay of the inputs of A, and a key of
   `not_appropriate` settles with CALL_A_NOT_APPROPRIATE, both after its fidelity check.
