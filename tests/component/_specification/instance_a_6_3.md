# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 6. phase=after_run

See [instance_a_6.md](instance_a_6.md)

### 6.3 CASE_CALLS_MISMATCH records

1. For each mark of `comparison.marks[rank]`, in order, the rank writes
   `status=CASE_CALLS_MISMATCH case=<case_id> call=<call_id>`, adding `reason=<reason>` when `mark.reason is not None`
   and omitting the `reason=` field (not writing `reason=null`) when `mark.reason is None` ([requirements_RL.md](requirements_RL.md): RL80, [requirements_HLS.md](requirements_HLS.md): HLS17.20). A rank
   writes only the marks of its own calls (RL80).
2. In each step of [instance_a_6_2.md](instance_a_6_2.md): 6.2.3.2, the mark of the current call of the rank comes first, with the reason. The other
   marks of the step follow without a reason, in the order of the replay list of the rank.
3. Each marked call has DUMPED, because it is in the replay list ([instance_a_5_2.md](instance_a_5_2.md): 5.2.4.4). After each record, the rank calls
   `dumped_call_settled()` ([instance_a_6_1.md](instance_a_6_1.md): 6.1.5). In B, this deletes the data files of the call (RL120).
4. CASE_CALLS_MISMATCH settles the call in A and in B (HLS16, HLS17.20). The call gets no fidelity check and, in
   B, no replay of the inputs of A. Its case cannot pass.
