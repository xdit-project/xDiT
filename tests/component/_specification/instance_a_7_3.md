# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 7. phase=replay

See [instance_a_7.md](instance_a_7.md)

### 7.3 Failures and the lock step

1. **Failure statuses** ([requirements_RL.md](requirements_RL.md): RL100). An `Exception` of these steps, and in B an audit issue, gives a failure status in place of the status of [instance_a_7_2.md](instance_a_7_2.md): 7.2.6 or 7.2.7:

   | RL100 step | Failure | Fidelity check | Replay of the inputs of A |
   |---|---|---|---|
   | 2 | An exception of `read_inputs()` or `read_outputs()` ([instance_a_7_4.md](instance_a_7_4.md): 7.4), for example for a missing file or a file that `torch.load()` rejects. | FIDELITY_READ_FAILED | REPLAY_READ_FAILED |
   | 2 | An exception of `cast_inputs_of_a()` ([instance_a_2_4.md](instance_a_2_4.md): 2.4). | - | REPLAY_CAST_FAILED |
   | 4 | An exception of the call or of the synchronization directly after it (RL65.1). In B, also an audit issue in the call, or an exception of the start or the stop of the dtype audit ([requirements_IB.md](requirements_IB.md): IB35). | FIDELITY_EXCEPTION | REPLAY_EXCEPTION |
   | 4 | An exception of `save_outputs()`, also `UnsupportedData` ([instance_a_5_4.md](instance_a_5_4.md): 5.4.4). Newly created partial files are unlinked (instance_a_5_4.md: 5.4.2). | - | REPLAY_WRITE_FAILED |

2. **Record.** The rank writes `status=<failure> case=<case_id> call=<call_id> reason=<type>: <message>
   traceback=<text>` when the failure occurs (RL100). `exception_texts()` gives the texts of the
   exception ([instance_a_2_7.md](instance_a_2_7.md): 2.7.2.1), as for CALL_EXCEPTION, with the same reasons ([instance_a_5_5.md](instance_a_5_5.md): 5.5.3). REPLAY_WRITE_FAILED also has `duration=<duration>` (instance_a_7_2.md: 7.2.4). The other failure statuses do not have it (RL75).
   If the call of step 4 has audit issues, `AuditIssues.combine()` gives the two texts (instance_a_2_4.md: 2.4.4.3): the text and the traceback of the issues, or, if there is also an exception, `<type>: <message>; <audit text>` with the traceback of the exception.
3. **Order after a failure.**
   1. The record comes first. In instance_a_7_2.md: 7.2.4, it comes before the restore of the random-number states (instance_a_7_2.md: 7.2.4).
   2. Directly after the record, the rank synchronizes the device (RL65.2). If this synchronization raises, the rank
      calls `end_with_exception(err, writer)` with its exception (instance_a_2_7.md: 2.7.2), which ends the rank with exit code 1.
      Reason for the record before the synchronization: a synchronization on a broken device can also hang, and the
      record must exist also then (RL65, rationale).
   3. In a replay of the inputs of A, once RL65.2 confirms the device is healthy (and after RNG restoration in instance_a_7_2.md: 7.2.4),
      the rank calls `dumped_call_settled()` (instance_a_2_4.md: 2.4). If RL65.2 ended the rank on a broken device, [requirements_TD.md](requirements_TD.md): TD150 deletes
      B's remaining DUMPED files after B ends.
   4. Then the procedure continues. After a failure in instance_a_7_2.md: 7.2.2, it skips instance_a_7_2.md: 7.2.4 and runs instance_a_7_2.md: 7.2.3, 7.2.5. After a failure
      in instance_a_7_2.md: 7.2.4, it runs instance_a_7_2.md: 7.2.5. It does not run instance_a_7_2.md: 7.2.6-7.2.7. Thus all ranks keep the lock step (RL100).
4. **The synchronizations of instance_a_7_2.md: 7.2.3, 7.2.5** (RL65.4). If one of them raises, the rank adds the note
   `in step <3 or 5> of the <fidelity check or replay of the inputs of A> of the call <call_id> of the case <case_id> (RL65.4)`
   to the exception with `add_note()`, and calls `end_with_exception(err, writer)` (instance_a_2_7.md: 2.7.2). Reason for the note:
   as in [instance_a_5_6.md](instance_a_5_6.md): 5.6.2.1. If the call has no failure status, it is open, so the launcher gives it CRASHED (TD120.2.2).
   The rationale of RL65 requires this for an asynchronous error of the reads or the cast of instance_a_7_2.md: 7.2.2.
5. **Defects.** Each other exception of instance_a_7.md: 7 ends the rank through the top level of instance_a_2_7.md: 2.7.2, with the record
   `exception=` and exit code 1, and the launcher gives CRASHED to the open call, if there is one (TD120.2.2). Examples:
   an exception of a barrier, of the get or the set of the random-number states ([instance_a_7_6.md](instance_a_7_6.md): 7.6), of `replay_target()`, of
   `data_file_name()`, of `alignment_warnings()` ([instance_a_7_5.md](instance_a_7_5.md): 7.5.4), of `dumped_call_settled()`, `open_audit_issues()` or `close_audit_issues()` (instance_a_2_4.md: 2.4.2) or of `compare_outputs()`, and each
   `BaseException` that is not an `Exception`. An error of a write of the rank log ends the rank at once ([instance_a_2_5.md](instance_a_2_5.md): 2.5.6). Reason: RL100 gives failure statuses only to the read, the cast, the call with the dtype audit of B around it (IB35), and the save. The other steps run no
   code of the component, so their exceptions come from a defect of the harness or from the environment ([requirements_IA.md](requirements_IA.md): IA80).
