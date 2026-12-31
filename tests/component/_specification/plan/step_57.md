# Step 57: Post-instance log processor (RL10, TD120, TD125, TD150)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `code`. Implement what the launcher does with the rank logs after the instance ends: the
   check of the world sizes, the creation of missing rank logs, the `started=false` records, the records of TD120 ([requirements_TD.md](../requirements_TD.md)),
   the check of TD125, and after B the deletion of TD150.
2. **Prerequisites.** Steps 02 (`rank_log_name()`), 13 (E13.1, E13.2, E13.4: the keys, the value types and the
   field `warnings` of the records that this step makes), 15 (the tests make rank logs with the writer), 36
   (E36.1-E36.5), 37 (reader, record model and append helper), 52 (E52.3, E52.5, E52.9, Q57.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/post_run.py` (suggested).
   2. `<harness tests>/test_post_run.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL120 ([requirements_HL.md](../requirements_HL.md)), RL10 ([requirements_RL.md](../requirements_RL.md)), RL30, RL40, RL120, RL125, RL130, TD120,
      TD125, TD140, TD150, HLS15 ([requirements_HLS.md](../requirements_HLS.md)), HLS16, HLS17 rows 16, 17, 21, 22, 24 and 25, HLS30.
   2. Up-to-date specification: [index.md](../index.md): 4.4.3; [instance_a_2_7.md](../instance_a_2_7.md): 2.7.4, [instance_a_3_4.md](../instance_a_3_4.md): 3.4.4, [instance_a_5_8.md](../instance_a_5_8.md): 5.8.3, [instance_a_8.md](../instance_a_8.md): 8.4-8.5, [instance_a_9.md](../instance_a_9.md): 9.3, [instance_a_10.md](../instance_a_10.md): 10.2, [files_new_2.md](../files_new_2.md): 2, [files_new_4.md](../files_new_4.md): 4, [files_new_5.md](../files_new_5.md): 5.
   3. Handover notes: [su_processes.md](../../su_processes.md): 6, 10, 13, 14.1; [su_statuses.md](../../su_statuses.md): 9, 12; [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 14-15.
   4. The locations of E52.3, E52.5 and E52.9 in the table of Step 52, of E36.1-E36.5 in the table of Step 36, and
      of E13.1, E13.2 and E13.4 in the table of Step 13.
5. **Answers to single-step questions.**
   1. Q57.1: not answered (asked in Step 52).
6. **Scope and key invariants.**
   1. **One model.** The step reads the rank logs with the reader of Step 37, takes the class of each call (open,
      pending, settled; HLS16) and the case-level and instance-level statuses from the record model of Step 37, and
      writes each record with the append helper of Step 37. The step has no parser, no table of statuses and no
      writer of its own (plan.md: 2.5). The launcher only appends to a rank log (RL10).
   2. **Start condition.** The caller (Step 58) starts this step only when the instance ended as E52.3 defines.
      The step gets: `config_dir`, the instance, N, the cases, and the way the instance ended (the exit status of
      torchrun, or the missed deadline for which the launcher stopped the instance).
   3. **Ranks.** The step works on the rank logs of the ranks 0 to N-1 and does not infer the ranks from the files
      that exist (HL120, RL10).
   4. **World sizes (RL10).** The `world_size` value of each `started=true` record is an `int` that is equal to N, also of such a record in `invalid_records` (files_new_5.md: 5.3.1.3, 5.3.1.5). The step also compares the type, because `True == 1` and `1.0 == 1` in Python. A different value
      is a harness defect, and the launcher exits with a nonzero code (TD140). The location of E52.5 says which of
      the next items still run after this defect.
   5. **Missing rank logs and `started=false` (RL10).** The step creates the rank log of each rank 0 to N-1 that
      does not exist. Then it appends `started=false world_size=<N>` to each rank log without a `started=true`
      record (such a record in `invalid_records` also counts). If the last line of a rank log has no `\n`, the append helper of Step 37 ends it first (files_new_4.md: 4.2.2).
      TD120 applies to a created log as to a log without case records.
   6. **TD120.** The step never appends a status to a call that is not open. It applies one of these rules:
      1. **Unsupported instance (TD120.1).** At least one rank log has the instance-level `status=UNSUPPORTED`. The
         step appends `status=UNSUPPORTED case=<case_id> reason=<reason>` for each case to each of the N rank logs,
         and nothing else. If the rank logs have different reasons, the reason of the lowest rank number counts
         (instance_a_3_4.md: 3.4.4; su_processes.md: 13).
      2. **Normal end (TD120.3).** Each of the N rank logs has `finished=true`. The step appends nothing, also when
         torchrun has a nonzero exit status, and also when the launcher killed a rank after `finished=true`
         (instance_a_8.md: 8.5; su_processes.md: 14.1).
      3. **Crash or hang (TD120.2).** Every other end. X is HANGED if the launcher stopped the instance for a missed
         deadline, and CRASHED otherwise. To each of the N rank logs the step appends these records. TD120.2 gives
         no order for them; item: 6.12 gives the order of this step:
         1. the instance-level record `status=X reason=<why>` (content: E52.9);
         2. `status=X case=<case_id> call=<call_id>` for each open call of that rank log (HLS16.1), also for nested
            open calls;
         3. `status=FAILED_TO_START case=<case_id>` for each case that, in that rank log, (a) has no NOT_REACHED and
            no UNRESOLVABLE_PATH record, (b) has no call with CRASHED or HANGED, with the records of item: 6.6.3.2
            included, and (c) has no call record, or has at least one pending call (HLS16.3). CASE_CALLS_MISMATCH is
            a call-level status and does not count for condition (a)
            (su_processes.md: 10).
   7. **Classes depend on the instance.** In A, the statuses of the fidelity check settle a call. In B, they leave
      it pending (HLS16.2, HLS16.3). The step gives the instance to the record model.
   8. **TD125.** After item: 6, each case has at least one record in each of the N rank logs. A case without a record
      in a rank log is a harness defect. The location of E52.5 gives its result.
   9. **TD150, for B only.** For each call on each rank of B that has a DUMPED record, the step deletes the files of
      the field `files=` of that record, joined with `config_dir`, after every kind of end. A file that does not
      exist is the normal case (RL120). The step does not delete the file of the field `file=` of a REPLAYED record
      and no file of A (instance_a_5_8.md: 5.8.3, instance_a_9.md: 9.3). Q57.1 gives the rule for another
      error.
   10. **Order.** RL10, then TD120, then TD125, then TD150 (index.md: 4.4.3).
   11. **Cleanup phase.** After a crash or a hang in phase=cleanup, the rules of item: 6.6.3 give only the
       instance-level record, and a call-level record only for a call that an exception that is not an `Exception`
       left open (instance_a_8.md: 8.4; su_statuses.md: 9). The step needs no rule for the phase.
   12. Implementation need: the step appends the records of item: 6.6.3 in the order 1, 2, 3 of that item, and the
       records of the cases of item: 6 in the order of the cases of the launcher input. Rationale: the tests compare
       complete rank logs, and the instance-level record is the reason for the call-level and case-level records
       (HLS17 rows 24 and 25).
   13. Not in this step: the decision that the instance ended, the stop of the processes and the exit code
       (Step 58); the texts of the reasons (Steps 56 and 58 with E52.9).
7. **Estimated production code lines.** About 120.
8. **Required tests.** The tests build rank logs with the writer of Step 15 and the append helper of Step 37.
   1. RL10: a `world_size` that differs from N is a defect, also in a second `started=true` record; with N = 1, the values `true`, `1.0` and `null` and an absent key are defects; a log with `started=false` and then `started=true` gets no second `started=false`; a missing rank log is created with `started=false
      world_size=<N>`; a rank log without `started=true` gets the record; an incomplete last line stays, and the
      records of the launcher are readable with the reader of Step 37; a DUMPED record without its `\n` counts, so its call gets no CRASHED.
   2. TD120.1: one rank with UNSUPPORTED; two ranks with different reasons (the reason of the lowest rank counts);
      each case in each of the N rank logs, also in a created one; no other record.
   3. TD120.3: all `finished=true` with a nonzero exit status and with a kill after `finished=true`: no record.
   4. TD120.2, for CRASHED and for HANGED: one open call and two nested open calls get X; a case with a DUMPED call
      gets FAILED_TO_START in A and in B; a case with FIDELITY_PASSED gets it in B and not in A; a case with
      CASE_CALLS_MISMATCH and a pending call gets it; a case with NOT_REACHED or UNRESOLVABLE_PATH does not; a case
      with a call that got X does not; a case without a record gets it; settled calls (REPLAYED,
      CALL_A_NOT_APPROPRIATE, CALL_A_NOT_FOUND, CALL_EXCEPTION, the call-level UNSUPPORTED) keep their status.
   5. su_harness_tests_new_file.md: 14: in B, a crash before the fidelity
      check of a call that later gets CALL_A_NOT_APPROPRIATE gives FAILED_TO_START to its case when no call of the case
      has CRASHED or HANGED.
   6. su_harness_tests_new_file.md: 15: a crash and a hang in
      phase=cleanup give only the instance-level record; with an open ABOUT_TO_START call, that call also gets X.
   7. TD125: a case without a record in one rank log is a defect, with the result that the location of E52.5
      defines.
   8. TD150: the files of the DUMPED records of B are deleted after a normal end, a crash and a hang; a file that
      the rank deleted gives no error; the file of `file=` of REPLAYED and the files of A stay; the answer of Q57.1.
   9. The appended records follow the record format of Step 13 and pass the HLS30 rules.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_post_run.py`, from the directory and with the import mechanism
      of E01.1.
   2. Checklist: the answer of Q57.1 is in item: 5 and in the code; the module has no parser and no status table; the
      conditions (a), (b) and (c) of TD120.2.3 are exact; no record goes to a call that is not open; TD150 deletes
      only files of DUMPED records of B; the behavior after a defect follows the location of E52.5.
