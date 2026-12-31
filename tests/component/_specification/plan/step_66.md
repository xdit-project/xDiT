# Step 66: HLS17 transition validator and log aggregate

Plan rules: [plan.md](../plan.md). Stage overview: [stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md).

1. **Type and goal.** `code`. The step adds the aggregate of the rank logs of A and B of one configuration for the
   pytest part, and the validator of the record sequences against [requirements_HLS.md](../requirements_HLS.md): HLS17.
2. **Prerequisites.** Step 37 (reader of the rank logs and record model). Gates: Step 36 (E36.1-E36.3 and E36.5)
   and Step 65 (E65.7; Q66.1, Q66.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/statuses.py` (suggested).
   2. `<harness tests>/test_statuses_graph.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements_HL.md](../requirements_HL.md): HL120; HLS15-HLS17, HLS20, HLS30, HLS40; [requirements_RL.md](../requirements_RL.md): RL10;
      [requirements_TD.md](../requirements_TD.md): TD120; [requirements_PI.md](../requirements_PI.md): PI30; [requirements_PM.md](../requirements_PM.md): PM40.1-PM40.2, PM85, PM90, PM95; [requirements_FD.md](../requirements_FD.md): FD30.6.
   2. Up-to-date specification: [instance_a_2_5.md](../instance_a_2_5.md): 2.5.5, [instance_a_9.md](../instance_a_9.md): 9, [instance_a_10.md](../instance_a_10.md): 10;
      [files_new_4.md](../files_new_4.md): 4, [files_new_5.md](../files_new_5.md): 5; [index.md](../index.md): 3.5.
   3. Handover notes: [su_statuses.md](../../su_statuses.md): 1, 7-12.
   4. Entities: E36.1-E36.3 and E36.5 (Step 36), E65.7 (Step 65).
5. **Answers to single-step questions.**
   1. Q66.1: not answered (asked in Step 65).
   2. Q66.2: not answered (asked in Step 65).
6. **Scope and key invariants.**
   1. **One reader.** The step reads the rank logs only through the reader and the record model of Step 37, with
      the interface that the location table of Step 36 records. It adds no second parser, no second table of the
      HLS16 classes, no second rule for a truncated line or a missing file, and no second rule for N. Reason: one
      reader of the rank logs serves the launcher, the pytest part and `InstanceB`
      (files_new_4.md: 4).
   2. **Ranks.** For each instance, N and the set of ranks come from the rule of Step 37: N is the `world_size`
      value in the log of rank 0; without that log or that value the instance has no records for the pytest part; a
      rank log of the ranks 0 to N-1 that does not exist is a log without records; the set of ranks never comes from
      the files that exist (HL120).
   3. **Validator** (HLS17, PM40.1). The columns of HLS17 that the validator needs (the scope, the writer and the
      "Previous" set of each of the rows 1-27) are data in the code of this step. The status table
      of Step 37 has only the HLS16 classes (files_new_5.md: 5.1), and this step adds no copy of them. For each rank log of A and of B and for each case,
      the validator checks:
      1. each call-level status record: the last status of the same call before the record is in the "Previous" set
         of its row (rows 1-17, 20, 26 and 27);
      2. a status that only B has (rows 10-15, 26 and 27: HLS15.1, HLS16.2, the "Writer" column, and
         instance_a_10.md: 10.1) does not occur in a rank log of A;
      3. each status name is in HLS17, which is the normative list of the statuses;
      4. the case-level records: rows 18, 19 and 22 have no record of the same case before them; row 21 has no record
         of the case or only call records before it; row 26 has no status of the same call and no
         case-level status of the case before it. A pass record is also a record of the case: `pass_positions` and `position` give the order (files_new_5.md: 5.2.2);
      5. the points of Q66.2, as its answer says.

      The content of a violation follows E65.7, so that the failure text of PM40.1 (E65.1) can name its place. A
      sequence that the table does not permit is a harness defect, and the case fails (HLS17, last paragraph;
      PM40.1, PM50). The validator checks the transitions only. The conditions on the last status of
      a call (PM40.4) are in Step 67.
   4. **HLS30.** The fold of Step 37 checks the field combinations of HLS30 and gives the records that break them in `invalid_records`, with the other records of files_new_5.md: 5.3.1. The step reports each of these records as the answer of Q66.1 says.
   5. **Aggregate.** The step takes the data of each rank log from the fold of Step 37 and does not read them from
      the records a second time. It groups them by case across the ranks of A and of B. For one configuration and
      its list of cases, it returns, for each case, for each instance and for each rank:
      1. the case-level status records with their reasons (HLS17 rows 18, 19, 21 and 22);
      2. whether the log has the record `case=<case_id> pass=true` (PI30);
      3. for each call of the case: the sequence of its statuses, the HLS16 class of the last status (from Step 37),
         the reasons, the basename of the outputs file of the capture from the second list of `files=` of the DUMPED
         record, the basename `file=` of the REPLAYED record (instance_a_9.md: 9), and the
         `warnings=` texts with the rank (FD30.6, PM90);
      4. the violations of item: 6.3;

      and, for each instance and each rank, the instance-level status records with their reasons (HLS15.3), the
      last `phase=` record (PM85) and the text of the record `audit_issues=` (PM95). E65.7 gives the types and the names.
   6. **Limits of the step.** The step holds no rule of an outcome; Step 67 has them. It writes nothing.
   7. The module needs no import of torch, xfuser or pytest, because it works on records only. Keep it free of them,
      so that the tests of Steps 66-68 start no model code. This is an implementation choice, not a rule of a source.
7. **Estimated production code lines.** About 130 (the data of HLS17 and the validator: about 75; the aggregate:
   about 55). The step stays in one piece: the validator and the aggregate use the same fold.
8. **Required tests.** The expected values come from the text of HLS17 and are literal values in the tests; a test
   does not read the table object of the implementation.
   1. Ranks: an instance without the log of rank 0, or without `world_size` in it, has no records; if this log also has invalid records, the `ValueError` of `read_rank_logs()` leaves the aggregate (files_new_5.md: 5.4.2); with a valid `world_size` and an invalid record, the aggregate has the data of the logs and the invalid record; a missing log of
      rank 1 is a log without records. These tests go through the interface of Step 37 and do not test its rule again.
   2. Each transition that HLS17 permits is accepted, in A and in B where the row applies. For each call-level
      status, each previous status outside its "Previous" set is a violation, also a missing previous status.
   3. A status of rows 10-15, 26 and 27 in a log of A is a violation; a status name that HLS17 does not list is a
      violation.
   4. The rules of item: 6.3.4 for the case-level records, one accepted and one rejected sequence for each row, and for rows 18, 19, 21 and 22 also a pass record before the record, which is not permitted. For row 26: CALL_A_NOT_FOUND for one call of a case, and then FAILED_TO_START for the case, because another call of it has DUMPED as its last status (TD120.2.3), is accepted; NOT_REACHED before CALL_A_NOT_FOUND for one case is rejected.
   5. The aggregate: the two basenames, the reasons, `pass=true`, the last `phase=` record, the text of the record `audit_issues=`, the instance-level
      statuses, and the warnings: two texts in one record and no text in the next record of the call give two texts
      for the first record only ([su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 21.6, the
      part of the rank log).
   6. A rank log with a truncated line gives no violation of HLS17 for this line; the rule is that of Step 37.
   7. One test for each case of the answers of Q66.1 and Q66.2.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_statuses_graph.py`, started as the packaging of Step 01
      defines.
   2. Checklist: each of the 27 rows of HLS17 is in the data with its "Previous" set as the requirement gives it,
      in one place; the module has no parser, no HLS16 table, no fold and no rule for N of its own; N never
      comes from a directory listing; the types follow E65.7; the answers of item: 5 are implemented; the module
      has no import of torch, xfuser or pytest (item: 6.7).
