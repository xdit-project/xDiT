# Step 37: Rank-log reader, record model and append helper

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `code`. The step implements the one reader of the rank logs, the
   append helper, and the record model: the status table of [requirements_HLS.md](../requirements_HLS.md): HLS16, the fold of one rank log, and the rule for N of
   the pytest part. The location table of Step 36 gives the API. This step invents no name and no signature.
2. **Prerequisites.** Steps 02, 14 and 15. Gates: Step 36 (E36.1-E36.5) and Step 13 (E13.1-E13.5). Step 01 for
   E01.1 and E01.2 (the packaging and the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/rank_log_reader.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3): the read and the append helper.
   2. `xDiT/tests/component/harness/rank_log_model.py` (mandated: instance_a_2_3.md: 2.3): the status table, the fold and the rule for N.
   3. `<harness tests>/test_rank_log_reader.py` and `<harness tests>/test_rank_log_model.py` (suggested; location
      from Step 01).
   4. (Empty.)
   5. `xDiT/tests/component/harness/rank_log.py` (mandated: instance_a_2_3.md: 2.3), only for `parse_timestamp()` and `record_time()` (item: 6.4.3), and `<harness tests>/test_rank_log.py` for its test.
4. **Authoritative references.**
   1. Requirements: [requirements_HL.md](../requirements_HL.md): HL120, HL160; HLS15-HLS16, HLS30; [requirements_RL.md](../requirements_RL.md): RL10, RL20, RL30,
      RL70, RL130; [requirements_TD.md](../requirements_TD.md): TD100.3-TD100.4, TD110, TD120, TD150; [requirements_PI.md](../requirements_PI.md): PI30, PI60.2.2; [requirements_PM.md](../requirements_PM.md): PM90, PM95.
   2. Up-to-date specification: instance_a_2_3.md: 2.3, 2.3.3, [instance_a_2_5.md](../instance_a_2_5.md): 2.5.1-2.5.2, [instance_a_6_4.md](../instance_a_6_4.md): 6.4.1, [files_new_1.md](../files_new_1.md): 1, [files_new_2.md](../files_new_2.md): 2, [files_new_4.md](../files_new_4.md): 4, [files_new_5.md](../files_new_5.md): 5;
      [index.md](../index.md): 2.1.6.
   3. Handover notes: none.
   4. Gate locations: E36.1-E36.5 ([step_36.md](step_36.md): 6); E13.1-E13.5 (Step 13); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. One reader serves the launcher, the pytest part and `InstanceB`
      (files_new_4.md: 4). No other step has a decoder of a line of a rank log.
   2. The read of a whole file returns the records of the file in file order, with the API of the location of
      E36.1. It skips the truncated lines by the rule of the location of E36.2, and it applies the rule of the location of E36.3
      for a file that does not exist. It raises for an I/O error and for an unexpected corrupt record
      (instance_a_6_4.md: 6.4.1.2). It decodes with the strict decoder of Step 14 (E13.5).
   3. The launcher polls with the same read of a whole file (files_new_4.md: 4.1.3). The code keeps no offset and no state between two reads. The launcher polls before a rank creates its log (TD100.4, TD110), so a file that does not exist is
      not an error for the launcher (files_new_5.md: 5.4.1).
   4. The append helper appends records to a rank log, with the API of the location of E36.4:
      1. Each appended record has the time fields of RL10 with the keys of E13.1, and it is strict JSON (HL160). The helper calculates them (files_new_4.md: 4.4.1).
         The helper never changes and never deletes a line that exists (RL10).
      2. The form of an appended record and its encoder are those of files_new_1.md: 1, files_new_2.md: 2. The location of E36.4
         says which function makes the line of a record (the time fields, the encoding and the `\n`), how the helper
         ends an incomplete last line, what it does for a file that does not exist, and how it writes. This step
         decides none of these points.
      3. `record_line()` of `rank_log.py` makes the line. This step adds `parse_timestamp()` and `record_time()` to `rank_log.py`
         (instance_a_2_5.md: 2.5.2), so that the form of the time fields stays in one module. It copies no encoding rule and no timestamp format.
      4. An appended record never has the key `duration_excluded` (files_new_2.md: 2.5). `record_line()` of `rank_log.py` (instance_a_2_5.md: 2.5.2) does not reject this key, because the writer of the rank passes it in phase=run. Thus, if the location of E36.4 makes the helper use `record_line()`, the code of this step makes sure that no appended record has the key.
   5. The status table holds, for each call status and for each of A and B, the HLS16 class. The location of E36.5
      gives its other content. No other step has a list of open, settled or pending statuses.
   6. The fold of one rank log gives the data that the requirements make the consumers read, in the form of the
      location of E36.5:
      1. the `started` value and the `world_size` value (RL10, RL30, HL120);
      2. `finished` (RL130, TD120.3);
      3. the current phase, the time of its `phase=` record and the latest `duration_excluded` (RL20, RL70);
      4. the time of the last record (TD100.4);
      5. for each call: its case, its statuses in file order with the time of each status record, its HLS16
         class for the instance, and the fields `files=`, `file=`, `reason=` and `warnings=` of its records
         (HLS16, TD100.3, TD120.2, TD150, PM90). The deadline of a call runs from the time of the record
         that opened the call (TD100.3), and Step 56 reads this time from the fold;
      6. the case-level statuses of each case, and the positions of its `pass=true` records (HLS15.2, PI30);
      7. the instance-level statuses with their reasons (HLS15.3, TD120.1);
      8. the text of the record `audit_issues=` (PM95);
      9. the records that break a rule (files_new_5.md: 5.3.1).
   7. The rule for N of the pytest part: N of an instance is the `world_size` value in the log of rank 0. If that
      log does not exist or has no `world_size` value, the instance has no records, but invalid records in this log raise `ValueError` (files_new_5.md: 5.4.2). A log of a rank 0 to N-1 that
      does not exist is a log without records. The code never lists a directory to find the ranks (HL120).
   8. The modules import no torch and no xfuser at module level
      (instance_a_2_3.md: 2.3, 2.3.3).
      They import no pytest. Reason: the ranks and the launcher import them, and these processes run without
      pytest.
   9. The step does not implement: the deadlines (Step 56), the records of TD120 and the check of the world sizes
      (Step 57), the validation of the transitions of HLS17 and the data of a case across ranks (Step 66), and the
      pass records (Step 72). These steps use this step and add no second reader, table or fold.
7. **Estimated production code lines.** About 160 (read and decoder: about 40; append helper: about 25;
   status table and fold: about 80; rule for N: about 15). The step is above the target of 150 lines. It stays
   one step, because the read, the append helper and the record model share one decoder and one record
   format.
8. **Required tests.**
   1. Read: complete records in file order; records with characters outside ASCII; a last line without `\n` that is a complete record, and one that is incomplete; a last line that is valid JSON but no record (`null`, `{}`, an object without `since_start` or with a value of it that is not a finite `float` or gives a time outside the range of `datetime`, a first record without `started` or with a wrong `timestamp`) raises `ValueError`, with and without its `\n`; an object with a duplicate key raises with its `\n` and is a truncated line without it; the same for a line that is not valid UTF-8; a
      line with the mark `[truncated]`, followed by records of the launcher; a file that does not exist, for each
      caller rule of the location of E36.3; an unexpected corrupt record raises; an I/O error raises; a line that
      the strict decoder of E13.5 rejects.
   2. Reads during a run: a file that does not exist, and then exists; records that arrive between two reads; an incomplete last line that is a complete record at the next read.
   3. Append helper: a file whose last byte is `\n`; a file whose last line is a complete record without `\n`, and a file with an incomplete last line, with the results of files_new_4.md: 4.2.2; a second append after each of them; for a rank log that is cut at each position, the reads before and after the append give the same records of the rank, also for a cut inside and directly after a mark `[truncated]`; an appended record has `since_start`, the system time minus the `timestamp` of the rank log, after a first record with `started=true` and with `started=false`; an appended `started=false` has `timestamp` and `since_start=0.0`, also as the first record of a new file with other records after it; an append of a record without `started` to a rank log without records raises `ValueError` and does not change the file; a record that already has `timestamp`, `since_start` or `duration_excluded` is rejected; the records of the caller stay unchanged; an append to a rank log with a damaged line raises `ValueError` and does not change the file; the lines before the
      append are byte-equal after it; a record with a non-finite `float` is rejected; the read of item: 8.1 returns
      each appended record; a file that does not exist, as the location of E36.4 says; the form of an appended
      record (key names, booleans, characters outside ASCII), as files_new_1.md: 1, files_new_2.md: 2 says; no appended record has
      the key `duration_excluded` (item: 6.4.4), also after a record of the rank in phase=run.
   4. Status table: the class of each call status for A and for B. The expected values are literal lists in the
      test, copied from HLS16.
   5. Fold: logs with nested open calls; a call with DUMPED in A and in B; a call with a status of the fidelity
      check in A and in B; case-level and instance-level statuses; `pass=true`, before and after a case-level status of the same case; `phase=` records with
      `duration_excluded`; records that the launcher appended; the time of the record that opened each open
      call; a log with and without the record `audit_issues=`; each kind of record of files_new_5.md: 5.3.1, which changes only `last_time` and `invalid_records` and raises nothing, also `pass="false"`, `pass=false`, `duration_excluded="1"`, `duration_excluded=1` and an integer of 401 digits for this key, `warnings=7`, `files=[[]]`, a DUMPED record without `files`, a REPLAYED record without `file`, and a `world_size` with the value `true`, `1.0`, `0` or `null`.
   6. Rule for N: the log of rank 0 with `started=true`, with `started=false`, absent, and without `world_size`; a `started` record with a wrong `world_size` or with `started="true"` and no valid `started` record after it, and a valid `started` record without `world_size` before a second one that has it, raise `ValueError` with the invalid records; with a valid `started` record after an invalid one, the valid one gives N;
      the log of rank 1 absent; a directory with a file of a rank above N-1, which the code ignores.
   7. In a separate interpreter, an import of each module puts no `torch`, no `xfuser` and no `pytest` module
      into `sys.modules`. The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md): 2.5).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_log_reader.py <harness tests>/test_rank_log_model.py <harness tests>/test_rank_log.py`,
      with the packaging of Step 01.
   2. Checklist:
      1. Each name and signature is in the location of E36.1, E36.4 or E36.5.
      2. One decoder of a line; one status table.
      3. The form of an appended record and its encoder are those of files_new_1.md: 1, files_new_2.md: 2. The function that makes its
         line, the `\n` rule and the flush are those of the location of E36.4. The
         modules hold no copy of an encoding rule or of the timestamp format of `rank_log.py`.
      4. No `os.listdir()`, `glob` or other directory listing in the rule for N.
      5. No module-level import of torch, xfuser or pytest.
      6. No appended record has the key `duration_excluded` (item: 6.4.4).
