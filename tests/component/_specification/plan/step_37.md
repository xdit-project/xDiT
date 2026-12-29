# Step 37: Rank-log reader, record model, tail and append helper

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `code`. The step implements the one reader of the rank logs, its offset-based tail, the
   append helper, and the record model: the status table of HLS16 ([requirements_HLS.md](../requirements_HLS.md)), the fold of one rank log, and the rule for N of
   the pytest part. The location table of Step 36 gives the API. This step invents no name and no signature.
2. **Prerequisites.** Steps 02, 14 and 15. Gates: Step 36 (E36.1-E36.5) and Step 13 (E13.1-E13.5). Step 01 for
   E01.1 and E01.2 (the packaging and the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/rank_log_reader.py` (suggested): the read, the tail and the append helper.
   2. `xDiT/tests/component/harness/rank_log_model.py` (suggested): the status table, the fold and the rule for N.
   3. `<harness tests>/test_rank_log_reader.py` and `<harness tests>/test_rank_log_model.py` (suggested; location
      from Step 01).
   4. The location of E36.1 can give other module names. They replace the names of item: 3.1-3.2.
   5. `xDiT/tests/component/harness/rank_log.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3), only
      in the case of item: 6.4.3.
4. **Authoritative references.**
   1. Requirements: HL120 ([requirements_HL.md](../requirements_HL.md)), HL160, HLS15, HLS16, HLS30, RL10 ([requirements_RL.md](../requirements_RL.md)), RL20, RL30,
      RL70, RL130, TD100.3 ([requirements_TD.md](../requirements_TD.md)), TD100.4, TD110, TD120, TD150, PI30 ([requirements_PI.md](../requirements_PI.md)), PI60.2.2, PM90 ([requirements_PM.md](../requirements_PM.md)), PM95.
   2. Up-to-date specification: instance_a_2_3.md: 2.3, 2.3.3, [instance_a_2_5.md](../instance_a_2_5.md): 2.5.1-2.5.2, [instance_a_6_4.md](../instance_a_6_4.md): 6.4.1, [files_new.md](../files_new.md): 1-2;
      [index.md](../index.md): 2.1.6.
   3. Handover notes: [su_files.md](../../su_files.md): 16; [su_processes.md](../../su_processes.md): 15.
   4. Gate locations: E36.1-E36.5 ([step_36.md](step_36.md): 6); E13.1-E13.5 (Step 13); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. One reader serves the launcher, the pytest part and `InstanceB`
      (su_files.md: 16). The read of a whole file and the tail use one
      decoder of a line. No other step has a decoder of a line of a rank log.
   2. The read of a whole file returns the records of the file in file order, with the API of the location of
      E36.1. It applies the truncated-line rule of the location of E36.2 and the rule of the location of E36.3
      for a file that does not exist. It raises for an I/O error and for an unexpected corrupt record
      (instance_a_6_4.md: 6.4.1.2). It decodes with the strict decoder of Step 14 (E13.5).
   3. The tail reads from an offset, with the API of the location of E36.1: this location gives the result of the
      tail and the unit of the offset. The tail does not read a line without `\n` as a record
      (su_processes.md: 15). For a file that does not exist, the tail
      follows the location of E36.3. The launcher polls before a rank creates its log (TD100.4, TD110), so this
      state is not an error for the launcher.
   4. The append helper appends records to a rank log, with the API of the location of E36.4:
      1. Each appended record has the UTC timestamp of RL10 with the key of E13.1, and it is strict JSON (HL160).
         The helper never changes and never deletes a line that exists (RL10).
      2. The form of an appended record and its encoder are those of files_new.md: 1-2. The location of E36.4
         says which function makes the line of a record (the timestamp, the encoding and the `\n`), when the helper
         starts its records on a line of their own after a last byte that is not `\n` (su_processes.md: 15 gives
         this rule for the launcher), what it does for a file that does not exist, and how it flushes. This step
         decides none of these points.
      3. If that location requires the function of `rank_log.py` that makes the line of a record
         ([step_15.md](step_15.md): 6.1.4), and other code cannot call this function, the needed change is a change
         of Step 15. The agent reports
         it to the user with its effects (plan.md: 3.4.2), and `rank_log.py` is then a target
         file of this step. The step copies no encoding rule and no timestamp format.
      4. An appended record never has the key `duration_excluded` (files_new.md: 2.5). `record_line()` of `rank_log.py` (instance_a_2_5.md: 2.5.2) does not reject this key, because the writer of the rank passes it in phase=run. Thus, if the location of E36.4 makes the helper use `record_line()`, the code of this step makes sure that no appended record has the key.
   5. The status table holds, for each call status and for each of A and B, the HLS16 class. The location of E36.5
      gives its other content. No other step has a list of open, settled or pending statuses.
   6. The fold of one rank log gives the data that the requirements make the consumers read, in the form of the
      location of E36.5:
      1. the `started` value and the `world_size` value (RL10, RL30, HL120);
      2. `finished` (RL130, TD120.3);
      3. the current phase, the timestamp of its `phase=` record and the latest `duration_excluded` (RL20, RL70);
      4. the timestamp of the last record (TD100.4);
      5. for each call: its case, its statuses in file order with the timestamp of each status record, its HLS16
         class for the instance, and the fields `files=`, `file=`, `reason=` and `warnings=` of its records
         (HLS16, TD100.3, TD120.2, TD150, PM90). The deadline of a call runs from the timestamp of the record
         that opened the call (TD100.3), and Step 56 reads this timestamp from the fold;
      6. the case-level statuses of each case and the cases with a `pass=true` record (HLS15.2, PI30);
      7. the instance-level statuses with their reasons (HLS15.3, TD120.1);
      8. the text of the record `audit_issues=` (PM95).
   7. The rule for N of the pytest part: N of an instance is the `world_size` value in the log of rank 0. If that
      log does not exist or has no `world_size` value, the instance has no records. A log of a rank 0 to N-1 that
      does not exist is a log without records. The code never lists a directory to find the ranks (HL120).
   8. The modules import no torch and no xfuser at module level
      (su_files.md: 16; instance_a_2_3.md: 2.3.3).
      They import no pytest. Reason: the ranks and the launcher import them, and these processes run without
      pytest.
   9. The step does not implement: the deadlines (Step 56), the records of TD120 and the check of the world sizes
      (Step 57), the validation of the transitions of HLS17 and the data of a case across ranks (Step 66), and the
      pass records (Step 72). These steps use this step and add no second reader, table or fold.
7. **Estimated production code lines.** About 170 (read, decoder and tail: about 55; append helper: about 25;
   status table and fold: about 75; rule for N: about 15). The step is above the target of 150 lines. It stays
   one step, because the read, the tail, the append helper and the record model share one decoder and one record
   format.
8. **Required tests.**
   1. Read: complete records in file order; records with characters outside ASCII; a last line without `\n`; a
      line that the launcher terminated, followed by records of the launcher; a file that does not exist, for each
      caller rule of the location of E36.3; an unexpected corrupt record raises; an I/O error raises; a line that
      the strict decoder of E13.5 rejects.
   2. Tail: a file that does not exist, and then exists, with the result that the locations of E36.1 and E36.3
      define; records that arrive between two calls; a line without `\n` that is complete at the next call; the
      offsets of two calls give each record one time.
   3. Append helper: a file whose last byte is `\n`; a file whose last byte is not `\n`, with the result that
      the location of E36.4 defines for each caller; the timestamp has the format of RL10; the lines before the
      append are byte-equal after it; a record with a non-finite `float` is rejected; the read of item: 8.1 returns
      each appended record; a file that does not exist, as the location of E36.4 says; the form of an appended
      record (key names, booleans, characters outside ASCII), as files_new.md: 1-2 says; no appended record has
      the key `duration_excluded` (item: 6.4.4), also after a record of the rank in phase=run.
   4. Status table: the class of each call status for A and for B. The expected values are literal lists in the
      test, copied from HLS16.
   5. Fold: logs with nested open calls; a call with DUMPED in A and in B; a call with a status of the fidelity
      check in A and in B; case-level and instance-level statuses; `pass=true`; `phase=` records with
      `duration_excluded`; records that the launcher appended; the timestamp of the record that opened each open
      call; a log with and without the record `audit_issues=`.
   6. Rule for N: the log of rank 0 with `started=true`, with `started=false`, absent, and without `world_size`;
      the log of rank 1 absent; a directory with a file of a rank above N-1, which the code ignores.
   7. In a separate interpreter, an import of each module puts no `torch`, no `xfuser` and no `pytest` module
      into `sys.modules`. The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md): 2.5).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_log_reader.py <harness tests>/test_rank_log_model.py`,
      with the packaging of Step 01.
   2. Checklist:
      1. Each name and signature is in the location of E36.1, E36.4 or E36.5.
      2. One decoder of a line; one status table.
      3. The form of an appended record and its encoder are those of files_new.md: 1-2. The function that makes its
         line, the `\n` rule and the flush are those of the location of E36.4. The
         modules hold no copy of an encoding rule or of the timestamp format of `rank_log.py`.
      4. No `os.listdir()`, `glob` or other directory listing in the rule for N.
      5. No module-level import of torch, xfuser or pytest.
      6. No appended record has the key `duration_excluded` (item: 6.4.4).
