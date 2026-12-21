# Step 70: Metrics file writer (TM60, TM70)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md).

1. **Type and goal.** `code`. The step adds the writer that appends one record to the metrics file of a case, and
   the functions that give the commit data and the GPU architecture of the record.
2. **Prerequisites.** Step 02 (`metrics_file_path()` in `names.py`), Step 14 (strict JSON helper with
   `encode_float()` and `decode_float()` of HL160 ([requirements_HL.md](../requirements_HL.md))). Gates: Step 13 (E13.3; E13.5 only if the answer of Q70.1 adds a
   reader) and Step 65 (E65.2-E65.5; Q70.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/metrics.py` (suggested).
   2. `<harness tests>/test_metrics.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: UC6 ([requirements_UC.md](../requirements_UC.md)), HL160, TM60 ([requirements_TM.md](../requirements_TM.md)), TM70, PI20.2.2 ([requirements_PI.md](../requirements_PI.md)), FD20 ([requirements_FD.md](../requirements_FD.md)), FD40;
      [requirements_appendix_a.md](../requirements_appendix_a.md) (`metrics_file_path()`).
   2. Up-to-date specification: [test_definition_5_1.md](../test_definition_5_1.md): 5.1.4 and [test_definition_7.md](../test_definition_7.md): 7.2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`checks.md`: 4; `files.md`: 7, 10, 11).
   4. Entities: E65.2, E65.3, E65.4 and E65.5 (Step 65); E13.3 and E13.5 (Step 13).
5. **Answers to single-step questions.**
   1. Q70.1: not answered (asked in Step 65).
6. **Scope and key invariants.**
   1. **Path.** The file is `metrics_file_path(metrics_root, config_name, case_id)` of Appendix A (PI20.2.2). The
      writer creates the missing parent directories. Reason: no source gives this to another part, and the file
      cannot be created without them.
   2. **Append only.** The writer creates the file if it is absent and appends one record. It never deletes,
      truncates or rewrites the file (TM60).
   3. **When.** The caller (Step 71) calls the writer only for a run of the test function that computed at least
      one metric value (TM60). The writer holds no second copy of this condition.
   4. **Encoding.** Strict JSON with `allow_nan=False`. `encode_float()` of Step 14 applies to the float-typed
      metric value fields only, and never to a string field (HL160; [spec_update.md](../../spec_update.md)
      `files.md`: 11). The step adds no second copy of `encode_float()`. `ensure_ascii` follows the location of
      E13.3, and the encoding of the file follows E65.3.
   5. **Record.** The fields of TM70.1-TM70.5, with the schema of E65.3, the metric names of E65.2 and the values of
      E65.5. The timestamp is in UTC in the format `YYYY-MM-DDThh:mm:ssZ` (TM70.1).
   6. **Commit and GPU architecture** (TM70.2, TM70.3). The step adds the functions that E65.4 defines, with the
      values that E65.4 gives for a tree without git data and for a run without a GPU.
   7. A function that reads a metrics file follows the answer of Q70.1. If it exists, it decodes with the strict
      decoder of Step 14 (E13.5) and with `decode_float()` of Step 14, and the step adds no second decoder.
   8. **Limits of the step.** The step builds no record content from statuses or outputs: Step 71 gives the content.
7. **Estimated production code lines.** About 110.
8. **Required tests.**
   1. A second record keeps the bytes of the first one; the parent directories are created; an existing file is
      never truncated.
   2. The file holds strict JSON for a NaN, an Inf and a negative Inf metric value (the three strings of HL160),
      and a string field with the text `NaN`, for example an output name, stays unchanged.
   3. Each field of TM70 is in the record in the form of E65.3: the timestamp format, the schema version, the
      commit and the flag, the GPU architecture, the run mode, the flags of TM70.5.2, a metric with a tolerance and a
      metric without one.
   4. The functions of item: 6.6: a tree with a commit and no change, a tree with an uncommitted change, a directory
      without git data, and a run without a GPU, as E65.4 defines them.
   5. The answer of Q70.1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_metrics.py`, started as the packaging of Step 01 defines.
   2. Checklist: the schema is that of E65.3; `allow_nan=False`; the float strings only in the metric value fields;
      no code path deletes or truncates a metrics file; the tests write only into temporary directories.
