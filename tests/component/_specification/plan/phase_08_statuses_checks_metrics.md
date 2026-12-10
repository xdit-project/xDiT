# Phase 08: Status evaluation, comparison checks, and metrics

Master index: [plan.md](../plan.md). [statuses.md](../statuses.md), [checks.md](../checks.md), and
[files.md](../files.md) are outdated; implement from [requirements.md](../requirements.md) (HLS10–HLS40, TM10–TM70,
PM10–PM90, IA50–IA60, IB10.6, PI30, HL120, HL150, HL160), [instance_a.md](../instance_a.md) section 9, and
[spec_update.md](../../spec_update.md) (`statuses.md`, `checks.md`, `files.md`). Resolve all listed open questions
with the user before coding each affected step.

## Step 33: HLS17 transition graph validator and per-case log aggregator

1. **Goal.** Implement the rank-log aggregator and normative HLS17 transition validator that loads A and B rank logs
   for a configuration and produces structured per-case status summaries for pytest.
2. **Prerequisites.** Steps 01, 12.
3. **Target files.**
   1. `xDiT/tests/component/harness/statuses.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_statuses_graph.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, HLS10–HLS40, RL10, PI30, FD30.6).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 9 and 10.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`statuses.md`: 1, 7–12).
5. **Open questions to ask the user before coding.** None (relies on rank-log record schema confirmed in Step 12).
6. **Scope and key invariants.**
   1. Determine `N` for each instance exclusively from `world_size` in rank 0's log of that instance (HL120): if rank
      0's log does not exist or has no `world_size`, that instance has no records for pytest. Never infer `N` from
      which files exist; missing rank logs among `0..N-1` are treated as empty logs.
   2. Validate HLS30 record syntax (`call` without `case`, `case` without `status`/`pass`, `case`+`call` without
      `status`) and validate every call/case status sequence per rank against the exact HLS17 normative transition
      table (rows 1–27, distinguishing A vs B allowed statuses and classes in HLS16), recording any illegal sequence as
      a harness-defect violation (PM40.1).
   3. Extract per case and per rank for A and B: case-level statuses, `pass=true` presence, last `phase=` per rank,
      instance-level `CRASHED`/`HANGED`/`UNSUPPORTED` records, every call's full status sequence, `files=` (A `DUMPED`
      outputs path) and `file=` (B `REPLAYED` outputs path), reasons, and call `warnings=` texts.
   4. Import no `torch`, `xfuser`, or `pytest`.
7. **Estimated production code lines.** ~140.
8. **Required tests.**
   1. `N` resolution from rank 0 (present, missing rank 0, missing `world_size`, missing rank 1 treated as empty).
   2. Every valid HLS17 transition path in A and in B accepted; illegal transitions (cycles, wrong instance such as
      `PRE_REPLAY` in A, skipping `PRE_FIDELITY`, wrong previous status, HLS30 field violations) flagged as violations.
   3. Extraction of A `DUMPED` output basename, B `REPLAYED` output basename, `pass=true`, warnings, and last `phase=`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_statuses_graph.py`.
   2. Checklist: all 27 rows of HLS17 encoded accurately; `N` never inferred from directory listing; no `torch`,
      `xfuser`, or `pytest` imports.

## Step 34: Outcome resolver (PM10–PM50, PM70–PM90)

1. **Goal.** Extend `harness/statuses.py` with the pure outcome resolver implementing PM10 ordering, PM20/PM30/PM40.1–
   PM40.4/PM50 status checks, IA50–IA60, IB10.6, PI30 partial-pass detection, and PM70/PM80/PM85/PM90 message builders.
2. **Prerequisites.** Step 33.
3. **Target files.**
   1. `xDiT/tests/component/harness/statuses.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_statuses_outcomes.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IA50, IA60, IB10.6, PI30, PM10–PM50, PM70, PM80, PM85,
      PM90, HL50, HL60).
   2. Handover notes: [spec_update.md](../../spec_update.md) (`statuses.md`: 2, 3, 6, 9–11; `pytest_integration.md`:
      9, 12).
5. **Open questions to ask the user before coding.**
   1. Confirm preferred message layout for PM70 error/failure details, PM85 instance-level crash/hang warnings, and
      PM90 call warnings where [requirements.md](../requirements.md) describes required contents rather than exact
      wording (note PM30 `"Passed in previous run"`, PI30 partial-pass text, and PM80 warning text are fixed verbatim
      in [requirements.md](../requirements.md)).
6. **Scope and key invariants.**
   1. Collect all warnings regardless of outcome (also in rerun mode):
      1. PM80: one warning per `(call_id, instance)` with `FIDELITY_FAILED` on >=1 rank when that instance's fidelity
         check override flag is set, using the exact verbatim string in PM80.
      2. PM85: one warning per instance with instance-level `CRASHED` or `HANGED`, naming instance, status, reason,
         and last `phase=` of each rank.
      3. PM90: one warning per `(call_id, instance, text)` from `warnings=` fields, naming call ID, instance, ranks,
         and text.
   2. Evaluate PM10 fixture-level outcome in exact order:
      1. Launcher nonzero exit (TD140) -> error (with launcher reason).
      2. PM30 (rerun mode only): all ranks of A and B have `case=<case_id> pass=true` -> skip (`"Passed in previous
         run"`). (If only some ranks have `pass=true`, do **not** skip; pass through to test function where PI30/PM40.3
         fails it with the exact PI30 message.)
      3. PM20: no matching rank pair `(r, r)` has both `DUMPED` in A and `REPLAYED` in B for at least one call of the
         case -> error (with PM70 details listing every rank, status, call ID, and reason).
      4. Otherwise: proceed to test function, returning (a) the comparable `(call_id, rank)` pairs (`DUMPED_A` +
         `REPLAYED_B`), and (b) the complete list of independent status-level failure reasons covering PM40.1–PM40.4
         (illegal HLS17 sequences, case-level statuses, partial `pass=true`, calls missing on any rank or missing
         required final statuses in A/B, `FIDELITY_FAILED` without override, `FIDELITY_READ_FAILED`/
         `FIDELITY_EXCEPTION` even with override, `CALL_A_NOT_FOUND`, `CALL_A_NOT_APPROPRIATE`, unclosed calls, etc.).
   3. Import no `torch`, `xfuser`, or `pytest`.
7. **Estimated production code lines.** ~140.
8. **Required tests.**
   1. PM10 precedence tests (launcher error beats skip, skip beats PM20 error, PM20 error when 0 `DUMPED_A`+`REPLAYED_B`
      pairs, test function reached when >=1 pair exists even if other ranks/calls failed).
   2. Fidelity override matrix (IA50/IA60): A-only override, B-only override, B inheriting A, `FIDELITY_FAILED` vs
      `FIDELITY_READ_FAILED`/`FIDELITY_EXCEPTION` with override on.
   3. Partial `pass=true` message exactness (PI30), `UNSUPPORTED` case -> PM20 error (not skip), cleanup crash ->
      PM85 warning without failing healthy cases, PM80 verbatim text, PM90 warning grouping by `(call_id, instance,
      text)`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_statuses_outcomes.py`.
   2. Checklist: exact verbatim messages for PM30, PI30, and PM80; PM10 precedence exact; all PM40.1–PM40.4 failure
      reasons collected without short-circuiting.

## Step 35: Metric computation, NaN/Inf guards, and TM20 output-name diff

1. **Goal.** Implement pure metric computation (`max_abs`, `rel_l2`, `cosine` in CPU float64), exact non-tensor
   comparison, NaN/Inf detection, strict `<` tolerance checks, and TM20 output-name diffing.
2. **Prerequisites.** Steps 05, 14.
3. **Target files.**
   1. `xDiT/tests/component/harness/checks.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_checks_metrics.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL150, TM10, TM20, TM30, TM35, TM40, TM50, TM70, PM40.5–
      PM40.6).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 5.1;
      [instance_a.md](../instance_a.md) section 9;
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`checks.md`: 6, 9, 10, 11, 12).
5. **Open questions to ask the user before coding.**
   1. How `float8` output tensors should be converted to `float64` for TM30 metrics (for example direct
      `.to(torch.float64)` on CPU) and what the check should report if a conversion raises
      ([spec_update.md](../../spec_update.md) `checks.md`: 11).
6. **Scope and key invariants.**
   1. TM20 / TM35 structure check: compare configured output names (`components[case_id].keys()`) against both A's and
      B's output dicts; report every unnamed output and every configured name absent from outputs, plus any key
      mismatch between A and B. Still check all outputs present in both A, B, and config.
   2. Leaf comparison per `(output_name, rank)`:
      1. Tensor or Python `float` (convert `float` to 0-D `torch.float64` tensor; convert tensors to CPU `float64`):
         check shape match, check NaN/Inf in A and in B separately (HL150, TM35; identify B NaN/Inf as a reference
         problem), compute `max_abs = max(|a - b|)`, `rel_l2 = ||a - b||_2 / ||b||_2` (`0.0` if both norms 0, `inf` if
         only `||b||_2 == 0`), and `cosine = <a, b> / (||a||_2 * ||b||_2)` (`nan` if either norm 0, reported only).
      2. Tolerance assertion uses **strict `<`** (`metric < tolerance`, never `<=` and never negated `not (metric >
         tol)`) so `NaN` fails and `tolerance == 0` never passes (TM70; [spec_update.md](../../spec_update.md)
         `checks.md`: 10).
      3. Non-tensor leaves (`int`, `bool`, `str`, `None`): exact type and value equality (note `bool` is a subclass of
         `int`, so check `type(a) is type(b) and a == b`); no numeric metrics produced.
7. **Estimated production code lines.** ~125.
8. **Required tests.**
   1. `max_abs`, `rel_l2` (normal, `0/0 -> 0.0`, `nonzero/0 -> inf`), `cosine` (normal, zero norm -> `nan`), Python
      `float` as 0-D tensor, `float8` conversion per confirmed rule.
   2. Strict `<` boundary tests (`metric == tol` fails, `tol == 0` fails, `NaN` fails), separate NaN/Inf detection in
      A vs B, shape mismatch, type mismatch (`1` vs `True`, tensor vs `float`), exact equality for `int`/`bool`/`str`/
      `None`.
   3. TM20 missing/extra output names (for both tensor and non-tensor outputs) and A-vs-B structure mismatch while still
      checking overlapping outputs.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_checks_metrics.py`.
   2. Checklist: `float8` handling confirmed with user; strict `<` used everywhere; `bool` vs `int` distinguished;
      empty tensor / zero-norm edge cases handled cleanly.

## Step 36: TM60/TM70 metrics file writer

1. **Goal.** Implement the append-only metrics file writer conforming to TM60, TM70, PI20.2.2, FD20, and HL160.
2. **Prerequisites.** Steps 01, 11.
3. **Target files.**
   1. `xDiT/tests/component/harness/metrics.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_metrics.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL160, TM60, TM70, PI20.2.2, FD20, FD40, UC6);
      [requirements_appendix_a.md](../requirements_appendix_a.md) (`metrics_file_path()`).
   2. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 7, 10, 11; `checks.md`: 4).
5. **Open questions to ask the user before coding.**
   1. Exact JSON key names, schema version number, and nesting format for TM70 records (fields: UTC ISO 8601
      `YYYY-MM-DDThh:mm:ssZ` timestamp, schema version, xDiT commit + dirty flag, GPU arch, run mode `"fresh"`/
      `"rerun"`, calls list with call ID, `<instance><rank_id> -> fidelity_passed` map, outputs list with output name
      and metrics dict mapping metric name to `{rank_id: val}` or `[tol, {rank_id: [val, passed]}]` — confirm JSON
      keys and stringified rank IDs).
   2. How `xdit_commit`, `xdit_dirty`, and `gpu_arch` should be obtained, and what fallback values to record in
      CPU-only harness tests or when `xDiT` has no git metadata.
6. **Scope and key invariants.**
   1. Path comes strictly from `metrics_file_path(metrics_root, config_name, case_id)` (Appendix A); create parent
      directories if absent; open in append mode (`"a"`, `encoding="utf-8"`); **never** delete or truncate (TM60).
   2. Write one JSONL line per test-function execution only when at least one metric value was computed (TM60).
   3. Encode float-typed metric value fields (`max_abs`, `rel_l2`, `cosine`) with HL160's `encode_float()` so `NaN`,
      `Infinity`, and `-Infinity` become `"NaN"`, `"Infinity"`, `"-Infinity"`, while keeping `json.dumps(...,
      allow_nan=False)` as a strict guard and never applying float-string decoding to string fields (HL160).
   4. Provide a matching reader helper using `decode_float()` on metric value fields for tests and tooling.
7. **Estimated production code lines.** ~115.
8. **Required tests.**
   1. Appending multiple records preserves prior lines; file not created/modified when zero metric values computed.
   2. Strict JSON round-trip with finite floats, `NaN` (zero-norm cosine), `Infinity` (`rel_l2` with zero B norm),
      `"-Infinity"`, confirming valid strict JSON on disk and string fields (`call_id`, `output_name`) untouched.
   3. Verification of every TM70 field (UTC timestamp format, schema version, commit/dirty, GPU arch, run mode,
      `<instance><rank>` fidelity flags, checked vs unchecked metric shapes).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_metrics.py`.
   2. Checklist: JSON schema keys, schema version, and metadata fallbacks confirmed with user; `allow_nan=False`
      enforced; file never deleted.

## Step 37: `pytest-check` test function runner and PI30 pass caching

1. **Goal.** Complete `harness/checks.py` with the full test-function execution logic: loading A and B outputs via
   `read_outputs()`, running all checks via `pytest-check` without early abort (PM60), combining status and numeric
   failures (PM50/PM70), writing the TM60 metrics record, and applying PI30 pass caching on pass.
2. **Prerequisites.** Steps 12, 16, 34, 35, 36.
3. **Target files.**
   1. `xDiT/tests/component/harness/checks.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_checks_runner.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (PM40, PM50, PM60, PM70, PI30, TM10–TM70).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) section 9.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`checks.md`: 2–7, 12).
5. **Open questions to ask the user before coding.**
   1. Whether to keep or remove `record_property` (JUnit XML metrics; not in [requirements.md](../requirements.md);
      [spec_update.md](../../spec_update.md) `checks.md`: 7).
   2. What the test function should do if `read_outputs()` fails on a `(call_id, rank)` pair that reached `DUMPED_A` +
      `REPLAYED_B` (for example record a `pytest-check` failure naming the file and error, including
      `TORCH_FORCE_WEIGHTS_ONLY_LOAD` if triggered, and continue checking remaining calls/ranks;
      [spec_update.md](../../spec_update.md) `checks.md`: 12).
6. **Scope and key invariants.**
   1. Run all checks via `pytest_check` (`check.fail(...)` / `check.is_true(...)`) before returning so pytest reports
      **every** independent failure reason (PM50, PM60):
      1. Record all status-level failures from Step 34 (PM40.1–PM40.4).
      2. For every comparable `(call_id, rank)` pair (`DUMPED_A` + `REPLAYED_B`), read A's capture outputs file and B's
         replay outputs file via `read_outputs()` (Step 16), run TM20/TM35/TM10 checks (Step 35), and accumulate
         metrics for TM70.
   2. Before raising/returning failure, if at least one metric value was computed, append the TM70 record to the case's
      metrics file (TM60, PM60).
   3. If `not check.any_failures()` (case passed all PM40.1–PM40.6 conditions) and `--xdit_no_cache_passed` is NOT set
      (PI30): append `case=<case_id> pass=true` (with UTC timestamp, strict JSON) to every rank log of A and B for the
      configuration, and delete the case's data files (A capture inputs/outputs and B replay outputs). When
      `--xdit_no_cache_passed` IS set, write no `pass=true` record and keep all data files.
   4. When any check failed, keep all data files and write no `pass=true` record.
7. **Estimated production code lines.** ~140.
8. **Required tests.**
   1. Passing case with `--xdit_no_cache_passed=False`: metrics appended, `pass=true` appended to all A and B rank
      logs, data files deleted.
   2. Passing case with `--xdit_no_cache_passed=True`: metrics appended, no `pass=true` written, data files kept.
   3. Failing cases: tolerance exceeded on one rank while another passes (both checked and recorded in metrics), status
      failure + passing tolerances (still fails, metrics still written, data files kept), multiple independent failures
      all listed in report, `read_outputs()` failure handled per confirmed rule, zero metrics computed -> metrics file
      not created/updated.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_checks_runner.py`.
   2. Checklist: both open questions confirmed with user; metrics written before failure return; PI30 deletes only the
      passed case's data files (never other cases' files or metrics files).
