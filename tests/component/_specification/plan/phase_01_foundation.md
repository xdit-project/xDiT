# Phase 01: Foundation modules

Master index: [plan.md](../plan.md). All steps in this phase are pure, torch-free, pytest-free modules with complete
up-to-date specifications and no open questions.

## Step 01: Appendix A codecs, names, and path helpers

1. **Goal.** Implement the canonical naming, reversible encoding, length checks, and directory-root validation
   functions defined in [requirements_appendix_a.md](../requirements_appendix_a.md).
2. **Prerequisites.** None.
3. **Target files.**
   1. `xDiT/tests/component/harness/names.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_names.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements_appendix_a.md](../requirements_appendix_a.md);
      [requirements.md](../requirements.md) (TD75, TD80, RL10, PI20.2.2, PI50, FD10, FD20, FD40).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 7.3;
      [component_paths.md](../component_paths.md) section 8.
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Implement the reference code of [requirements_appendix_a.md](../requirements_appendix_a.md): `NAME_MAX`,
      `CONFIG_NAME_MAX`, `TEST_ID_SEP`, `INSTANCES`, `_Codec`, `path_id_to_file_part()`,
      `path_id_from_file_part()`, `check_basename_length()`, `check_config_name()`, `tstcase_id()`,
      `parse_tstcase_id()`, `check_roots()`, `config_dir()`, `rank_log_name()`, `parse_rank_log_name()`,
      `data_file_name()`, `parse_data_file_name()`, `metrics_file_path()`, and `parse_metrics_file_path()`.
   2. Keep the exact distorted name `tstcase_id` so pytest never collects it as a test function.
   3. Preserve exact codec invariants: `_FILE_CODEC` (`not_first=".-"`) and `_TEST_ID_CODEC` round-trip every
      non-empty `str` (including surrogates via `"surrogatepass"`), and `decode()` rejects any non-canonical string.
   4. Import only Python standard library modules (`os`, `re`, `string`).
7. **Estimated production code lines.** ~120.
8. **Required tests.**
   1. Round-trip and rejection tests for `path_id_to_file_part()` / `path_id_from_file_part()` and `tstcase_id()` /
      `parse_tstcase_id()`, including ASCII paths, non-ASCII / CJK paths, leading `.` / `-`, invalid escapes, and
      empty strings.
   2. `check_config_name()`: valid names, 200-char boundary, empty, `.`, `..`, leading `.` or `-`, non-ASCII, non-`str`.
   3. `check_basename_length()` and `metrics_file_path()` at the 255-byte boundary (ASCII and multibyte UTF-8).
   4. `check_roots()` for equal paths, parent/child containment, symlinks, and disjoint directories.
   5. `rank_log_name()` / `parse_rank_log_name()` and `data_file_name()` / `parse_data_file_name()` including
      `<call_part>` containing `_`, invalid ranks (`bool`, negative, leading zeros), and invalid `<content_id>`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_names.py`.
   2. Checklist: matches [requirements_appendix_a.md](../requirements_appendix_a.md) behavior verbatim; no `torch`,
      `xfuser`, or `pytest` imports; all edge cases above pass.

## Step 02: CI-shared YAML loader and flag builders

1. **Goal.** Implement `harness/ci_shared.py` duplicating the reusable pieces of [run.py](../../../../../.ci/run.py)
   for YAML entry loading and command-line flag construction, marked for future CI refactoring.
2. **Prerequisites.** None.
3. **Target files.**
   1. `xDiT/tests/component/harness/ci_shared.py` (mandated by
      [ci_refactoring.md](../future_work/ci_refactoring.md) section 1.4).
   2. `xDiT/tests/component/harness_tests/test_ci_shared.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, TD20, TD30, TD50).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 3.1.1, 3.1.2, 3.1.5.5, 3.1.6.
   3. CI notes: [ci_refactoring.md](../future_work/ci_refactoring.md) sections 1–2.
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Export the set of permitted `Experiment` field names (`name`, `tags`, `runner`, `model`, `args`, `entrypoint`,
      `num_gpus`, `revision`; [ci_refactoring.md](../future_work/ci_refactoring.md) section 2.1).
   2. Implement YAML entry loading (`yaml.safe_load`, top-level must be a `list`, skip non-mapping items, select entry
      whose `name == entry`, do not validate unselected entries; [test_definition.md](../test_definition.md) section
      3.1.1).
   3. Implement two pure, non-mutating flag builders ([ci_refactoring.md](../future_work/ci_refactoring.md) sections
      2.4.3 and 2.5.1):
      1. `build_runner_flags(model, args)`: `--model <model>`, then each `args` key in insertion order (`bool` True ->
         flag only, `bool` False -> omitted, non-empty `list` -> flag + `str(item)` each, non-empty `dict` -> flag +
         `json.dumps(value)`, empty `list`/`dict` -> omitted, other including `None` -> flag + `str(value)`).
      2. `build_xdit_args(num_gpus, model, args)`: prepends `--nproc_per_node=<num_gpus>` when `num_gpus` is not `None`,
         followed by `build_runner_flags(model, args)`.
   4. Mark every duplicate in comments/docstrings as shared with CI, naming the counterpart in
      [run.py](../../../../../.ci/run.py) and its item in [ci_refactoring.md](../future_work/ci_refactoring.md)
      section 2.
   5. Import no `torch`, `xfuser`, or `pytest`; never import `.ci/run.py`.
7. **Estimated production code lines.** ~90.
8. **Required tests.**
   1. YAML loading: both `None` -> empty dict, only one set -> error, missing/invalid YAML, non-list top level,
      skipping non-mapping list items, unselected invalid entries ignored, missing entry name -> error, valid entry
      returned.
   2. Flag builders: ordering preservation, `bool` `True`/`False`, empty and non-empty `list`/`dict`, `None` value in
      `args` producing `--<key> None`, `num_gpus` set vs `None`, input `args` dict not mutated.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_ci_shared.py`.
   2. Checklist: matches [test_definition.md](../test_definition.md) sections 3.1.1, 3.1.2, 3.1.5.5, 3.1.6 and
      [ci_refactoring.md](../future_work/ci_refactoring.md) sections 1–2; CI-shared markers present; no `torch`,
      `xfuser`, or `pytest` imports.

## Step 03: Component path syntax parser

1. **Goal.** Implement `harness/component_paths.py` with `PathElement`, `ComponentPath`, and
   `parse_component_path()` for collection-time path syntax validation.
2. **Prerequisites.** None.
3. **Target files.**
   1. `xDiT/tests/component/harness/component_paths.py` (mandated by
      [component_paths.md](../component_paths.md) section 1.4.1).
   2. `xDiT/tests/component/harness_tests/test_component_paths.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP20, CP30, CP50, CP60, CP140, HL100).
   2. Up-to-date specification: [component_paths.md](../component_paths.md) sections 1.4.1 and 2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 9.1).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Frozen dataclasses `PathElement(name: str, indexes: tuple[str, ...], call_number: int | None)` with property
      `text` (name and indexes as written without `:number`) and `ComponentPath(text: str, elements: tuple[PathElement, ...])`.
   2. Left-to-right parser matching [component_paths.md](../component_paths.md) section 2.1–2.2:
      1. Name: `str.isidentifier()` and `unicodedata.is_normalized("NFKC", name)`; non-NFKC error message includes the
         NFKC form.
      2. Bracket text: non-empty; every character is `-` or satisfies `("_" + c).isidentifier()`; no NFKC rule.
      3. Call number: ASCII digits `[0-9]+` only (leading zeros permitted; non-ASCII digits rejected); `:0` permitted on
         non-last elements and rejected on the last element (CP60).
      4. Reject leading/trailing dots, empty elements, unclosed brackets, trailing characters after `:number`, and
         whitespace.
   3. Raise `ValueError` with requirement ID, path, and 0-based error position. Do not alter `text`.
   4. Import no `torch`, `xfuser`, rank log, or `pytest`.
7. **Estimated production code lines.** ~110.
8. **Required tests.**
   1. Valid paths: single element, dotted paths, multiple bracket indexes, negative/hyphenated/string keys (`[0]`,
      `[-1]`, `[2-1]`, `[q]`), non-ASCII NFKC names (`é`), leading-zero call numbers (`:03`), `:0` on non-last
      element (`pipe.vae:0.decode`).
   2. Every error case of [component_paths.md](../component_paths.md) section 2.3: empty path, leading/trailing dot,
      empty element, whitespace, invalid identifier, non-NFKC name (verifying NFKC suggestion in message), empty `[]`,
      unclosed `[`, invalid bracket character, non-ASCII digit in call number (`٣`), negative call number, `:0` on last
      element, requirement ID and position included in error message.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_component_paths.py`.
   2. Checklist: matches [component_paths.md](../component_paths.md) section 2 verbatim; no `torch`, `xfuser`, or
      `pytest` imports; `PathElement.text` preserves exact written form.

## Step 04: Pure RL80 replay-list algorithms

1. **Goal.** Implement `harness/replay_lists.py` with the pure functions `compare_replay_lists()`, `calls_of_a()`,
   and `calls_not_found()` plus dataclasses `Mark`, `Comparison`, and `ListsOfA`.
2. **Prerequisites.** None.
3. **Target files.**
   1. `xDiT/tests/component/harness/replay_lists.py` (mandated by
      [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness_tests/test_replay_lists.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL80, RL100, HLS17 rows 20, 26, 27, HL50, HL120).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.3, 6.2, 6.3, 6.4.2, 6.4.6.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 10).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Dataclasses: `Mark(call_id: str, case_id: str, reason: str | None)`,
      `Comparison(final: list[str], marks: list[list[Mark]])`, and
      `ListsOfA(calls: list[str], not_appropriate: dict[str, tuple[list[int], list[int]]], not_found: list[tuple[str, str]])`.
   2. `compare_replay_lists(lists)`: reject empty `lists` or duplicate `call_id` within any rank's list with
      `ValueError`. On mismatch steps, mark each rank's current call with
      `RL80: the current calls of the ranks differ: rank 0: <call_id>; rank 1: no current call; ...`, then mark all
      remaining unmarked non-final items of the step's cases on that rank with `reason=None` in ascending `lists[i]`
      order (never case-grouped). Maintain the complexity bound of [instance_a.md](../instance_a.md) section 6.2.5.5.
   3. `calls_of_a(final_replay_list, a_rank_calls)`: reject empty `a_rank_calls` with `ValueError`. Accept calls that
      are in `dumped_ids` and not in `mismatched_ids` on all ranks of A; map every other call in `final_replay_list`
      to `(missing_dumped_ranks, mismatched_ranks)` in ascending rank order.
   4. `calls_not_found(dumped_of_a, recorded_calls, case_level_cases)`: validate unique `call_id`s in `dumped_of_a`
      with `ValueError`; return items whose `call_id` is not in `recorded_calls` and whose `case_id` is not in
      `case_level_cases`, preserving `dumped_of_a` order.
   5. Import no `torch`, `xfuser`, rank log, or `pytest`.
7. **Estimated production code lines.** ~130.
8. **Required tests.**
   1. All cases listed in [spec_update.md](../../spec_update.md) (`harness_tests.md`: 10): equal lists, single-rank
      (`W == 1`), all-empty lists, one rank empty, missing call on one rank, extra call on one rank, swapped call
      order, interleaved calls of multiple cases in one mismatch step (verifying `lists[i]` order), matching call
      appended to `final` after a mismatch step, calls already in `final` preserved, collateral `CASE_CALLS_MISMATCH`
      (HL50), `reason` present only on current-call mark, `ValueError` on empty input and duplicate `call_id`s.
   2. `calls_of_a()`: all ranks dumped cleanly, missing DUMPED on subset of ranks, `CASE_CALLS_MISMATCH` on subset of
      ranks, both conditions combined, empty `a_rank_calls` -> `ValueError`.
   3. `calls_not_found()`: unrecorded calls returned in order, recorded calls (including open calls) excluded,
      case-level status cases excluded, duplicate `call_id` -> `ValueError`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_replay_lists.py`.
   2. Checklist: exact match with [instance_a.md](../instance_a.md) sections 6.2 and 6.4.2; interleaved-case ordering
      verified; complexity bound respected; no `torch`, `xfuser`, or `pytest` imports.
