# Step 14: Strict JSON helper, `weights_only_env`, and `RankInput`

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement the strict JSON helper, `harness/weights_only_env.py` and
   `harness/rank_input.py`. All three import no torch.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (package skeleton), Step 13 (gate: E13.3, E13.5, E13.6 and Q14.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/json_codec.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `xDiT/tests/component/harness/weights_only_env.py` (mandated: instance_a_2_3.md: 2.3, [instance_a_7_4.md](../instance_a_7_4.md): 7.4.5).
   3. `xDiT/tests/component/harness/rank_input.py` (mandated: [instance_a_2_2.md](../instance_a_2_2.md): 2.2.1, instance_a_2_3.md: 2.3).
   4. `<harness tests>/test_json_codec.py` (suggested; location from Step 01).
   5. `<harness tests>/test_weights_only_env.py` (suggested; location from Step 01).
   6. `<harness tests>/test_rank_input.py` (suggested; location from Step 01).

   Each module has its own test file. Reason: other modules also use `json_codec.py`, and `rank_input.py` does not use `weights_only_env.py`, so the tests of these two modules do not belong to the tests of the rank input.
4. **Authoritative references.**
   1. Requirements: HL160 ([requirements_HL.md](../requirements_HL.md)).
   2. Up-to-date specification: instance_a_2_2.md: 2.2, instance_a_2_3.md: 2.3, [instance_a_2_5.md](../instance_a_2_5.md): 2.5.6, instance_a_7_4.md: 7.4.5, [files_new_1.md](../files_new_1.md): 1.
   3. [su_processes.md](../../su_processes.md): 12;
      [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 17.
   4. Facts: [weights-only-env-override.md](../_facts/weights-only-env-override.md), [json-loads-not-strict.md](../_facts/json-loads-not-strict.md) (the hooks of the decoder), [json-surrogate-writes.md](../_facts/json-surrogate-writes.md).
   5. Gate locations: the table of Step 13 for E13.3, E13.5 and E13.6.
   6. Design basis: none.
5. **Answers to single-step questions.**
   1. Q14.1: The encoder raises `TypeError` for a value of a type outside the permitted set and for a `dict` key that is
      not an exact `str`, and `ValueError` for a non-finite `float` and for a circular reference (files_new_1.md: 1.4).
6. **Scope and key invariants.**
   1. Strict JSON helper:
      1. One function validates and encodes a value for the rank-log records and the rank input. It accepts only
         the exact built-in types (`type(v) in (str, int, float, bool, type(None), list, tuple, dict)`), finite
         `float` values (`math.isfinite`) and exact `str` keys on each `dict`, at the top level and nested, and it
         encodes with `json.dumps(..., allow_nan=False)` (HL160; instance_a_2_5.md: 2.5.6;
         files_new_1.md: 1.3-1.4). Rationale for the check of the keys in
         the helper: `json.dumps()` writes an `int` key as a string without an error. The sources give the rule
         of the exact types only for the rank logs and the rank input. The gates of the other JSON texts of the
         harness (the launcher input, E52.1; the metrics file, E65.3) say whether those texts use this function.
      2. `ensure_ascii` follows E13.3. The decoding follows E13.5. The exception type follows Q14.1.
      3. Rank logs and rank inputs have no float-string coding (HL160; instance_a_2_2.md: 2.2.2). The module also holds `encode_float()` and `decode_float()` with the code of HL160. They serve
         only the metric value fields of TM70 ([requirements_TM.md](../requirements_TM.md)), in the metrics file code of Step 70. Their place in this module is
         that of files_new_1.md: 1.2. Rationale: HL160 defines the float strings together
         with strict JSON, and this module imports no torch and no pytest, so the pytest part can use it.
      4. The module imports no torch, no xfuser and no pytest, because `rank_input.py` and `rank_log.py` import it
         (instance_a_2_3.md: 2.3.3).
   2. `forced_weights_only_value(environ: Mapping[str, str]) -> str | None` of `weights_only_env.py` returns the
      value of `TORCH_FORCE_WEIGHTS_ONLY_LOAD` in `environ` when `value.lower()` is one of `"1"`, `"y"`, `"yes"`
      and `"true"`, and `None` otherwise. A comment marks the rule as a copy of the rule of torch, with the link of
      instance_a_7_4.md: 7.4.5. The module imports no torch, no xfuser, no rank log and no
      pytest (instance_a_2_3.md: 2.3).
   3. `RankInput` (instance_a_2_2.md: 2.2):
      1. The fields of instance_a_2_2.md: 2.2.3: `instance`, `config_dir`, `flags`, `expected_flags`, `expected_fields`,
         `cases` and `reference` (`dict[str, object] | None`, `None` in A).
      2. `__post_init__()` and `to_json()` require `reference is None` for `"A"` and `isinstance(reference, dict)`
         for `"B"`. `to_json()` writes no `"reference"` key for `"A"` (instance_a_2_2.md: 2.2.4). instance_a_2_2.md: 2.2.4 gives these
         two methods no other check, and the step adds none.
      3. `from_json()` checks all of these (instance_a_2_2.md: 2.2.4): the decoded root is a `dict` with the exact permitted
         key set (no unknown key; `"reference"` present if and only if `instance == "B"`, and then a `dict`);
         `instance in ("A", "B")`; `config_dir` is a non-empty absolute path (`os.path.isabs`); `flags`,
         `expected_flags`, `expected_fields` and `cases` are `list` objects whose elements are all `str`; `cases`
         is not empty and has no empty string and no duplicate.
      4. `to_json()` and `from_json()` use the helper of item: 6.1, with the text form of E13.6 and the decoding of
         E13.5. `to_json()` does not escape `$` (instance_a_2_2.md: 2.2.2).
      5. The exception types follow E13.6.
      6. The module imports no torch, no xfuser and no pytest (instance_a_2_3.md: 2.3).
   4. Not in this step:
      1. the writer of the rank log (Step 15) and the reader (Step 37);
      2. the inner fields of `reference` and their check in `InstanceB.__init__()` (Stage 2, E32.3);
      3. the `$` escaping of the rank input (Step 29) and the check of its length (launcher, Stage 4);
      4. the checks of `sys.argv`, `LOCAL_RANK` and `LOCAL_WORLD_SIZE` in `main()` (Step 28).
7. **Estimated production code lines.** About 120.
8. **Required tests.**
   1. Helper: each permitted type, also nested, encodes; `NaN` and the infinities, a key that is not an exact `str`
      (an `int`, an instance of a `str` subclass), a value of a subclass (for example an `IntEnum` member), and a
      circular reference raise; text with characters other than ASCII has the form of E13.3; the decoding rejects
      what E13.5 names; `encode_float()` and `decode_float()` give a round trip for `NaN`, both infinities and a
      finite value.
   2. `forced_weights_only_value()`: `"1"`, `"Y"`, `"yes"` and `"TRUE"` return the value; an absent variable, `""`,
      `"0"` and `"false"` return `None`.
   3. `RankInput`: a round trip for A and for B; the JSON object of A has no `"reference"` key, and B keeps its
      `reference`; a field text with `$`, `$$`, `$local_rank` and `${local_rank}` is the same after `to_json()` and
      `from_json()`; `from_json()` rejects each invalid input of item: 6.3.3 (one test case for each rule, also a
      missing key); `__post_init__()` and `to_json()` reject a `reference` in A and a missing `reference` in B.
   4. Imports, in a fresh interpreter (a child process): after `import harness.rank_input`,
      `import harness.weights_only_env` and the import of the helper module, `sys.modules` has no `torch` and no
      `xfuser` module, none of their submodules, and no `pytest` module
      (su_harness_tests_new_file.md: 17; instance_a_2_3.md: 2.3.3-2.3.4). The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md): 2.5).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_json_codec.py <harness tests>/test_weights_only_env.py <harness tests>/test_rank_input.py`, started as Step 01 defines.
   2. Checklist:
      1. the checks of `from_json()` are those of instance_a_2_2.md: 2.2.4, and
         `__post_init__()` has only the `reference` rule;
      2. the code follows the definitions at the locations of E13.3, E13.5 and E13.6 and the answer to Q14.1;
      3. each `json.dumps()` call has `allow_nan=False`;
      4. the import test runs in a child process.
