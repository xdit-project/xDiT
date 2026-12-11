# Stage 1: path to milestone M1

Master index: [plan.md](../plan.md). This file holds Steps 13-31. The stage builds the rank program of instance A for
the best case: the rank input, the rank-log writer, the device helpers, the data files, the runner adapter, a minimal
fake runner, the phases and the rank entrypoint. It reaches milestone M1 (Step 31): on the configuration
`wan2_2.default.gfx950` with 5 steps and 8 GPUs, with torchrun started directly, without the launcher and without
pytest, each rank of A dumps the calls of the cases, reads them back, replays them, and writes a fidelity status and
`finished=true`. Stage 3 adds the parts that the best case does not need (the support checks, FD30.4 and FD30.5).

## Step 13: Specification gate: rank-log record format and `RankInput` JSON form

1. **Type and goal.** `gate`. The step contains no coding. It makes sure that the specification defines the format
   of the rank-log records and the JSON form of the rank input before Steps 14 and 15 write code for them. It also
   collects the answers to the single-step questions of Steps 14-16.
2. **Prerequisites.** None. The step can run before the code steps of Stage 0 are done ([plan.md](../plan.md)
   section 3.3.6).
3. **Shared entities.**
   1. **E13.1: Record fields: keys and value types.**
      1. Undefined:
         1. No up-to-date file states the general rule (each line is one JSON object, and the key of a field is its
            name in the `name=value` notation) and holds one list of all record fields with the key and the JSON
            value type of each. [index.md](../index.md) section 5.3 and [instance_a.md](../instance_a.md) section
            2.6.2 point to [files.md](../files.md) for the encoding and the names of the fields, and `files.md` has
            no definition of the rank-log records. [spec_update.md](../../spec_update.md) (`files.md`: 14, 19, 20
            and 21) lists the fields to add.
         2. [instance_a.md](../instance_a.md) section 2.5.2.1 says that `files.md` names the field of the timestamp,
            while section 2.5.2 names the reserved key `timestamp`.
         3. The definitions of E13.1-E13.4 must cover each record of a rank log: the records that a rank writes,
            and the records that the append helper of Step 37 writes for the launcher
            (`started=false world_size=<N>`, RL10; the status records of TD120) and for the pytest part
            (`case=<case_id> pass=true`, PI30). E36.4 (Step 36) asks whether one encoder serves the writer and the
            helper.
      2. Fixed by the sources:
         1. A record is one line of strict JSON with its `\n`. The writer makes it from a `dict` of fields
            (`write(fields)`), and a reader gets the fields as `record.get("status")`, `record["call"]` and
            `record["case"]` ([instance_a.md](../instance_a.md) sections 2.5.2 and 6.4.1.1).
         2. The value types that the writer accepts ([instance_a.md](../instance_a.md) section 2.5.6).
         3. `timestamp`: UTC, ISO 8601 `YYYY-MM-DDThh:mm:ssZ`, in each record (RL10;
            [instance_a.md](../instance_a.md) section 2.5.2).
         4. `duration_excluded`: a finite `float`, only in the records of phase=run, `0.0` in the record `phase=run`
            (RL70; [instance_a.md](../instance_a.md) section 2.5.4).
         5. `started` and `world_size` (RL30; RL10 for the record `started=false world_size=<N>` of the launcher; W
            is `int(LOCAL_WORLD_SIZE)`, [instance_a.md](../instance_a.md) section 2.6.1.2); `runner_factory`
            (section 2.2.6.4); `phase` with one of six names (section 2.5.2); `flags`, a list of `str`, and
            `finished` (section 2.6.2).
         6. `status`, `reason`, `case` and `call` (HLS30, RL10). `case` and `call` are `str`
            ([instance_a.md](../instance_a.md) section 6.4.1.1). The reason of the instance-level UNSUPPORTED joins
            the reasons with `; ` (section 3.4.4).
         7. `exception` with the text `<type>: <message>`, and `traceback` with the formatted traceback
            ([instance_a.md](../instance_a.md) section 2.7.2.1).
         8. `files`: a list of two lists of basenames, the inputs file and the outputs file (RL60.1;
            [instance_a.md](../instance_a.md) section 5.2.3.2; [spec_update.md](../../spec_update.md) `files.md`:
            19). `file`: one basename ([instance_a.md](../instance_a.md) sections 7.2.1 and 7.2.7).
         9. `call_rule`, `mechanism`, `element` and `cases` of the interception records
            ([component_paths.md](../component_paths.md) section 5.6.1; [instance_a.md](../instance_a.md) section
            5.1.3).
         10. `pass` in the record `case=<case_id> pass=true` (PI30). E13.4 covers `warnings`.
      3. Candidate owning file (candidate; the user decides): [instance_a.md](../instance_a.md) section 2.5.2.1 for the
         key `timestamp`; [files.md](../files.md) (the format of the rank-log records, [index.md](../index.md)
         section 6.10) or [instance_a.md](../instance_a.md) section 2.6.2 for the general rule and the list.
      4. Used by: Steps 15, 25, 26, 27 and 28 (records that a rank writes), Step 30 (the form of the records in its
         tests), Step 37 (reader, record model, append helper), and Steps 57 and 72 (the records that they append). The
         entities E36.1, E36.2 and E36.4 (Step 36) build on this entity.
      5. User decisions: the key of the timestamp is `timestamp`, and `instance_a.md` states it in place of the
         pointer to `files.md`.
   2. **E13.2: JSON type of `started`, `finished`, `pass` and `world_size`.**
      1. Undefined:
         1. `started`, `finished` and `pass`: the JSON values `true` and `false`, or the strings `"true"` and
            `"false"`.
         2. `world_size`: a JSON number, or a string.
      2. Fixed by the sources: only the `name=value` notation: `started=true world_size=<W>` (RL30),
         `started=false world_size=<N>` (RL10), `finished=true` ([instance_a.md](../instance_a.md) section 2.6.2)
         and `pass=true` (PI30). The writer accepts `bool` and `int` values ([instance_a.md](../instance_a.md)
         section 2.5.6). W is `int(LOCAL_WORLD_SIZE)` (section 2.6.1.2).
      3. Candidate owning file (candidate; the user decides): the file of E13.1.
      4. Used by: Step 28 (`started`, `finished`), Step 30 (the form of the records in its tests), Step 37 (record
         model), Step 57 (`started=false`), Step 72 (`pass`). The entity E36.4 (Step 36) builds on this entity.
      5. User decisions: none.
   3. **E13.3: `ensure_ascii`.**
      1. Undefined:
         1. `ensure_ascii=True` or `ensure_ascii=False` for the rank-log records, also for the records that the
            append helper of Step 37 writes
            ([spec_update.md](../../spec_update.md) `files.md`: 10, "Say how the records are written").
         2. The same choice for the text of `RankInput.to_json()`, which goes into one command-line argument
            ([instance_a.md](../instance_a.md) section 2.2.2).
         3. Whether one value applies to every JSON text that the harness writes (also the launcher input of E52.1
            and the metrics file of E65.3). If not, the strict JSON helper of Step 14 needs a parameter for it.
      2. Fixed by the sources: the rank creates its rank log with `encoding="utf-8"`
         ([instance_a.md](../instance_a.md) section 2.5.1). These fields can hold characters other than ASCII:
         `case`, `call`, `element`, `cases`, `flags`, `exception`, `traceback`, `reason` and `runner_factory`
         ([spec_update.md](../../spec_update.md) `files.md`: 10).
      3. Candidate owning file (candidate; the user decides): the file of E13.1.
      4. Used by: Steps 14, 15 and 37, Step 30 (the form of the records in its tests), and through E52.1 and E65.3
         Steps 58 and 70. The entity E36.4 (Step 36) builds on this entity.
      5. User decisions: none.
   4. **E13.4: Form of `warnings=`.**
      1. Undefined:
         1. A status record of a call without warnings: no key `warnings`, or `"warnings": []`
            ([spec_update.md](../../spec_update.md) `files.md`: 17, where the recommendation "no field" is
            "Not confirmed"). [instance_a.md](../instance_a.md) sections 5.2.3.2, 5.2.4 and 7.2.8 point to `files.md`
            for this form.
         2. The records that have no call (case-level and instance-level statuses, `phase=`, `exception=` and the
            other records of [instance_a.md](../instance_a.md) section 2.6.2): never a key `warnings`, or the form
            of a call status record without warnings.
         3. The records that the append helper of Step 37 writes, which come from a process without a list of
            warnings: the status records that the launcher appends (TD120), the record
            `started=false world_size=<N>` (RL10) and the record `case=<case_id> pass=true` (PI30). Do they have
            the form of a call status record without warnings, or never a key `warnings`?
      2. Fixed by the sources: `warnings` is a list of `str` on a status record of a call
         ([spec_update.md](../../spec_update.md) `files.md`: 17). The rank writes the list of the call into the
         next status record of the call and then empties the list (FD30.6). The record that ends a call of the
         capture or the procedure of a replay carries the warnings ([instance_a.md](../instance_a.md) sections
         5.2.4 and 7.2.8). PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE have the form of a record without
         warnings (section 7.2.8).
      3. Candidate owning file (candidate; the user decides): the file of E13.1.
      4. Used by: Steps 25, 26 and 27 (the callers of the writer give the field; the writer of Step 15 does not add it),
         Step 30 (the form of the records in its tests), Step 37 (record model and append helper), Step 44 (the first
         warnings) and Step 57 (appended records). The entity E36.4 (Step 36) builds on this entity.
      5. User decisions: none.
   5. **E13.5: Strict decoding.**
      1. Undefined:
         1. Whether `RankInput.from_json()` and the reader of the rank logs reject the literals `NaN`, `Infinity`
            and `-Infinity`. `json.loads()` of Python accepts them by default.
         2. Whether they reject a JSON object that has one key two times. `json.loads()` keeps the last value
            without an error, so the check of the exact key set of `RankInput.from_json()` does not see it.
      2. Fixed by the sources: each write uses `allow_nan=False` (HL160). Rank logs and rank inputs have no
         float-string decoding (HL160; [instance_a.md](../instance_a.md) sections 2.2.2 and 2.5.6). These are rules
         for the write; no source has a rule for the read.
      3. Candidate owning file (candidate; the user decides): [instance_a.md](../instance_a.md) section 2.2.2 for the
         rank input; the file of E13.1 for the rank logs.
      4. Used by: Step 14 (`RankInput.from_json()` and the helper), Step 37 (reader), through E52.1 Step 58, and Step 70
         only if the answer of Q70.1 (Step 65) adds a reader of the metrics file. The entity E36.1 (Step 36) builds on
         this entity.
      5. User decisions: none.
   6. **E13.6: `RankInput` JSON form.**
      1. Undefined:
         1. The text form of `to_json()` besides strict JSON: `ensure_ascii` (E13.3), the separators and the order
            of the keys. The launcher limits the length of the `$`-escaped text
            ([instance_a.md](../instance_a.md) section 2.2.2), and the command builder prints the command
            ([spec_update.md](../../spec_update.md) `processes.md`: 11).
         2. The exception types that `from_json()`, `__post_init__()` and `to_json()` raise for a check that fails.
            `main()` of the rank (Step 28) turns each such error into a reason on stderr and the return value `1`
            ([instance_a.md](../instance_a.md) section 2.2.4), and the launcher builds the rank input with
            `to_json()` ([spec_update.md](../../spec_update.md) `processes.md`: 12).
         3. The strictness of the decoding (E13.5).
      2. Fixed by the sources: one JSON object, strict JSON, one command-line argument, and no `$` escaping in
         `to_json()` ([instance_a.md](../instance_a.md) section 2.2.2); the fields and their types (section 2.2.3);
         the checks, and the method that runs each check (section 2.2.4); no `"reference"` key in A (sections 2.2.3
         and 2.2.4). The inner fields of `reference` are not a part of this entity: E32.3 (Step 32) covers them.
      3. Candidate owning file (candidate; the user decides): [instance_a.md](../instance_a.md) section 2.2, which owns
         the interface between the launcher and the rank (section 2.2.1).
      4. Used by: Steps 14, 28 and 29, and Step 55 (the pre-flight checks of the launcher). The entity E32.3 (Step 32)
         refers to this entity.
      5. User decisions: none.
4. **Single-step questions.**
   1. Step 14:
      1. **Q14.1.** Which exception type does the strict JSON helper raise for a value that it rejects (a type
         outside the permitted set, a `dict` key that is not an exact `str`, a non-finite `float`, a circular
         reference)? Evidence: [instance_a.md](../instance_a.md) section 2.5.6 lists the checks and handles "any
         `Exception`" of them in the same way. No source names a type.
   2. Step 15:
      1. **Q15.1.** Which parameters does the constructor of `RankLogWriter` have, and which members tell
         `end_rank()` that the writer is open and close it? Evidence: [instance_a.md](../instance_a.md) section
         2.5.1 gives the call `open(path, "x", encoding="utf-8")` and the parts of `path` (`config_dir`,
         `rank_log_name(instance, rank)`), and section 2.7.1 says "closes `writer` if it is not `None` and open".
         No source gives a signature or a member name. Step 28 calls the constructor.
      2. **Q15.2.** What does `start_phase(name)` do for a name that is not one of the six phase names: does it
         raise to the caller (which type), or does it end the rank as section 2.5.6 says? Evidence:
         [instance_a.md](../instance_a.md) section 2.5.2 says only "validates `name`"; section 2.5.6 names
         "validation" among the errors that end the rank, in the text about the field values.
      3. **Q15.3.** What does `end_with_exception()` write when the format of the traceback raises: a record
         `exception=` without `traceback=`, a record with a replacement text, or no record? Evidence:
         [instance_a.md](../instance_a.md) section 2.7.2.1 requires independent `try ... except BaseException:`
         blocks and gives a fallback only for the message (`type(e).__name__` if `str(e)` raises).
   3. Step 16:
      1. **Q16.1.** Which exception type does `set_rng_states()` raise for a `states` value that does not match
         the configured mode? Evidence: [instance_a.md](../instance_a.md) section 2.8.3.6 says "validates that
         `states` matches the configured mode" and names no exception. Section 2.8.3 names `RuntimeError` only for
         a call before `configure_mode()`.
5. **Procedure** ([plan.md](../plan.md) section 3.3.4).
   1. The agent that runs this step compares each entity of item 3 with the sources. It does not ask again what
      the sub-items "Fixed by the sources" cite.
   2. It shows the user the exact list of what is not defined, and the questions of item 4. Then it stops. It
      writes no code and no provisional answer.
   3. The user has the specification updated in a specification session, and answers the questions of item 4.
   4. The agent checks each entity again. It writes the file and the section of each definition into the table of
      item 6, and each answer into item 5 of the step that uses it. Each of these edits is a protected document
      modification that the user approves ([plan.md](../plan.md) section 3.2.8).
   5. A step is blocked only by the entities and the questions of this step that it uses
      ([plan.md](../plan.md) section 3.3.5). Its prerequisites name them.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E13.1 Record fields: keys and value types | |
   | E13.2 JSON type of `started`, `finished`, `pass` and `world_size` | |
   | E13.3 `ensure_ascii` | |
   | E13.4 Form of `warnings=` | |
   | E13.5 Strict decoding | |
   | E13.6 `RankInput` JSON form | |

7. **Pass criteria.**
   1. Each entity of item 3 has a location in the table of item 6, and the text at that location answers each
      "Undefined" sub-item of the entity.
   2. Each question of item 4 has its answer in item 5 of Step 14, 15 or 16.

## Step 14: Strict JSON helper, `weights_only_env`, and `RankInput`

1. **Type and goal.** `code`. Implement the strict JSON helper, `harness/weights_only_env.py` and
   `harness/rank_input.py`. All three import no torch.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (package skeleton), Step 13 (gate: E13.3, E13.5, E13.6 and Q14.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/json_codec.py` (suggested). [spec_update.md](../../spec_update.md)
      (`files.md`: 14) requires a module of the encoding that imports no torch, and names no file.
   2. `xDiT/tests/component/harness/weights_only_env.py` (mandated: [instance_a.md](../instance_a.md) sections 2.3
      and 7.4.5).
   3. `xDiT/tests/component/harness/rank_input.py` (mandated: [instance_a.md](../instance_a.md) sections 2.2.1 and
      2.3).
   4. `<harness tests>/test_rank_input.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL160).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.2, 2.3, 2.5.6 and 7.4.5.
   3. [spec_update.md](../../spec_update.md) (`files.md`: 10, 11 and 14; `processes.md`: 12;
      `harness_tests.md (new file)`: 17).
   4. Facts: [weights-only-env-override.md](../_facts/weights-only-env-override.md).
   5. Gate locations: the table of Step 13 for E13.3, E13.5 and E13.6.
   6. Design basis: none.
5. **Answers to single-step questions.**
   1. Q14.1: not answered (asked in Step 13).
6. **Scope and key invariants.**
   1. Strict JSON helper:
      1. One function validates and encodes a value for the rank-log records and the rank input. It accepts only
         the exact built-in types (`type(v) in (str, int, float, bool, type(None), list, tuple, dict)`), finite
         `float` values (`math.isfinite`) and exact `str` keys on each `dict`, at the top level and nested, and it
         encodes with `json.dumps(..., allow_nan=False)` (HL160; [instance_a.md](../instance_a.md) section 2.5.6;
         [spec_update.md](../../spec_update.md) `files.md`: 11 and 14). Rationale for the check of the keys in
         the helper: `json.dumps()` writes an `int` key as a string without an error. The sources give the rule
         of the exact types only for the rank logs and the rank input. The gates of the other JSON texts of the
         harness (the launcher input, E52.1; the metrics file, E65.3) say whether those texts use this function.
      2. `ensure_ascii` follows E13.3. The decoding follows E13.5. The exception type follows Q14.1.
      3. Rank logs and rank inputs have no float-string coding (HL160; [instance_a.md](../instance_a.md) section
         2.2.2). The module also holds `encode_float()` and `decode_float()` with the code of HL160. They serve
         only the metric value fields of TM70, in the metrics file code of Step 70. Their place in this module is
         an implementation choice, and no source fixes it. Rationale: HL160 defines the float strings together
         with strict JSON, and this module imports no torch and no pytest, so the pytest part can use it.
      4. The module imports no torch, no xfuser and no pytest, because `rank_input.py` and `rank_log.py` import it
         ([instance_a.md](../instance_a.md) section 2.3.3; [spec_update.md](../../spec_update.md) `files.md`:
         14).
   2. `forced_weights_only_value(environ: Mapping[str, str]) -> str | None` of `weights_only_env.py` returns the
      value of `TORCH_FORCE_WEIGHTS_ONLY_LOAD` in `environ` when `value.lower()` is one of `"1"`, `"y"`, `"yes"`
      and `"true"`, and `None` otherwise. A comment marks the rule as a copy of the rule of torch, with the link of
      [instance_a.md](../instance_a.md) section 7.4.5. The module imports no torch, no xfuser, no rank log and no
      pytest (section 2.3).
   3. `RankInput` ([instance_a.md](../instance_a.md) section 2.2):
      1. The fields of section 2.2.3: `instance`, `config_dir`, `flags`, `expected_flags`, `expected_fields`,
         `cases` and `reference` (`dict[str, object] | None`, `None` in A).
      2. `__post_init__()` and `to_json()` require `reference is None` for `"A"` and `isinstance(reference, dict)`
         for `"B"`. `to_json()` writes no `"reference"` key for `"A"` (section 2.2.4). Section 2.2.4 gives these
         two methods no other check, and the step adds none.
      3. `from_json()` checks all of these (section 2.2.4): the decoded root is a `dict` with the exact permitted
         key set (no unknown key; `"reference"` present if and only if `instance == "B"`, and then a `dict`);
         `instance in ("A", "B")`; `config_dir` is a non-empty absolute path (`os.path.isabs`); `flags`,
         `expected_flags`, `expected_fields` and `cases` are `list` objects whose elements are all `str`; `cases`
         is not empty and has no empty string and no duplicate.
      4. `to_json()` and `from_json()` use the helper of item 6.1, with the text form of E13.6 and the decoding of
         E13.5. `to_json()` does not escape `$` (section 2.2.2).
      5. The exception types follow E13.6.
      6. The module imports no torch, no xfuser and no pytest (section 2.3).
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
      `from_json()`; `from_json()` rejects each invalid input of item 6.3.3 (one test case for each rule, also a
      missing key); `__post_init__()` and `to_json()` reject a `reference` in A and a missing `reference` in B.
   4. Imports, in a fresh interpreter (a child process): after `import harness.rank_input`,
      `import harness.weights_only_env` and the import of the helper module, `sys.modules` has no `torch` and no
      `xfuser` module, none of their submodules, and no `pytest` module
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 17; [instance_a.md](../instance_a.md)
      sections 2.3.3 and 2.3.4).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_input.py`, started as Step 01 defines.
   2. Checklist:
      1. the checks of `from_json()` are those of [instance_a.md](../instance_a.md) section 2.2.4, and
         `__post_init__()` has only the `reference` rule;
      2. the code follows the definitions at the locations of E13.3, E13.5 and E13.6 and the answer to Q14.1;
      3. each `json.dumps()` call has `allow_nan=False`;
      4. the import test runs in a child process.

## Step 15: Rank-log writer and process exit helpers

1. **Type and goal.** `code`. Implement `harness/rank_log.py`: `RankLogWriter`, `end_rank()` and
   `end_with_exception()`.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (`rank_log_name()` of `names.py`), Step 13 (gate: E13.1, E13.3, Q15.1-Q15.3), Step 14 (strict JSON helper).
3. **Target files.**
   1. `xDiT/tests/component/harness/rank_log.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `<harness tests>/test_rank_log.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL10, RL20, RL70, HLS30, HL80, HL160);
      [requirements_appendix_a.md](../requirements_appendix_a.md) (`rank_log_name()`).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.3, 2.5 and 2.7.
   3. [spec_update.md](../../spec_update.md) (`files.md`: 10 and 14).
   4. Gate locations: the table of Step 13 for E13.1 and E13.3.
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q15.1: not answered (asked in Step 13).
   2. Q15.2: not answered (asked in Step 13).
   3. Q15.3: not answered (asked in Step 13).
6. **Scope and key invariants.**
   1. `RankLogWriter` ([instance_a.md](../instance_a.md) section 2.5):
      1. Creation: `open(path, "x", encoding="utf-8")`, where `path` is `config_dir` joined with
         `rank_log_name(instance, rank)` (section 2.5.1). An error of `open()`, also for a file that exists, goes
         to the caller, and the writer writes nothing into the file (sections 2.5.1.1 and 2.5.1.2). Step 28 prints
         the reason and returns `1`. The constructor follows Q15.1.
      2. `start_phase(name)` validates `name` against the six phase names (`initialization`, `loading`, `run`,
         `after_run`, `replay`, `cleanup`), updates the current phase of the writer before the write, and writes
         the record `phase=<name>` (section 2.5.2; RL20). An unknown name follows Q15.2.
      3. `write(fields)` copies `fields`, does not change the dictionary of the caller, and rejects the reserved
         keys `timestamp` and `duration_excluded` through the error path of item 6.1.8 (section 2.5.2).
      4. For each record, the writer adds the timestamp in UTC in the format `YYYY-MM-DDThh:mm:ssZ` under the key
         `timestamp` (section 2.5.2; user decision of E13.1), adds `duration_excluded` in phase=run, encodes the
         record as one line with the helper of Step 14, writes the line with its `\n`, and calls `flush()`
         (sections 2.5.2.1-2.5.2.3; RL10). It does not call `os.fsync()` (section 2.5.3). The step makes the line
         of a record (the timestamp, the encoding and the `\n`) in one function of the module. This is an
         implementation choice. Rationale: if the location of E36.4 (Step 36) gives the append helper of Step 37
         the encoder of the writer, Step 37 calls this function, and this module needs no change
         ([plan.md](../plan.md) section 3.4.1).
      5. The writer does not read field values to find the phase. The file stays open until the rank ends. The
         writer never reads, changes or deletes a line (section 2.5.2; RL10).
      6. `duration_excluded` (RL70; section 2.5.4): a `float` counter in seconds, measured with
         `time.monotonic()`. `start_phase("run")` sets it to `0.0`, and its record has `duration_excluded=0.0`.
         Each later record of phase=run has the current value. The records of the other phases have no such field.
         The context manager `excluded()` checks `current_phase == "run"` on entry and adds the duration of its
         block in a `finally` clause. Only the outermost of nested blocks adds its duration. Outside phase=run,
         `excluded()` adds nothing.
      7. The writer does not check the rules of HLS30 (section 2.5.5).
      8. Errors (section 2.5.6): if the validation, the encoding (also a circular reference or a reserved key),
         `write()` or `flush()` raises an `Exception`, the writer tries to print the reason to stderr, ignores an
         error of stderr (for example `BrokenPipeError`), and calls `end_rank(1, self)` in a `finally` clause,
         without a further record.
   2. `end_rank(code: int, writer: RankLogWriter | None = None)` closes `writer` if it is not `None` and open,
      flushes `sys.stdout` and `sys.stderr`, and calls `os._exit(code)`. It never raises: it ignores the errors of
      the close and of the flushes, so that `os._exit()` always runs (section 2.7.1).
   3. `end_with_exception(exception: BaseException, writer: RankLogWriter | None = None)` never raises (section
      2.7.2):
      1. Inside independent `try ... except BaseException:` blocks, it formats the exception as
         `f"{type(e).__name__}: {e}"`, with the fallback `type(e).__name__` if `str(e)` raises; formats the
         traceback as `"".join(traceback.format_exception(e))`, which keeps the notes of `add_note()`; prints the
         traceback to stderr and ignores an error of stderr; and, if `writer` is not `None` and open, writes the
         record `exception=<type>: <message> traceback=<text>`, without `case=` and without `status=` (HL80,
         HLS30). A failure of the format of the traceback follows Q15.3.
      2. In a `finally:` block, it calls `end_rank(1, writer)` without a condition.
   4. The module imports the helper of Step 14, `names.py` and the standard library only: no torch, no xfuser and
      no pytest ([instance_a.md](../instance_a.md) sections 2.3 and 2.3.3).
   5. Not in this step:
      1. the reader of the rank logs, the record model, and the helper that appends records after a rank ended
         (Step 37; the writer opens with the mode `"x"` and serves only the rank);
      2. the field `warnings=`: the callers of `write()` give it in the form of E13.4 (Steps 25-27);
      3. a function that gives the texts of an exception also to `capture.py` and `replay.py`: E23.4 (Step 23)
         asks whether one exists and where. If its location is `rank_log.py`, Step 25 adds it there, and the
         interface of `end_with_exception()` stays ([plan.md](../plan.md) section 3.4.1);
      4. `main()` and its `if __name__ == "__main__":` block (Step 28).
7. **Estimated production code lines.** About 105.
8. **Required tests.** The tests of the ends observe the exit code of a child process, or replace `os._exit`.
   1. Writer: the creation fails for a file that exists and leaves its content unchanged; each record is one line
      with `\n` that the standard JSON decoder reads; the key and the format of the timestamp, in UTC; the six
      names of `start_phase()` and the answer to Q15.2; `duration_excluded` is `0.0` in the record `phase=run`,
      grows by an `excluded()` block (nested blocks count one time, a block that raises counts), and is absent in
      the records of the other phases, also in `phase=after_run`; `excluded()` outside phase=run adds nothing;
      `write()` does not change the dictionary of the caller; a second reader of the file sees a record directly
      after `write()` returns.
   2. Error path of item 6.1.8: a reserved key, a non-finite `float`, a key that is not a `str`, a value type
      outside the permitted set, a circular reference, and a file object whose `write()` or `flush()` raises. Each
      ends with exit code 1 and without a further record, also when stderr is broken.
   3. `end_rank()`: the writer is closed, the exit code is the given code, and an error of the close or of a flush
      still reaches `os._exit()`.
   4. `end_with_exception()`: the record has `exception` and `traceback`, and no `case` and no `status`; the
      traceback text has the note of `add_note()`; an exception whose `__str__()` raises gives `exception=` with
      the type name; `SystemExit(0)` gives exit code 1 ([instance_a.md](../instance_a.md) section 2.7.3.2);
      `writer` `None`, a closed writer, a writer whose write fails inside `end_with_exception()`, and a broken
      stderr still give exit code 1; the answer to Q15.3.
   5. Imports, in a fresh interpreter: after `import harness.rank_log`, `sys.modules` has no `torch`, no `xfuser`
      and no `pytest` module.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_log.py`, started as Step 01 defines.
   2. Checklist:
      1. the records follow the definitions at the locations of E13.1 and E13.3;
      2. the writer has no HLS30 check and no `os.fsync()` call;
      3. each failure path reaches `os._exit()`;
      4. `end_with_exception()` has the fallback for `str(e)` and independent `try` blocks;
      5. the module has no reader and no append function;
      6. no torch, xfuser or pytest import.

## Step 16: Device helpers and CPU mode

1. **Type and goal.** `code`. Implement `harness/device.py`: the CPU mode, the explicit CUDA device, the device
   synchronization, the get and the set of the random-number states, and the alignment values.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (package skeleton), Step 13 (gate: Q16.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/device.py` (mandated: [instance_a.md](../instance_a.md) sections 2.3 and
      2.8.3).
   2. `<harness tests>/test_device.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL100, HL140, IA20, RL65, RL100, FD30.4).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.3 and 2.8.
   3. Facts: [cuda-rng-set-state-host-only.md](../_facts/cuda-rng-set-state-host-only.md).
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q16.1: not answered (asked in Step 13).
6. **Scope and key invariants.** All items come from [instance_a.md](../instance_a.md) section 2.8.3.
   1. Module state, unconfigured at the start: `_cpu_mode: bool | None = None` and
      `_cuda_device: torch.device | None = None`. `is_cpu_mode()`, `synchronize()`, `get_rng_states()` and
      `set_rng_states()` raise `RuntimeError` before `configure_mode()`.
   2. `RngStates = tuple[torch.Tensor, torch.Tensor | None]`: `(cpu_state, cuda_state)`. `cpu_state` is the CPU
      `uint8` tensor of `torch.get_rng_state()`. `cuda_state` is `None` in CPU mode, or the CPU `uint8` tensor of
      `torch.cuda.get_rng_state(cuda_device)` in GPU mode.
   3. `configure_mode() -> bool` reads `torch.distributed.get_backend() == "gloo"`, sets `_cpu_mode`, sets
      `_cuda_device = torch.device("cuda", torch.cuda.current_device())` in GPU mode, and returns `_cpu_mode`.
   4. `is_cpu_mode() -> bool` returns the configured mode.
   5. `synchronize() -> None` does nothing in CPU mode (HL140) and calls `torch.cuda.synchronize(_cuda_device)` in
      GPU mode.
   6. `get_rng_states() -> RngStates` returns `(torch.get_rng_state(), None)` in CPU mode, and
      `(torch.get_rng_state(), torch.cuda.get_rng_state(_cuda_device))` in GPU mode (IA20, RL100.4).
   7. `set_rng_states(states: RngStates) -> None` validates that `states` matches the configured mode
      (`cuda_state is None` in CPU mode, `isinstance(cuda_state, torch.Tensor)` in GPU mode), calls
      `torch.set_rng_state(cpu_state)`, and in GPU mode calls `torch.cuda.set_rng_state(cuda_state, _cuda_device)`.
      The exception of the validation follows Q16.1.
   8. `alignment(device: torch.device) -> int` returns 64 for `device.type == "cpu"` and 512 for
      `device.type == "cuda"`, and raises `ValueError` for each other device type (FD30.4). It does not depend on
      `_cpu_mode`.
   9. In CPU mode the module makes no CUDA call ([instance_a.md](../instance_a.md) sections 2.8.1 and 2.8.2.4). In
      GPU mode it gives the explicit device of `configure_mode()` to each `torch.cuda` call (section 2.8.2.5).
   10. The module imports torch. It uses no rank log, no pytest and no xfuser (section 2.3; HL100).
   11. Not in this step: the callers. `capture.py` (Step 25) and `replay.py` (Step 27) call the functions through
       the module object. `instance_rank.py` (Step 28) calls `configure_mode()`.
7. **Estimated production code lines.** About 60.
8. **Required tests.** All tests run on CPU (HL140). Each test sets the module state back to unconfigured.
   1. Each of the four functions of item 6.1 raises `RuntimeError` before `configure_mode()`.
   2. `alignment()`: 64 for `cpu`, 512 for `cuda`, `ValueError` for `meta`, the same results before and after
      `configure_mode()`.
   3. CPU mode (`torch.distributed.get_backend()` replaced, returns `"gloo"`): `configure_mode()` returns `True`;
      `synchronize()` does nothing; `set_rng_states(get_rng_states())` gives the same random draws again; a
      `cuda_state` that is not `None` gives the exception of Q16.1; no function of `torch.cuda` is called
      (functions replaced by test doubles that fail).
   4. GPU mode (`get_backend()` returns `"nccl"`, the functions of `torch.cuda` replaced by test doubles):
      `configure_mode()` returns `False`; `synchronize()`, `get_rng_state()` and `set_rng_state()` get the device
      that `configure_mode()` read, also after the double of `current_device()` returns another index; a
      `cuda_state` `None` gives the exception of Q16.1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_device.py`, started as Step 01 defines.
   2. Checklist:
      1. each function is as [instance_a.md](../instance_a.md) section 2.8.3 gives it;
      2. no CUDA call in CPU mode;
      3. no rank-log, xfuser or pytest import;
      4. the real CUDA calls have no test in this step; Milestone M1 (Step 31) is the first run that uses them.

## Step 17: Specification gate: data-file format, and rank start in harness tests

1. **Type and goal.** `gate`. The step contains no coding. It makes sure that the specification defines the format
   of the data files (FD30, TD75.4) and the permitted types of the inputs before Steps 18-20 write code for them,
   and the rendezvous of the harness tests that start ranks (E17.8) before Step 22, which is the first such test.
   It also collects the answers to the single-step questions of Steps 18-22.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2; E17.8 builds on the import of the ranks and on the location
   of the harness tests) and Step 03 (spike A): its facts about the types of the input and output leaves and
   containers of the real components feed E17.3 and E17.4. The agent can show the other items to the user before
   Step 03 is done ([plan.md](../plan.md) section 3.3.6).
3. **Shared entities.**
   1. **E17.1: Content identifiers.**
      1. Undefined:
         1. The values of the three content identifiers, each with its file extension.
         2. The document that holds them. TD75.4 requires that the set of content identifiers is "consistent and
            documented".
      2. Fixed by the sources: a content identifier is unique among the files that a rank writes for one call
         identifier, includes the file extension, and has only the symbols `[a-zA-Z0-9.-]` (TD75.4;
         `data_file_name()` of [requirements_appendix_a.md](../requirements_appendix_a.md) rejects each other
         value). There are three, each for one data file: the inputs file, the outputs file of the capture, and in
         B the outputs file of the replay of the inputs of A. The third differs from the second and is not longer
         than the second, in bytes ([spec_update.md](../../spec_update.md) `files.md`: 12;
         [instance_a.md](../instance_a.md) section 7.2.1). `data_files.py` holds them
         ([instance_a.md](../instance_a.md) section 2.3).
      3. Candidate owning file (candidate; the user decides): [files.md](../files.md) (the serialization of the data
         files, [index.md](../index.md) section 6.10) or [instance_a.md](../instance_a.md) sections 5.3.1 and
         5.4.2.
      4. Used by: Step 19 (the constants), Steps 25 and 27 (the basenames), Step 84 (the user documentation of
         TD75.4).
      5. User decisions: none.
   2. **E17.2: Payload of the data files.**
      1. Undefined:
         1. Inputs file: the type of the root object, and the key or the position of each part (`args`, `kwargs`,
            the random-number states, the data pointers), with the type of each part.
         2. The keys of the data pointers for a tensor object that the inputs contain several times: one entry
            under the name of its first place in the walk, or one entry for each place.
            [instance_a.md](../instance_a.md) section 5.3.6 says "the data pointer of each input tensor of the run
            ... with the name of the input", section 7.4.1.1 requires "an `int` entry for every input tensor name
            produced by walking `args` and `kwargs`", and section 7.5.1 uses "the name of its first place in the
            walk".
         3. Outputs file: the form on disk: the output object itself, or the flat mapping from the output names to
            the leaves ([spec_update.md](../../spec_update.md) `files.md`: 9, "Decide between two forms"; the
            recommendation of its item 9.2 is not a decision for the form on disk).
         4. The checks of the form that each read does. [instance_a.md](../instance_a.md) section 7.4.3 says only
            "A file that does not have the form of files.md makes the read raise".
      2. Fixed by the sources: the inputs file holds `args`, `kwargs`, the random-number states and the data
         pointers with the names of the inputs ([instance_a.md](../instance_a.md) sections 5.3.1 and 5.3.6); one
         `torch.save()` call writes each file (sections 5.3.1.1 and 5.4.2); the fields of `ReadInputs` (section
         7.4.1); the syntax of the input names (section 5.3.7); the output tensors in the file are plain CPU
         tensors (section 5.4.2); `read_outputs()` returns the flat mapping from the output names of TM40 to the
         leaves, whatever the form on disk is (section 7.4.2; [spec_update.md](../../spec_update.md) `files.md`:
         9 and 18).
      3. Candidate owning file (candidate; the user decides): the file of E17.1.
      4. Used by: Steps 19 and 20, Step 44 (the data pointers come before the clones), and Step 50.
      5. User decisions: `read_outputs()` returns the flat mapping, and no check compares the types of the
         containers ([spec_update.md](../../spec_update.md) `files.md`: 9, decision of 2026-12-09).
   3. **E17.3: Permitted leaf types of the inputs (FD30.3).**
      1. Undefined:
         1. The closed list of the leaf types that are not tensors. No up-to-date file has it:
            [instance_a.md](../instance_a.md) section 5.3.2.2 points to `files.md`. The list must decide at
            least: `float`, `int`, `bool`, `str` and `None`; `PIL.Image.Image` and `torch.Generator`
            ([spec_update.md](../../spec_update.md) `files.md`: 13.2, which says that without them each
            call of the Wan pipeline that a case selects is UNSUPPORTED); and each other type that the facts of
            Step 03 show in the inputs of the components of `wan2_2.default.gfx950`.
         2. For each type of the list: a match by the exact type or by `isinstance()` (examples: `bool` and
            `int`; `numpy.float64`, which is a `float`,
            [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md)).
         3. `torch.Generator`: also a generator on a CUDA device? The probe of
            [spec_update.md](../../spec_update.md) (`files.md`: 13.2) used a CPU generator only.
         4. FD30.3 requires that the cast of IB18 can find each tensor in the permitted types. For each leaf type
            of the list, the specification must say that the type holds no tensor, or how the walk reaches its
            tensors.
      2. Fixed by the sources: the definition of a tensor of the inputs (FD30.3; `is_supported_tensor()`,
         [instance_a.md](../instance_a.md) section 5.4.1; [spec_update.md](../../spec_update.md) `files.md`:
         13.1); the permitted dtypes (section 5.3.3); the neg-bit and storage rules (sections 5.3.2.4 and
         5.3.2.5); `requires_grad` of a plain `torch.Tensor` and `t.__dict__` are ignored
         ([spec_update.md](../../spec_update.md) `files.md`: 13.1); an `nn.Module`, another tensor subclass, a
         sparse or a nested tensor make the call UNSUPPORTED (FD30.3).
      3. Candidate owning file (candidate; the user decides): the file of E17.1.
      4. Used by: Steps 18, 39 and 44, and Q48.1 of Step 46 (a type of the inputs file that the weights-only
         unpickler rejects).
      5. User decisions: none for the leaf types.
   4. **E17.4: Matching of the input containers.**
      1. Undefined:
         1. For each permitted container: a match by the exact type or by `isinstance()`.
            [instance_a.md](../instance_a.md) section 5.3.7 excludes "arbitrary unknown container subclasses",
            while the walk of TM40 for the outputs uses `isinstance()`
            ([test_definition.md](../test_definition.md) section 5.2.2).
         2. How the walk recognizes a `NamedTuple`, which section 5.3.5.3 rebuilds with `type(obj)(*items)`.
         3. The meaning of "rejecting `BaseOutput` or non-`str` mapping keys if order or naming is not
            deterministic" (section 5.3.7): is a `BaseOutput` of diffusers (a dataclass and a subclass of
            `OrderedDict`, [test_definition.md](../test_definition.md) section 5.2.2) always rejected as an input,
            and is a key that is not a `str` always rejected ([spec_update.md](../../spec_update.md) `files.md`:
            13.4 requires `str` keys without a condition)?
         4. The order of the checks for a value that matches more than one kind.
         5. Section 5.3.7 excludes "`set`/`frozenset` containing tensors". Is a `set` or a `frozenset` without
            tensors permitted, and as a leaf or as a container?
      2. Fixed by the sources: the closed set of the containers (`tuple`, `list`, `NamedTuple`, `dict`,
         `OrderedDict`, `defaultdict`, non-mapping dataclasses) and the rule of the rebuild of each
         ([instance_a.md](../instance_a.md) section 5.3.5.3; [spec_update.md](../../spec_update.md) `files.md`:
         13.3); the rejection of a cyclic container and of a dataclass field that is not initialized (section
         5.3.2.2); the memo keyed by `id()` and the names in the syntax of TM40 (section 5.3.7).
      3. Candidate owning file (candidate; the user decides): the file of E17.1.
      4. Used by: Steps 18, 39 and 44.
      5. User decisions: the closed set of the containers ([spec_update.md](../../spec_update.md) `files.md`:
         13.3).
   5. **E17.5: Rebuild of a non-mapping dataclass.**
      1. Undefined:
         1. The result for a dataclass with a field of `field(init=False)`. The walk reads each field of
            `dataclasses.fields()`, and `cls(**field_values)` then raises `TypeError`. Is the call UNSUPPORTED (as
            a problem of the data, or through the generic exception path with `traceback=` of
            [instance_a.md](../instance_a.md) section 5.5.2), or does the rebuild have another rule? The rebuild
            runs only for inputs that need a clone (FD30.5) or a cast, so the result of one dataclass type can
            differ between calls.
         2. `cls(**field_values)` runs `__init__()` and `__post_init__()` of the class again. Is this accepted?
         3. The same two points for the rebuild in `cast_inputs_of_a()`. There, an exception of
            `cls(**field_values)` gives REPLAY_CAST_FAILED ([instance_a.md](../instance_a.md) sections 2.4.2 and
            7.3.1). Is this result intended?
      2. Fixed by the sources: the rebuild rule `cls(**field_values)` ([instance_a.md](../instance_a.md) section
         5.3.5.3); a field whose read raises `AttributeError` makes the call UNSUPPORTED (section 5.3.2.2).
      3. Candidate owning file (candidate; the user decides): [instance_a.md](../instance_a.md) section 5.3.5.3.
      4. Used by: Step 39 (rebuild for the cast), Step 44 (rebuild for the clones), and the step that E17.6 names for
         the rebuild function (Step 18, if the location of E17.6 gives it the function).
      5. User decisions: none.
   6. **E17.6: Walk and rebuild of the input structure: module, functions and first step.**
      1. Undefined:
         1. The module and the function that hold the rebuild of the input structure with its memo
            ([instance_a.md](../instance_a.md) section 5.3.5.3). Two steps need the same rebuild: Step 39
            (`cast_inputs_of_a()`) and Step 44 (the clones of FD30.5). Step 39 comes first.
         2. Whether `instance_b.py` may import `data_files.py` to use its walk and its rebuild, and whether an
            import inside `cast_inputs_of_a()` (a function-level import, after `process_setup()`) is the permitted
            form. The row of `instance_b.py` in [instance_a.md](../instance_a.md) section 2.3 does not list this
            dependency.
         3. The names and the signatures of the walk over the inputs (Step 18) and of the rebuild, so that Steps
            19, 20, 39 and 44 share one walk and one rebuild.
         4. The step that implements the rebuild first. If the function is in `data_files.py`, a step before Step
            39 implements it (candidate: Step 18), and Steps 39 and 44 only call it. If it is in another module,
            the definition names that module and that step, so that no second copy of the container rules exists
            ([index.md](../index.md) section 2.1.6).
      2. Fixed by the sources: `instance_b.py` imports no torch and no xfuser at module level
         ([instance_a.md](../instance_a.md) sections 2.3 and 2.3.3); the contract of `cast_inputs_of_a()`, whose
         result has one object for each object that the inputs contain several times (section 2.4.1); the rebuild
         memoizes containers and tensors by `id()` and has one rule for each permitted container (section
         5.3.5.3); the cast rebuilds tensors with `Tensor.set_()` (section 5.3.2.4;
         [spec_update.md](../../spec_update.md) `instance_b.md`: 19).
      3. Candidate owning file (candidate; the user decides): [instance_a.md](../instance_a.md) sections 2.3 and
         5.3.5.3.
      4. Used by: Steps 18, 39 and 44. Steps 39 and 44 refer to this entity and do not decide its points.
      5. User decisions: none.
   7. **E17.7: "Valid size" of the CPU random-number state.**
      1. Undefined: the size that `read_inputs()` accepts for the CPU state.
         [instance_a.md](../instance_a.md) section 7.4.1.2 says "a 1-D CPU `uint8` tensor of valid size" and gives
         no size and no rule to get it.
      2. Fixed by the sources: the other checks of the random-number states (section 7.4.1.2) and the type
         `RngStates` (section 2.8.3.1).
      3. Candidate owning file (candidate; the user decides): [instance_a.md](../instance_a.md) section 7.4.1.2.
      4. Used by: Step 20. The callers of `read_inputs()` use the check only through the code of Step 20.
      5. User decisions: none.
   8. **E17.8: Rendezvous of the harness tests that start ranks.**
      1. Undefined:
         1. The master address and the master port of a test that starts torchrun: the default port 29500, or a
            free port that the test selects, so that test runs at the same time do not collide.
         2. The environment that a test gives to a rank that it starts directly, without torchrun (the smoke test
            of Step 22 is the first such test). How this rank imports `harness` and the module of the fake runner
            is E01.1 (Step 01), not a point of this entity.
         3. Whether the harness tests that start process groups can run while another session uses the same node.
         4. Whether the definition covers an instance that an inner pytest session (`pytester`) starts through the
            configuration fixture and the launcher (Steps 76, 78 and 79).
         5. The pytest marker of the tests that start `gloo` ranks is E01.2.1.6 (Step 01), not a point of
            this entity.
      2. Fixed by the sources:
         1. torchrun sets `LOCAL_RANK`, `LOCAL_WORLD_SIZE` and the variables that `torch.distributed` reads, for
            example `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT`, for each rank
            ([instance_a.md](../instance_a.md) section 2.2.5).
         2. A runner on CPU initializes the default process group with the backend `gloo` in `initialize()`
            ([instance_a.md](../instance_a.md) section 2.2.6.1.3).
         3. Without an argument for `--master_port`, the port is the default 29500 of `xdit`. Two instances on one
            node at the same time collide; for the sessions of the user this is the responsibility of the user
            ([spec_update.md](../../spec_update.md) `processes.md`: 21; FD10).
         4. Some tests start a rank directly, without the launcher
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12 and 24.7).
      3. Candidate owning file (candidate; the user decides): `harness_tests.md`, which does not exist
         ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 1).
      4. Used by: Step 22 (the first use), and Steps 28, 30, 34, 40, 43, 47, 48, 49, 59, 60, 76, 77, 78 and 79. The
         entity E46.1 (Step 46) refers to this entity and does not ask it again. The entity E62.7 (Step 62) names this
         entity and asks nothing about it.
      5. User decisions: none.
4. **Single-step questions.**
   1. Step 18:
      1. **Q18.1.** Are the reason texts of `UnsupportedData` free wording under the content rule of
         [instance_a.md](../instance_a.md) section 5.5.1 ("The reason names the problem, and the input or the
         output if there is one"), or does the user give exact texts? Evidence: no source gives a text. The answer
         applies to all reasons of `data_files.py`; Step 18 records the rule in the docstring of
         `UnsupportedData`.
   2. Step 19:
      1. **Q19.1.** Does the user accept the state of Step 19.6.5 for the milestones M1 (Step 31) and M2 (Step
         41), which run before Step 44? In this state, a call whose inputs have views of one storage with
         different dtypes is UNSUPPORTED, and storages that overlap lose their memory sharing in the replay
         without a warning. Evidence: [instance_a.md](../instance_a.md) sections 5.3.4.3, 5.3.5.1 and 5.5.2 give
         this behavior for a save without the handling of FD30.5. No source says that a milestone can run without
         that handling. The facts of Step 03 show whether the inputs of the cases of M1 have such tensors. If the
         user does not accept the state, the order of Steps 31, 41 and 44 changes, which is a decision of the user
         ([plan.md](../plan.md) section 3.4.2).
   3. Step 20:
      1. **Q20.1.** Which form does `alignment_warnings()` have between this step and Step 44, which implements
         the check of FD30.4? Option 1: a function with the signature
         `alignment_warnings(read, args, kwargs) -> list[str]` of [instance_a.md](../instance_a.md) section 7.5
         that returns an empty list. Consequence: Step 27 holds the call of the function in `replay.py`, the test
         of the warnings in the record that ends the procedure
         ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.6) with a stand-in for the
         function, and the defect test for an exception of the function. Step 44 changes only the body of the
         function ([plan.md](../plan.md) section 3.4.1). Option 2: no function until Step 44. Consequence: Step 27
         holds no call and none of these two tests. Step 44 adds the function, its call in `replay.py` and both
         tests, and has Step 27 as a prerequisite. With each option, a replay gets no alignment warning before
         Step 44. Evidence: the sources describe only the complete check, and the replay calls it in RL100 step 2
         (section 7.2.2.3). Steps 20, 27 and 44 follow the answer and do not decide the option.
      2. **Q20.2.** Which check does `read_inputs()` do on `cuda_state` when `cpu_mode` is `None`? Evidence:
         [instance_a.md](../instance_a.md) section 7.4.1.2 gives the rule for `cuda_state` only "when `cpu_mode`
         is provided".
      3. **Q20.3.** Which exception type do `read_inputs()` and `read_outputs()` raise for a failure of their
         validation? Evidence: [instance_a.md](../instance_a.md) sections 7.4.1 and 7.4.2 say "raises", and
         section 7.3.1 turns each `Exception` of the reads into a failure status. No source names a type.
      4. **Q20.4.** Are the texts of the differences of `compare_outputs()` free wording under the rule of
         [instance_a.md](../instance_a.md) section 7.7.5 (the prefix `output <name>: `, the first property that
         differs, its values in the run and in the replay, the bytes in hexadecimal for `float` leaves with the
         same `repr()`), or does the user give exact texts? Evidence: section 7.7.5 gives examples for the dtype,
         the bytes and a missing name only. It gives no text for other sizes, another leaf type, an extra name, a
         tensor of `result` that fails `is_supported_tensor()`, and a value that the walk rejects.
   4. Step 21:
      1. **Q21.1.** How does `instance_rank.py` tell `xdit_runner.py` which logging setup to use: the name and the
         parameter of the function? Evidence: [instance_a.md](../instance_a.md) section 3.1.2 gives the two
         behaviors ("When `XDITTEST_RUNNER_FACTORY` is not set" and "when a custom factory is set"), and section
         2.3 names only "the calls of `setup_logging()`". Section 2.2.6.2 lets only `instance_rank.py` read the
         variable, so the function needs a parameter. No source gives it.
      2. **Q21.2.** Which exception does `load_factory()` raise for a `spec` that does not have exactly one `:`
         (also the empty string `""`), and for a target that is not callable? Evidence:
         [instance_a.md](../instance_a.md) section 2.2.6.2 names `ValueError` only for "an empty or relative
         module name or empty qualified name". For the two other cases it says only "splits `spec` on exactly one
         `:`" and "checks `callable(factory)`". Section 2.2.6 says for `""` only that the rank "fails in
         `load_factory()`".
   5. Step 22:
      1. **Q22.1.** Which components does `model` of the minimal fake runner have? Evidence:
         [instance_a.md](../instance_a.md) section 2.2.6.1 fixes only the contract.
         [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 4) gives the topology of the fake runner
         of the complete test set: two pipelines with a shared module, a pipeline that the runner calls two times,
         and a direct call by the runner. The best case of Steps 25-30 needs at least one component that each
         rank calls in `run()`, with outputs that depend only on the inputs and the random-number states. Option
         1: only this minimum in Step 22, and that topology in Step 47. Option 2: that topology in Step 22. This
         question covers only the content that Steps 21-30 need. Later gates ask what goes beyond it and do not
         ask this question again: E32.7 (Step 32: what a fake runner holds for the weight cast of B), Q40.1 (Step
         36: a floating-point parameter and input for the test of B) and E46.4 (Step 46: the content for the
         complete test set).
5. **Procedure** ([plan.md](../plan.md) section 3.3.4).
   1. The agent that runs this step compares each entity of item 3 with the sources and with the facts of Step 03.
      It does not ask again what the sub-items "Fixed by the sources" cite.
   2. It shows the user the exact list of what is not defined, and the questions of item 4. Then it stops. It
      writes no code and no provisional answer.
   3. The user has the specification updated in a specification session, and answers the questions of item 4.
   4. The agent checks each entity again. It writes the file and the section of each definition into the table of
      item 6, and each answer into item 5 of the step that uses it. Each of these edits is a protected document
      modification that the user approves ([plan.md](../plan.md) section 3.2.8).
   5. A step is blocked only by the entities and the questions of this step that it uses
      ([plan.md](../plan.md) section 3.3.5). Its prerequisites name them.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E17.1 Content identifiers | |
   | E17.2 Payload of the data files | |
   | E17.3 Permitted leaf types of the inputs | |
   | E17.4 Matching of the input containers | |
   | E17.5 Rebuild of a non-mapping dataclass | |
   | E17.6 Walk and rebuild of the input structure: module, functions and first step | |
   | E17.7 "Valid size" of the CPU random-number state | |
   | E17.8 Rendezvous of the harness tests that start ranks | |

7. **Pass criteria.**
   1. Each entity of item 3 has a location in the table of item 6, and the text at that location answers each
      "Undefined" sub-item of the entity.
   2. Each question of item 4 has its answer in item 5 of Step 18, 19, 20, 21 or 22.

## Step 18: `data_files.py`: tensor filter and walks

1. **Type and goal.** `code`. Start `harness/data_files.py` with `UnsupportedData`, `is_supported_tensor()`, the
   permitted dtypes of the inputs, the walk of TM40 over the outputs, and the walk of FD30.3 over the inputs with
   the names of the inputs.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (package skeleton), Step 17 (gate: E17.3, E17.4, E17.6 and Q18.1; also E17.5 if the location of E17.6 gives the
   rebuild function to this step).
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `<harness tests>/test_data_files_walks.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TM10, TM40, RL60, FD30.1, FD30.3, HL100).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 5.2;
      [instance_a.md](../instance_a.md) sections 2.3, 5.3.2, 5.3.3, 5.3.7, 5.4.1, 5.5.1 and 7.7.1.
   3. [spec_update.md](../../spec_update.md) (`files.md`: 13.1, 13.3 and 13.4; `harness_tests.md (new file)`: 21.4).
   4. Facts: [non-strided-tensors-compare.md](../_facts/non-strided-tensors-compare.md),
      [dtypes-save-and-byte-view.md](../_facts/dtypes-save-and-byte-view.md),
      [quantized-byte-view-crash.md](../_facts/quantized-byte-view-crash.md),
      [tensor-subclass-compare.md](../_facts/tensor-subclass-compare.md),
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md), and the facts of Step 03.
   5. Gate locations: the table of Step 17 for E17.3, E17.4 and E17.6.
   6. Design basis: none.
5. **Answers to single-step questions.**
   1. Q18.1: not answered (asked in Step 17).
6. **Scope and key invariants.**
   1. `UnsupportedData(reason)`: the exception for a problem of the data ([instance_a.md](../instance_a.md)
      sections 5.3 and 5.5.2). Its docstring holds the rule of Q18.1 for the reason texts.
   2. `is_supported_tensor(t)` is true only when `type(t) in (torch.Tensor, torch.nn.Parameter)`,
      `t.layout == torch.strided`, `not t.is_nested`, `t.device.type in ("cpu", "cuda")`, `not t.is_quantized`, and
      `t.dtype` is not one of `torch.int1`-`torch.int7` and `torch.uint1`-`torch.uint7`
      ([instance_a.md](../instance_a.md) section 5.4.1).
   3. The permitted dtypes of an input tensor: `torch.bool`, `torch.uint8`, `torch.int8`, `torch.int16`,
      `torch.int32`, `torch.int64`, `torch.uint16`, `torch.uint32`, `torch.uint64`, `torch.float16`,
      `torch.bfloat16`, `torch.float32`, `torch.float64`, `torch.complex64` and `torch.complex128`
      ([instance_a.md](../instance_a.md) section 5.3.3).
   4. Walk over the outputs (TM40; [test_definition.md](../test_definition.md) section 5.2):
      1. It checks each value in this order: a leaf (a tensor, a `float`, an `int`, a `bool`, a `str` or `None`);
         a `tuple` or a `list`, with `[i]`; a mapping (`collections.abc.Mapping`), with `["key"]` written as
         `json.dumps(key)` with its default arguments; a dataclass instance, with `.name` for each field of
         `dataclasses.fields()`, in that order. The first three checks use `isinstance()`. The mapping check
         comes before the dataclass check.
      2. It rejects a mapping with a key that is not a `str`, a dataclass field whose read raises
         `AttributeError`, a cyclic container (the walk tracks the `id()` of each active ancestor container), and
         each other value.
      3. Nested containers flatten to their leaves. The result maps each output name to its leaf, in the order of
         the walk. A return value that is a leaf has the name `""`.
      4. The walk is structural: a tensor leaf is each `isinstance(value, torch.Tensor)`
         ([instance_a.md](../instance_a.md) section 5.4.1.2), and the walk does not apply `is_supported_tensor()`
         or a dtype rule to it. Reasons: `compare_outputs()` uses this walk for `result` and makes an unsupported
         tensor a difference of its own name, while the other names are still compared (section 7.7.2.2); and
         `save_outputs()` applies `is_supported_tensor()` and the rule for `float4_e2m1fn_x2` and the `bits`
         dtypes itself (section 5.4.1). Steps 19 and 20 add these checks.
      5. A rejection raises `UnsupportedData` with a reason that names the output
         ([instance_a.md](../instance_a.md) section 5.4.1). The exception gives the output path of the rejected
         value and, for a key that is not a `str`, the output path of the mapping and the key. No source gives
         these members of the exception; they are an implementation need: `compare_outputs()` makes one
         difference from them (section 7.7.1).
   5. Walk over the inputs (FD30.3; [instance_a.md](../instance_a.md) section 5.3.7):
      1. One walk over `args` and `kwargs` checks each value against the permitted leaf types (E17.3) and the
         permitted containers (E17.4): `tuple`, `list`, `NamedTuple`, `dict`, `OrderedDict`, `defaultdict` and
         non-mapping dataclasses (section 5.3.5.3).
      2. Each tensor must satisfy `is_supported_tensor()` (section 5.4.1;
         [spec_update.md](../../spec_update.md) `files.md`: 13.1) and have a dtype of item 6.3
         ([spec_update.md](../../spec_update.md) `files.md`: 13.4).
      3. The walk rejects a cyclic container and a dataclass field whose read raises `AttributeError` (section
         5.3.2.2). It handles a mapping key that is not a `str` as the location of E17.4 says: section 5.3.7
         rejects such a key with a condition, and [spec_update.md](../../spec_update.md) (`files.md`: 13.4)
         requires `str` keys without a condition. Each rejection raises `UnsupportedData` with a reason that names
         the input (section 5.5.1).
      4. It keeps one object for an object that the inputs contain several times, with a memo keyed by `id()`
         (FD30.1).
      5. It names each value with the syntax of the output names of TM40, relative to the arguments: for example
         `args[0]`, `kwargs["hidden_states"]` and `kwargs["x"][1].hidden`.
   6. Interface of the walks ([plan.md](../plan.md) section 3.4.1). The step designs the functions of the walks so
      that these later uses need no change of their signatures:
      1. Step 19: the tensors of the inputs with their names, for the checks and the data pointers; the flat
         mapping of the outputs.
      2. Step 20: the names of the inputs of a read; the flat mapping of `result`.
      3. Step 44: the distinct storages of the input tensors, the first place of each tensor object, and a copy
         of the input structure with replaced tensors ([instance_a.md](../instance_a.md) sections 5.3.4, 5.3.5.3
         and 7.5).
      4. Step 39: the walk for the cast, if the location of E17.6 permits this use.
      5. The names and the signatures of the walk follow the location of E17.6.
   7. Rebuild of the input structure, only if the location of E17.6 gives the function to this step: one function
      makes a copy of the input structure with replaced tensors. It memoizes containers and tensors by `id()`
      (FD30.1) and makes each container with the rule of its kind ([instance_a.md](../instance_a.md) section
      5.3.5.3; E17.4; E17.5). Steps 39 and 44 then only call it. If the location of E17.6 names another module or
      another step, this step has no rebuild.
   8. The module imports torch. It uses no rank log, no pytest and no xfuser
      ([instance_a.md](../instance_a.md) sections 2.3 and 2.3.4; HL100).
   9. Not in this step:
      1. the neg-bit check and the storage divisibility check of the inputs, which `save_inputs()` does (Step 19;
         [instance_a.md](../instance_a.md) sections 5.3.2.4 and 5.3.2.5);
      2. the checks of the output tensors in `save_outputs()` (Step 19) and in `compare_outputs()` (Step 20);
      3. the overlap check and the clones of FD30.5 (Step 44), and the cast of the tensors (Step 39).
7. **Estimated production code lines.** About 140. About 180 if the location of E17.6 gives the rebuild function
   to this step.
8. **Required tests.**
   1. `is_supported_tensor()`: true for a plain tensor and a `torch.nn.Parameter`; false for a sparse tensor, a
      nested tensor (also one made with `layout=torch.strided`), a tensor on the device `meta`, quantized tensors
      (`torch.qint8`, `torch.quint4x2`), a sub-byte integer dtype (`torch.int1`), a plain `torch.Tensor` subclass
      and a `__torch_dispatch__` wrapper subclass.
   2. Walk over the outputs: a bare leaf (name `""`); nested `tuple`, `list`, mapping, named tuple and dataclass;
      a class that is a dataclass and a mapping takes the mapping branch; the keys `a"b` and `é` give the names of
      [test_definition.md](../test_definition.md) section 5.2.2.3; an unsupported tensor leaf (for example a
      sparse tensor) is a leaf of the result and no rejection. Rejections, each with the output path: a key that
      is not a `str`, a cyclic container, a `field(init=False)` attribute that is not initialized, and another
      object (for example a `set`).
   3. Walk over the inputs: each of the 15 dtypes of item 6.3 passes; `torch.float8_e4m3fn`, `torch.complex32`,
      `torch.bits8`, `torch.qint8` and `torch.int4` are rejected; each kind of value that FD30.3 does not permit
      is rejected ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.4): an `nn.Module`, a tensor
      subclass other than `torch.nn.Parameter`, a sparse tensor, a nested tensor, a tensor on the device `meta`,
      a leaf type outside E17.3 and a container outside E17.4; a cyclic container; a dataclass field that is not
      initialized; a mapping key that is not a `str`, with the result that the location of E17.4 defines; each
      leaf type of E17.3 passes; an object at two places is one object of the walk; the names of the examples of
      item 6.5.5.
   4. Rebuild, only if item 6.7 applies: each container kind of E17.4 gives a container of the same type (a
      `NamedTuple`, a `defaultdict` with its `default_factory`, a non-mapping dataclass with the result of E17.5);
      an object at two places is one object of the result; the inputs of the caller are unchanged; a tensor that
      the caller does not replace is the same object.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_data_files_walks.py`, started as Step 01 defines.
   2. Checklist:
      1. the leaf types and the container matching are those at the locations of E17.3 and E17.4;
      2. the walk over the outputs is structural (item 6.4.4), with the mapping check before the dataclass check;
      3. the walk over the inputs applies `is_supported_tensor()`;
      4. the functions of the walks serve the uses of item 6.6 and have the names and the signatures of the
         location of E17.6;
      5. the step has the rebuild function exactly when the location of E17.6 gives it to this step;
      6. no rank-log, xfuser or pytest import.

## Step 19: `data_files.py`: save of the inputs and the outputs (best case)

1. **Type and goal.** `code`. Add the content identifiers, `save_inputs()` and `save_outputs()` to
   `harness/data_files.py`, without the handling of FD30.5 (Step 44).
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 17
   (gate: E17.1, E17.2 and Q19.1), Step 18.
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `<harness tests>/test_data_files_save.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD75.4, RL60.2, RL60.4, FD30.1-FD30.3, FD30.5).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 5.3, 5.4 and 5.5.2.
   3. [spec_update.md](../../spec_update.md) (`files.md`: 9, 12 and 18).
   4. Facts: [save-nondivisible-storage.md](../_facts/save-nondivisible-storage.md),
      [dtypes-save-and-byte-view.md](../_facts/dtypes-save-and-byte-view.md),
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md).
   5. Gate locations: the table of Step 17 for E17.1 and E17.2.
   6. Design basis: none.
5. **Answers to single-step questions.**
   1. Q19.1: not answered (asked in Step 17).
6. **Scope and key invariants.**
   1. The three content identifiers of E17.1, as constants of `data_files.py`
      ([instance_a.md](../instance_a.md) section 2.3).
   2. `save_inputs(path, args, kwargs, rng_states) -> list[str]` ([instance_a.md](../instance_a.md) section 5.3):
      1. Checks before the save, each with `UnsupportedData`: the walk of Step 18 (types, cycles, dataclass
         fields, `is_supported_tensor()`, dtypes); the neg bit of each input tensor (`t.is_neg()`, section
         5.3.2.4); and the storage divisibility (`t.untyped_storage().nbytes() % t.element_size() != 0`) for the
         dtypes `torch.float16`, `torch.bfloat16`, `torch.float32`, `torch.float64`, `torch.int16`,
         `torch.int32`, `torch.int64`, `torch.complex64` and `torch.complex128` (section 5.3.2.5).
      2. The file holds `args`, `kwargs`, `rng_states` and the data pointer of each input tensor of the run with
         the name of the input, in the payload of E17.2 (sections 5.3.1 and 5.3.6).
      3. One `torch.save()` call writes the file, so that the storage sharing among the inputs stays (FD30.1;
         section 5.3.1.1).
   3. `save_outputs(path, result)` ([instance_a.md](../instance_a.md) section 5.4):
      1. It walks `result` with the walk over the outputs of Step 18. Before it opens the file, it raises
         `UnsupportedData` for a rejection of the walk, for an output tensor that fails `is_supported_tensor()`,
         and for an output tensor with the dtype `torch.float4_e2m1fn_x2` or a `bits` dtype (`torch.bits8`,
         `torch.bits16`, `torch.bits1x8`, `torch.bits2x4`, `torch.bits4x2`) (section 5.4.1).
      2. Compaction: it detaches each output tensor and puts it on the CPU as a plain `torch.Tensor`. It clones
         the tensor on the CPU when its storage is oversized (`storage.nbytes() > t.numel() * t.element_size()`),
         when the storage size is not divisible (`storage.nbytes() % t.element_size() != 0`), or when the tensor
         shares `data_ptr()` with another output tensor of another dtype (section 5.4.2; FD30.2).
      3. One `torch.save()` call writes the file in the payload of E17.2.
   4. Write rule of both functions ([instance_a.md](../instance_a.md) sections 5.3.8 and 5.4.2): the file is opened
      with the mode `"xb"`, and the file object goes to `torch.save()`. If the write raises after `open()`
      succeeded, the function unlinks `path`, ignores an `OSError` of the unlink, and lets the exception of the
      write leave. It never unlinks after `FileExistsError`.
   5. FD30.5 is not in this step. Step 44 implements the overlap check, the clones and the rebuild
      ([instance_a.md](../instance_a.md) sections 5.3.4 and 5.3.5). Until Step 44:
      1. `save_inputs()` has the signature of section 5.3 and returns an empty list.
      2. For views of one storage with different dtypes, and for different storages that start at the same
         address with different dtypes, `torch.save()` raises `RuntimeError` (section 5.3.5.1). Item 6.4 removes the
         file and lets the exception leave. The capture (Step 25) makes each `Exception` of a save the reason of
         UNSUPPORTED, with `traceback=` (section 5.5.2). Thus such a call is UNSUPPORTED until Step 44.
      3. Different storages that overlap in memory are saved as separate storages (section 5.3.4.3). The call
         gets no warning until Step 44, so the loss of this memory sharing in the replay is not reported.
      4. The data pointers of item 6.2.2 are in the file from this step on, because `read_inputs()` requires them
         (section 7.4.1.1). Step 44 changes no signature and no payload: it adds the overlap check, the clones on
         a copy of the input structure and the warnings inside `save_inputs()`
         ([plan.md](../plan.md) section 3.4.1).
      5. Q19.1 asks the user to accept the state of items 6.5.2 and 6.5.3 for the milestones M1 and M2.
   6. The reasons of `UnsupportedData` follow the rule that Step 18 records (Q18.1).
   7. No rank log, no pytest and no xfuser ([instance_a.md](../instance_a.md) section 2.3; HL100).
   8. Not in this step: the reads (Step 20); the basenames and the check of their length, which the capture does
      (Step 25; [instance_a.md](../instance_a.md) section 5.3.2.1); the saves from CUDA tensors, which Step 50
      tests.
7. **Estimated production code lines.** About 100.
8. **Required tests.** All on CPU.
   1. `save_inputs()`: returns an empty list; `UnsupportedData` for an input with the neg bit, for a storage size
      that is not divisible with each dtype of item 6.2.1, and for each rejection of the walk; a `torch.uint16`
      tensor with a storage size that is not divisible passes; no file exists after `UnsupportedData`; one
      `torch.save()` call for one file.
   2. `save_outputs()`: `UnsupportedData` and no file for a rejection of the walk, for an output tensor that
      fails `is_supported_tensor()` (quantized, `torch.int1`, sparse, nested, `meta`, a `torch.Tensor` subclass
      other than `torch.nn.Parameter`), and for `torch.float4_e2m1fn_x2` and `torch.bits8`; compaction of a
      slice of a larger storage (the saved storage has `numel() * element_size()` bytes), of a storage size that
      is not divisible, and of two outputs of different dtypes on one data pointer; a `torch.nn.Parameter` and a
      tensor with `requires_grad` are plain tensors in the file.
   3. Write rule: a file that exists gives `FileExistsError` and keeps its content; a `torch.save()` that fails
      after the open (a test double) leaves no file, and its exception leaves the function; an `OSError` of the
      unlink is ignored.
   4. State until Step 44: for two views of one storage with two dtypes, the `RuntimeError` of `torch.save()`
      leaves `save_inputs()` and no file stays. Step 44 replaces this test.
   5. The round trips of the saved files are tests of Step 20.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_data_files_save.py`, started as Step 01 defines.
   2. Checklist:
      1. the content identifiers and the payloads are those at the locations of E17.1 and E17.2;
      2. the inputs of the caller are unchanged;
      3. one `torch.save()` call for each file;
      4. the checks of the outputs run before the open;
      5. the removal of a partial file is exact (item 6.4);
      6. the step has no code of FD30.5.

## Step 20: `data_files.py`: reads and comparison of the outputs

1. **Type and goal.** `code`. Add the `torch.load()` helper, `ReadInputs`, `read_inputs()`, `read_outputs()` and
   `compare_outputs()` to `harness/data_files.py`, without the alignment check of FD30.4 (Step 44).
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 14
   (`forced_weights_only_value()`), Step 16 (`RngStates`), Step 17 (gate: E17.2, E17.7 and Q20.1-Q20.4), Step 18
   (the walks, which hold the rules of the leaf types and of the containers), Step 19.
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `<harness tests>/test_data_files_read_compare.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (FD30.1, FD30.2, FD30.4, RL100.6, HL100).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 7.3.1, 7.4, 7.5 and 7.7;
      [test_definition.md](../test_definition.md) section 5.2.
   3. [spec_update.md](../../spec_update.md) (`files.md`: 9 and 18; `harness_tests.md (new file)`: 21.1, 24.5 and
      24.7).
   4. Facts: [torch-bitwise-equality.md](../_facts/torch-bitwise-equality.md),
      [torch-byte-view-edge-cases.md](../_facts/torch-byte-view-edge-cases.md),
      [weights-only-env-override.md](../_facts/weights-only-env-override.md),
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md),
      [quantized-byte-view-crash.md](../_facts/quantized-byte-view-crash.md).
   5. Gate locations: the table of Step 17 for E17.2 and E17.7.
   6. Design basis: none.
5. **Answers to single-step questions.**
   1. Q20.1: not answered (asked in Step 17).
   2. Q20.2: not answered (asked in Step 17).
   3. Q20.3: not answered (asked in Step 17).
   4. Q20.4: not answered (asked in Step 17).
6. **Scope and key invariants.**
   1. One helper for both reads ([instance_a.md](../instance_a.md) sections 7.4.3 and 7.4.4): it opens `path` with
      `open(path, "rb")` and gives the file object to `torch.load(file, weights_only=False)`. A missing file thus
      raises `FileNotFoundError` before `torch.load()`. When `torch.load()` raises an `Exception` and
      `forced_weights_only_value(os.environ)` returns a value, the helper raises `RuntimeError` with a message
      that names the variable and its value and ends with the type and the message of the exception of
      `torch.load()`, with that exception as its cause (`raise ... from`).
   2. `ReadInputs`: a dataclass with the fields `args: tuple`, `kwargs: dict`, `rng_states: RngStates` and
      `data_ptrs: dict[str, int]` ([instance_a.md](../instance_a.md) section 7.4.1).
   3. `read_inputs(path, *, cpu_mode: bool | None = None) -> ReadInputs` (section 7.4.1):
      1. It gives no `map_location` to `torch.load()`, so each tensor gets the device of the run (FD30.1).
      2. It checks the form of the payload (E17.2; section 7.4.3).
      3. It validates that `data_ptrs` has an `int` entry for each input tensor name of the walk over `args` and
         `kwargs` (walk of Step 18; the names of E17.2).
      4. It validates that `rng_states` is a 2-tuple `(cpu_state, cuda_state)`, that the CPU state is a 1-D CPU
         `uint8` tensor of valid size (E17.7), and, when `cpu_mode` is given, that `cuda_state` is `None` in CPU
         mode or a 1-D CPU `uint8` tensor in GPU mode. Q20.2 covers `cpu_mode` `None`.
      5. Each failure raises (Q20.3), so that RL100 step 2 gives a read failure status (Step 27).
   4. `read_outputs(path) -> dict[str, object]` (section 7.4.2): it gives `map_location="cpu"` to `torch.load()`;
      it returns the mapping from the output names of TM40 to the leaves, whatever the form on disk is (E17.2);
      it validates that each key is a `str`, that each tensor leaf satisfies `is_supported_tensor()`, and that
      each other leaf is a leaf type of TM40 (`float`, `int`, `bool`, `str` or `None`).
   5. `compare_outputs(expected, result) -> list[str]` ([instance_a.md](../instance_a.md) section 7.7):
      1. First it validates each entry of `expected` (each key is a `str`, each tensor satisfies
         `is_supported_tensor()`, each other value is a leaf type of TM40) and raises `UnsupportedData` for an
         invalid entry, also when the key sets differ (section 7.7.1).
      2. It flattens `result` with the walk over the outputs of Step 18. If the walk rejects a value, the function
         returns one difference that names the output path of that value, and for a key that is not a `str` the
         output path of the mapping and the key (section 7.7.1).
      3. Order (section 7.7.2): first `expected` in insertion order, with a difference for a name that `result`
         does not have, or the comparison of the two leaves; then `result` in insertion order, with a difference
         for each name that `expected` does not have.
      4. Leaves of one name (section 7.7.2.1): both are tensors (`isinstance()` of `torch.Tensor`), or both are
         other leaves of the same type (`type(a) is type(b)`). Otherwise the leaves differ.
      5. A tensor of `result` that fails `is_supported_tensor()` is a difference of its name. The other names are
         still compared (section 7.7.2.2).
      6. Two tensors are equal when they have the same dtype, the same sizes and the same byte view, compared in
         this order. The byte view is
         `t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)`. The function builds the byte
         views only when the dtypes and the sizes are equal, makes each on the CPU (`.cpu()` only for a device
         tensor), and compares them with `torch.equal()` (section 7.7.2.3). It copies one device tensor at a time
         and keeps no copy (section 7.7.6).
      7. If `isinstance(a, float)`, the leaves are equal when `struct.pack("<d", a) == struct.pack("<d", b)`. Two
         other leaves are equal when `a == b` (section 7.7.2.4).
      8. Each text starts with `output <name>: `, where `<name>` is `repr()` of the output name, and names the
         first property that differs, with its values in the run and in the replay where they exist. For two
         `float` leaves with different bytes and the same `repr()`, the text gives their bytes in hexadecimal
         (section 7.7.5). The wording follows Q20.4.
      9. The function does not compare the properties of section 7.7.3 (for example the strides, the device, the
         conj and neg bits, `torch.nn.Parameter` against `torch.Tensor`, `requires_grad`, the types of the
         containers, and empty containers).
   6. `alignment_warnings()` has the form of the answer to Q20.1 in this step. With option 1, the step adds the
      function `alignment_warnings(read, args, kwargs) -> list[str]` that returns an empty list, Step 27 calls it,
      and Step 44 changes only its body. With option 2, the step adds no function, and Step 44 adds the function,
      its call in `replay.py` and the two replay tests that Q20.1 names. Step 44 implements the check of FD30.4
      ([instance_a.md](../instance_a.md) section 7.5). Until Step 44, a replay gets no alignment warning.
   7. The module imports torch, `device.py` and `weights_only_env.py`. It uses no rank log, no pytest and no
      xfuser ([instance_a.md](../instance_a.md) sections 2.3 and 7.7.7; HL100).
   8. Not in this step: the failure statuses of the reads (Step 27); the reads of the pytest part (Step 71); the
      behaviors that need a GPU (Step 50): the device of the tensors of `read_inputs()`, and a device tensor in
      `expected`.
7. **Estimated production code lines.** About 125.
8. **Required tests.** All on CPU.
   1. Round trips with the saves of Step 19
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.1):
      a slice at a storage offset, a transpose, an expanded tensor (stride 0), a flat view of the same storage, a
      conj view, a `torch.nn.Parameter`, and one object at two places. After the read: the same dtype, device,
      sizes, strides, storage offset, storage size and storage bytes; one shared storage; one object for the
      object at two places; the random-number states and the data pointers of the save. Outputs: the flat mapping
      with the dtype, the sizes and the values of each output (FD30.2).
   2. Read failures, with files that the test writes with `torch.save()`: a missing file (`FileNotFoundError`); a
      file that `torch.load()` rejects; a payload of another form; `data_ptrs` without an entry or with a value
      that is not an `int`; `rng_states` of a wrong form, and a `cuda_state` that does not match `cpu_mode`; an
      outputs file with a key that is not a `str`, with a tensor that fails `is_supported_tensor()`, and with
      another leaf type.
   3. `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` and a file with a type that the weights-only unpickler rejects, for
      example a `torch.Generator` ([weights-only-env-override.md](../_facts/weights-only-env-override.md)): the
      `RuntimeError` names the variable and its value, ends with the type and the message of the error of
      `torch.load()`, and has that error as its cause. Without the variable, the error of `torch.load()` for a
      corrupt file leaves the helper unchanged (the file with the `torch.Generator` loads without the variable, so
      it cannot show this). The test of a rank that reads with the variable set
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.7) is in Step 48, and Step 27 has a test
      of the failure status inside the test process.
   4. `compare_outputs()` ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.5): the same NaN
      payload is equal; distinct NaN payloads differ, and for `float` leaves the text has their bytes in
      hexadecimal; 0.0 and -0.0 differ; each of these as a tensor, a Python `float` and a `numpy.float64`; other
      strides, a conj view, `torch.nn.Parameter` against a plain tensor and another `requires_grad` are equal; a
      `list` in place of a `tuple` and empty containers are equal; another dtype, other sizes, another leaf type,
      a missing name and an extra name (in the order of item 6.5.3), a value that the walk rejects (a key that is
      not a `str`, a cyclic container, a dataclass field that is not initialized), and a tensor of `result` that
      fails `is_supported_tensor()` (sparse, nested, `meta`, quantized, sub-byte integer, a `torch.Tensor`
      subclass) are differences, and no case ends the process; an invalid entry of `expected` raises
      `UnsupportedData`, also under a key that `result` does not have.
   5. Only with option 1 of Q20.1: `alignment_warnings()` returns an empty list for the result of a read.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_data_files_read_compare.py`, started as Step 01 defines.
   2. Checklist:
      1. the reads follow [instance_a.md](../instance_a.md) section 7.4 and the locations of E17.2 and E17.7;
      2. `compare_outputs()` follows section 7.7, with the per-name check of item 6.5.5;
      3. one device tensor at a time is copied to the CPU;
      4. the step has no check of FD30.4;
      5. no rank-log, xfuser or pytest import.

## Step 21: xDiT runner adapter and factory loader

1. **Type and goal.** `code`. Implement `harness/xdit_runner.py` with the logging setup, `load_factory()`,
   `parse_flags()`, `build_runner()` and `load_model()`, without the support facts (Step 43).
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (package skeleton), Step 17 (gate: Q21.1 and Q21.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/xdit_runner.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `<harness tests>/test_xdit_runner.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL20, HL100, HL140, TD50).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 3.1.7;
      [instance_a.md](../instance_a.md) sections 2.2.6, 2.3, 3.1, 3.2, 3.3.1 and 4.2.
   3. [spec_update.md](../../spec_update.md) (`xdit_changes.md`: 7; `harness_tests.md (new file)`: 11).
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q21.1: not answered (asked in Step 17).
   2. Q21.2: not answered (asked in Step 17).
6. **Scope and key invariants.**
   1. Logging setup ([instance_a.md](../instance_a.md) section 3.1.2): when `XDITTEST_RUNNER_FACTORY` is not set,
      the function calls `setup_logging()` of the xDiT runner; when a custom factory is set, it calls
      `logging.basicConfig(level=logging.INFO)` directly. An empty value of the variable counts as set (section
      2.2.6). The module does not read the variable: `instance_rank.py` reads it (section 2.2.6.2) and gives the
      choice through the parameter of Q21.1.
   2. `load_factory(spec: str | None)` (section 2.2.6.2) returns `xFuserModelRunner` of `xfuser.runner` when
      `spec is None`. Otherwise it splits `spec` on exactly one `:`, rejects an empty or relative module name or an
      empty qualified name with `ValueError`, imports the module, walks `.split(".")` of the qualified name with
      `getattr()`, and checks `callable(factory)`. The exceptions of the other two cases follow Q21.2.
   3. `parse_flags(flags)` (section 3.2.2; TD50) returns
      `xFuserArgs.add_runner_args(FlexibleArgumentParser(description="xFuser Arguments")).parse_args(flags)`. An
      error of the flags leaves as the `SystemExit` of argparse (section 3.2.3).
   4. `build_runner(namespace, factory=None)` (section 3.3.1) uses `xFuserModelRunner` when `factory` is `None`,
      calls `factory(vars(namespace))`, then calls `runner.print_args(vars(namespace))`, and returns the runner.
      It does not read `XDITTEST_RUNNER_FACTORY` (section 2.2.6.2; HL100).
   5. `load_model()` (section 4.2) does `input_args = runner.preprocess_args(vars(namespace))` and
      `runner.initialize(input_args)`. The rank keeps `input_args` for `runner.run(input_args)`, so the function
      gets the runner and the namespace and returns `input_args`.
   6. No import of `xfuser.runner` at module level. Only the default path of item 6.1, `load_factory(None)` and
      `build_runner()` with `factory` `None` import it, inside the function. `parse_flags()` imports
      `FlexibleArgumentParser` and `xFuserArgs` from `xfuser.config.args`, where `xfuser.runner` also gets them
      ([runner.py:28](../../../../xfuser/runner.py#L28-L28)). Reason: with a custom factory, the rank program
      must not import `xfuser.runner`, which changes `os.environ` when `RANK` is not set
      ([instance_a.md](../instance_a.md) section 3.1.2).
   7. The module uses neither the rank log nor pytest ([instance_a.md](../instance_a.md) sections 2.3 and 2.3.4;
      HL100).
   8. Not in this step: `support_facts()`, `pre_build_support_facts()` and the import of `support.py` (Step 43);
      the calls of these functions in `instance_rank.py` (Step 43, at the two places that Step 28 holds).
7. **Estimated production code lines.** About 60.
8. **Required tests.**
   1. `load_factory()`: `pkg.mod:Factory` and a nested qualified name return the object; an empty module name
      (`:F`), a relative module name (`.mod:F`) and an empty qualified name (`pkg.mod:`) raise `ValueError`; `""`,
      a `spec` without `:`, a `spec` with two `:` and a target that is not callable raise the exceptions that
      the answer to Q21.2 gives; `None` returns
      `xFuserModelRunner`. The test of `None` runs in a child process or with `RANK` set, because the import of
      `xfuser.runner` changes `os.environ` when `RANK` is not set.
   2. `parse_flags()`: valid flags of the xDiT runner give a namespace; `--help` raises `SystemExit(0)`; an
      unknown flag raises `SystemExit(2)`.
   3. `build_runner()` and `load_model()` with a recording stub factory: `factory(vars(namespace))`, then
      `print_args(vars(namespace))`; `preprocess_args(vars(namespace))`, then `initialize(input_args)` with its
      result; `load_model()` returns `input_args`.
   4. In a fresh interpreter without `RANK`: `import harness.xdit_runner`, the logging setup for a custom factory,
      `load_factory("<module>:<name>")` of a test module, and `parse_flags([...])` leave `xfuser.runner` out of
      `sys.modules`, and `os.environ` has none of the variables that the import of `xfuser.runner` sets (`RANK`,
      `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT`; [runner.py:18-22](../../../../xfuser/runner.py#L18-L22)).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_xdit_runner.py`, started as Step 01 defines.
   2. Checklist:
      1. each function is as [instance_a.md](../instance_a.md) sections 2.2.6.2, 3.1.2, 3.2.2, 3.3.1 and 4.2 give
         it;
      2. no module-level import of `xfuser.runner`;
      3. no read of `os.environ`;
      4. no rank-log or pytest import;
      5. the module has no code of the support check.

## Step 22: Minimal fake runner

1. **Type and goal.** `test`. Build the fake runner for `XDITTEST_RUNNER_FACTORY` with only the contract that
   Steps 21-30 need: a runner on CPU with `gloo` for the best case. Step 47 adds the fault injection.
2. **Prerequisites.** Step 01 (gate: E01.1 for the import of the fake runner module in a rank, E01.2 for the
   location of the test helpers and for the marker of a test that starts a `gloo` rank), Step 16
   (`device.configure_mode()` in the smoke test), Step 17 (gate: Q22.1 and E17.8), Step 21.
3. **Target files.**
   1. `<harness tests>/fake_runner.py` (suggested; location from Step 01).
   2. `<harness tests>/test_fake_runner.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL20, HL140).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.2.5, 2.2.6, 2.8, 4.3, 5.1.4 and 8.2;
      [index.md](../index.md) section 3.1.1.
   3. [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 4, 5, 11 and 16).
   4. Gate locations: the table of Step 17 for E17.8; the table of Step 01 for E01.1 and E01.2.
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q22.1: not answered (asked in Step 17).
6. **Scope and key invariants.**
   1. The module has a factory that `XDITTEST_RUNNER_FACTORY=<module>:<qualified name>` names
      ([instance_a.md](../instance_a.md) section 2.2.6). The tests of the harness can build components themselves
      (HL20; [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 5).
   2. Contract ([instance_a.md](../instance_a.md) section 2.2.6.1): `factory(args)` gets the `dict` of the parsed
      flags and returns an object with the attributes `config` and `model` and the methods `print_args(args)`,
      `preprocess_args(args) -> dict`, `initialize(input_args)`, `run(input_args)` and `cleanup()`, with the
      meaning of the members of `xFuserModelRunner` with these names.
      1. The fake runner makes `config` with `xFuserArgs.from_runner_args(args)`, as section 2.2.6.1.1 permits.
         Thus the support check of Step 43 can read it without a change of the fake runner.
      2. `model` is the runner model object ([index.md](../index.md) section 3.1.1): the component paths of the
         test cases start at it. Its components follow Q22.1.
      3. `initialize()` initializes the default process group of `torch.distributed` with the backend `gloo` and
         sets no device (section 2.2.6.1.3;
         [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 16). The rank number and the world size
         of the group are those that torchrun gives to the rank (section 2.2.5), so the check of section 4.3
         passes.
      4. `run(input_args)` calls the components of `model` on each rank. The rank program ignores its return
         value (section 5.1.4).
      5. `cleanup()` releases what `initialize()` made, as `cleanup()` of `xFuserModelRunner` destroys the
         distributed state (section 8.2).
   3. The flags of a configuration with the fake runner are flags of the xDiT runner (section 2.2.6.1.4): the
      fake runner defines no flag of its own.
   4. The fake runner makes no CUDA call ([instance_a.md](../instance_a.md) section 2.8.2.4; HL140).
   5. Best case: with the same inputs and the same random-number states, a component gives bitwise the same
      outputs, and each rank makes the same calls in the same order. Thus a fidelity check of Step 27 can pass
      and the replay lists of Step 26 are equal.
   6. Not in this step:
      1. the fault injection, the control of the faults (E46.1), the content of E46.4 beyond the answer to Q22.1,
         and the replacement of the functions of `device.py` in the rank process
         ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.6), which are in Step 47;
      2. what the fake runner holds for the weight cast and the replays of B (E32.7 of Step 32 and Q40.1 of Step
         36), which Step 40 adds;
      3. the runs with several ranks under torchrun (Step 30 is the first).
7. **Estimated production code lines.** 0 (test code; about 100 lines of test support code).
8. **Required tests.**
   1. Smoke test in a child process with one rank, through the functions of Step 21. The master address, the
      master port and the environment of the rank follow the location of E17.8. The test calls
      `load_factory("<fake runner module>:<factory>")`,
      `parse_flags()`, `build_runner()` and `load_model()`. It checks: the attributes and the methods of item
      6.2; after `load_model()`, `torch.distributed.is_initialized()` is true, `get_backend()` is `"gloo"`,
      `get_rank()` is 0 and `get_world_size()` is 1; `device.configure_mode()` returns `True`;
      `runner.run(input_args)` calls each component of `model`; two calls of a component with the same inputs and
      the same random-number states give bitwise equal outputs; `cleanup()` returns; at the end,
      `torch.cuda.is_initialized()` is false and `sys.modules` has no `xfuser.runner`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_fake_runner.py`, started as Step 01 defines.
   2. Checklist:
      1. the fake runner meets each item of [instance_a.md](../instance_a.md) section 2.2.6.1;
      2. `gloo` only, and no CUDA call;
      3. no fault injection and no flag of its own;
      4. the rank processes can import the module by the name that `XDITTEST_RUNNER_FACTORY` gives, with the
         mechanism of the location of E01.1;
      5. the rendezvous of the smoke test is that of the location of E17.8.

## Step 23: Specification gate: extension-point contract

1. **Type and goal.** `gate`. This step contains no coding. It makes sure that the specification defines the shared
   entities E23.1-E23.6 before the first step that uses them, and it gets the answers of the user to the single-step
   questions of Steps 24-31.
2. **Prerequisites.** Steps 01, 03 and 04. Step 01 fixes the import mechanism of the ranks (E01.1) and the location of
   the milestone driver and of the data of the milestones (E01.4), which the questions of Steps 29 and 31 use. The
   facts of Steps 03 and 04 give evidence for E23.1 and for the questions of Step 31.
3. **Shared entities.**
   1. **E23.1: the load dtype of B and the extension point of IB20.**
      1. Fixed by the sources:
         1. IB20 ([requirements.md](../requirements.md)): B loads the model in bf16, or in the data type of A if A
            uses a more precise one; after the load, B casts to the reference dtype where the mantissa rule applies,
            and it converts all components at once; it does not load a checkpoint in the reference dtype, unless this
            dtype is the one that A uses.
         2. [instance_a.md](../instance_a.md) section 2.4.1: the table has ten extension points. `after_load(runner)`
            is at the end of phase=loading, and B casts the model there (IB20). No extension point acts in the load of
            section 4.2.
         3. [spec_update.md](../../spec_update.md) (`instance_b.md`: 14): B builds and loads the model with the code of
            A, so the weights load in the dtypes that the runner model uses. "instance_a.md has no extension point in
            the load. If IB20 needs another load dtype, add one, and write it into the table of instance_a.md section
            2.4."
      2. Undefined:
         1. Is the load dtype that the code of A gives the load dtype that IB20 requires for B, for each configuration
            of [index.md](../index.md) section 2.2.3? The facts of Step 04 give the evidence.
         2. If B needs another load dtype: the name, the signature and the place (instance_a.md sections 3 and 4) of
            the added extension point, what it does in A and in B, and its row in the table of instance_a.md section
            2.4.1.
         3. If the added extension point needs another argument or result of `build_runner()` or `load_model()` of
            `xdit_runner.py` (Step 21): the changed interface. This is a change of an earlier decision, so
            [plan.md](../plan.md) section 3.4.2 applies.
      3. Candidate owning file: instance_a.md section 2.4.1 for the extension point, and `instance_b.md` for the load
         dtype of B (candidate; the user decides).
      4. Used by: Steps 24, 28 and 35. If the definition adds an extension point, Step 24 has its method in
         `ExtensionPoints`, Step 28 has its call, and Step 35 has its method in `InstanceB`. Step 21 only in the case of
         item 3.1.2.3.
      5. User decisions: none.
   2. **E23.2: the types in the signatures of the extension points.**
      1. Fixed by the sources:
         1. The signatures of the table of instance_a.md section 2.4.1: `process_setup()`,
            `pre_build_support_reasons(actual, facts) -> list[str]`, `support_reasons(config, facts) -> list[str]`,
            `after_load(runner)`, `model_execution_context()`, `pause_audit()`,
            `after_run_shared(rank) -> tuple[object, object]`,
            `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases) -> ListsOfA`,
            `dumped_call_settled(call_id: str, paths: tuple[str, ...]) -> None` and
            `cast_inputs_of_a(args, kwargs) -> tuple[tuple, dict]`.
         2. `ExtensionPoints.__init__(self, rank_input: RankInput)` (instance_a.md section 2.4.1). Sections 2.2.3 and
            2.2.4 define `RankInput` (Step 14).
         3. `ListsOfA` is a dataclass of `replay_lists.py` with the fields `calls: list[str]`, `not_appropriate:
            dict[str, tuple[list[int], list[int]]]` and `not_found: list[tuple[str, str]]` (instance_a.md section
            6.4.6; Step 07).
         4. `actual` is `vars()` of the parsed flags, `config` is `runner.config`, and `runner` follows the contract of
            the runner factory (instance_a.md sections 2.4.1, 3.4.2.1 and 2.2.6.1). A fake runner can give `runner`
            and `config`, so these parameters have no class of the harness.
         5. `rank` is `int(LOCAL_RANK)`; `final_replay_list` is `comparison.final`, a `list[str]`; `gathered_shared`
            holds the shared values of all ranks in rank order; `recorded_calls` is the set of the keys of the
            call-to-case map; `case_level_cases` is a set of case identifiers (instance_a.md sections 2.4.1, 6.1.6
            and 6.2.2.1).
         6. `SupportFacts` is a frozen dataclass of `support.py`. For each selected attention backend (`self` and, if
            set, `cross`) it holds the resolved backend name, the declared `Sparsity` name or `None`, and whether the
            `Spec` declares a fallback (instance_a.md section 3.4.2.2). `extension_points.py` depends on `support.py`
            for this class, and `support.py` imports no torch, no xfuser, no rank log and no pytest (instance_a.md
            section 2.3).
         7. xDiT reads a backend name as the member name of `AttentionBackendType`, without regard to case
            ([test_definition.md](../test_definition.md) section 4).
      2. Undefined:
         1. The complete definition of the class `SupportFacts`:
            1. the name and the type of each field, and if the data of one backend is a nested object or a group of
               flat fields;
            2. how the class holds a backend that is not set: the `cross` backend, and also the `self` backend. The
               default of the setting `attention_backend` is `None`
               ([args.py:304](../../../../xfuser/config/args.py#L304-L304)), and a fake runner can make `config` with
               `xFuserArgs.from_runner_args(args)`, without the default that the constructor of a model applies
               (instance_a.md sections 2.2.6.1.1 and 3.3.2.4). Also: how the class holds a backend name that xDiT does
               not know. xDiT raises `ValueError` for such a name in the build
               ([base_model.py:118-124](../../../../xfuser/model_executor/models/runner_models/base_model.py#L118-L124)).
               Q43.1 and Q43.2 (Step 42) ask what the functions of `xdit_runner.py` do in these two cases;
            3. the form of the resolved backend name: the member name of `AttentionBackendType` or the text of the
               setting;
            4. the form of the `Sparsity` name: the member name (for example `H3`) or the value (`h3`)
               ([spec.py:83-100](../../../../xfuser/core/attention/spec.py#L83-L100));
            5. the type of the value of item 3.2.5 (`Spec.unavailable()` returns `Optional[str]`,
               [spec.py:358-361](../../../../xfuser/core/attention/spec.py#L358-L361)), also for a backend for
               which `xdit_runner.py` does not call `Spec.unavailable()`;
            6. if the class also holds the result of `Spec.unavailable()` of the backend that the fallback of the `Spec`
               names. xDiT checks that backend too
               ([runtime_state.py:295-304](../../../../xfuser/core/distributed/runtime_state.py#L295-L304)). E42.5 (Step
               42) decides if a check of B needs it.
         2. How Step 24 gets the type before Step 43 delivers the functions of `support.py`. Candidate: Step 24
            creates `harness/support.py` with the dataclass only, and Step 43 adds the functions and does not change
            the class ([plan.md](../plan.md) section 3.4.1). With this candidate, the definition of item 3.2.2.1
            must be complete at this gate.
         3. E42.1 (Step 42) holds the questions about the calls of `Spec.unavailable()` in `xdit_runner.py` (when the
            calls run, if they run in A, and if the post-build facts call it again). This entity does not ask them.
         4. No other type of a signature is undefined (items 3.2.1.2-3.2.1.5).
      3. Candidate owning file: instance_a.md section 3.4.2.2 (candidate; the user decides).
      4. Used by: Steps 24 (the class and the signatures) and 43 (the functions of `support.py`, the facts functions of
         `xdit_runner.py`, IB80 in `InstanceB`). E42.1 (Step 42) builds on this entity and does not ask the class again.
      5. User decisions: for each selected backend, `SupportFacts` holds the result of `Spec.unavailable()` of xDiT
         (`xfuser/core/attention/spec.py`), not vendor package names. instance_a.md section 3.4.2.2 has the text "the
         tuple of vendor package names its `Spec` requires", and [spec_update.md](../../spec_update.md)
         (`xdit_changes.md`: 7) has the text "vendor packages". Both texts differ from the decision. The entity is
         defined only when section 3.4.2.2 states the decision.
   3. **E23.3: the writer in the `__main__` block, and the place where `main()` makes the extension-point object.**
      1. Fixed by the sources:
         1. `instance_rank.py` wraps its entrypoint in `if __name__ == "__main__":` and passes the open `writer`, or
            `None` before its creation, into `end_rank()` and `end_with_exception()`. `main()` returns its exit code
            for the intended ends (instance_a.md section 2.7.1).
         2. The ends of the rank use one implementation "without hidden global state" (instance_a.md section 2.7.2).
         3. `instance_rank.py` makes one object: `ExtensionPoints(rank_input)` in A and `InstanceB(rank_input)` in B
            (instance_a.md section 2.4.1). `InstanceB.__init__()` validates the inner fields of `reference`
            (instance_a.md section 2.2.3).
         4. The order of instance_a.md section 2.6.1 has no item for the creation of this object.
         5. No module imports `instance_rank.py`, and `instance_b.py` imports no torch and no xfuser at module level
            (instance_a.md sections 2.3.2 and 2.3.3).
         6. Q15.1 (Step 13) asks the parameters of the constructor of `RankLogWriter` and the members that tell
            `end_rank()` that the writer is open. This entity does not ask them.
      2. Undefined:
         1. How the `__main__` block gets the writer that `main()` creates, while `main()` returns only its exit
            code.
         2. The place in the order of instance_a.md section 2.6.1 where `main()` makes the extension-point object:
            before the creation of the rank log, or after the records `started=true` and `runner_factory=`.
         3. How an exception of `InstanceB.__init__()` ends the rank: as an error of the rank input (stderr and return
            code 1 before the rank log exists, instance_a.md section 2.2.4), or as an exception with the record
            `exception=` (instance_a.md section 2.7.2).
         4. How `instance_rank.py` imports `harness.instance_b`: at module level, or only when the field `instance`
            is `"B"`.
      3. Candidate owning file: instance_a.md sections 2.6.1 and 2.7.1 (candidate; the user decides).
      4. Used by: Steps 28 and 34.
      5. User decisions: none.
   4. **E23.4: the texts of an exception in the records.**
      1. Fixed by the sources:
         1. `end_with_exception()` of `rank_log.py` formats the exception as `f"{type(e).__name__}: {e}"`, with
            `type(e).__name__` alone if `str(e)` raises, and as `"".join(traceback.format_exception(e))` (instance_a.md
            section 2.7.2.1).
         2. CALL_EXCEPTION has `reason=<type>: <message> traceback=<text>` "as in the record `exception=`"
            (instance_a.md section 5.5.3). The failure statuses of RL100 have the same two fields (instance_a.md
            section 7.3.2).
         3. `capture.py` and `replay.py` make these texts inside the `except` clause and keep no exception object
            (instance_a.md sections 5.2.3.3 and 7.2.4;
            [stored-exception-keeps-locals.md](../_facts/stored-exception-keeps-locals.md)).
         4. `capture.py` and `replay.py` depend on `rank_log.py` (instance_a.md section 2.3).
      2. Undefined:
         1. Does one function give both texts to `rank_log.py`, `capture.py` and `replay.py`? If yes: its module, its
            name and its signature.
         2. Does the rule of item 3.4.1.1 for a `str(e)` that raises apply to the `reason=` texts of instance_a.md
            sections 5 and 7?
      3. Candidate owning file: instance_a.md sections 2.3 and 2.7.2 (candidate; the user decides).
      4. Used by: Steps 25 and 27. If the definition puts the function into `rank_log.py`, Step 25 adds it there and
         makes `end_with_exception()` call it; the interface of `end_with_exception()` (Step 15) stays.
      5. User decisions: none.
   5. **E23.5: the interfaces of `capture.py` and `after_run.py` that other modules call.**
      1. Fixed by the sources:
         1. `run_phase()` returns the capture, the tracker and the `set[str]` of the case identifiers of the
            UNRESOLVABLE_PATH records (instance_a.md section 5.1.5). It uses `runner.model`, the field `cases` of the
            rank input, `points` and `input_args` (instance_a.md sections 5.1.1-5.1.4), and rank 0 prints the CP85.6
            records (instance_a.md section 5.1.3).
         2. The capture needs `instance` and the rank number for the basenames, `config_dir` for `dumped_paths()`, and
            the writer (instance_a.md sections 5.2.3.2 and 5.8.1.4).
         3. `Capture` is the `CallObserver` of [component_paths.md](../component_paths.md) section 5.5. It keeps the
            unseen cases set, the call-to-case map, the replay list and the basenames of the data files, and gives
            them to phase=after_run and phase=replay; `dumped_paths(call_id) -> tuple[str, ...]` (instance_a.md
            sections 5.2.1 and 5.8.1).
         4. `after_run_phase()` gets the capture, the `set[str]` of item 3.5.1.1, the extension-point object, the
            writer, the rank number and W, and it returns the 3-tuple `(comparison.final, lists.calls,
            lists.not_appropriate)` (instance_a.md sections 6.1 and 6.1.8).
         5. `replay_phase(lists, capture, tracker, points, writer, instance, config_dir, rank)` (instance_a.md
            section 7).
      2. Undefined:
         1. The parameter list (names and order) of `run_phase()`.
         2. The parameter list (names and order) of `after_run_phase()`.
         3. The parameters of the constructor of `Capture`.
         4. The names and the types of the attributes or methods through which `Capture` gives the unseen cases set,
            the call-to-case map and the replay list to `after_run.py` and `replay.py`.
      3. Candidate owning file: instance_a.md sections 5.1, 5.8 and 6.1 (candidate; the user decides).
      4. Used by: Steps 25, 26, 27 and 28.
      5. User decisions: none.
   6. **E23.6: the builder of the torchrun command and the printed command.**
      1. Fixed by the sources:
         1. The command is `[sys.executable, "-m", "torch.distributed.run", <the torchrun options as in cli.py:206-210>,
            "-m", "harness.instance_rank", <the $-escaped rank input>]` ([spec_update.md](../../spec_update.md)
            `processes.md`: 11). The torchrun options go to torchrun as `main()` of
            [cli.py:202-213](../../../../xfuser/cli.py#L202-L213) gives them ([spec_update.md](../../spec_update.md)
            `processes.md`: 9.7).
         2. The command escapes every `$` of the serialized rank input to `$$`. `RankInput.to_json()` itself stays
            unescaped (instance_a.md section 2.2.2; [spec_update.md](../../spec_update.md) `processes.md`: 12;
            [torchrun-macros-substitute.md](../_facts/torchrun-macros-substitute.md)).
         3. "The launcher prints the command" ([spec_update.md](../../spec_update.md) `processes.md`: 11).
         4. The check of the size of the escaped rank input against `MAX_ARG_STRLEN` is a check of the launcher
            (instance_a.md section 2.2.2; [spec_update.md](../../spec_update.md) `processes.md`: 18). Step 55 implements
            it.
         5. [processes.md](../processes.md) is the file that describes the command (instance_a.md section 2.1.1).
      2. Undefined:
         1. The interface of the builder: its name, the form of the torchrun options (the mapping that
            `extract_torchrun_args()` of `xfuser/cli.py` returns, or five values), the form of the rank input (a
            `RankInput` or its JSON text), and its result.
         2. The printed command: its text (for example one line with shell quoting), the stream, and the time of the
            print.
      3. Candidate owning file: `processes.md` (candidate; the user decides).
      4. Used by: Steps 29, 30, 55 and 58.
      5. User decisions: the `$` escape of item 3.6.1.2 ([spec_update.md](../../spec_update.md) `processes.md`: 11,
         "User's decision").
4. **Single-step questions.**
   1. Step 24: none.
   2. Step 25:
      1. **Q25.1.** The form in which rank 0 prints each CP85.6 record to stdout. Evidence:
         [component_paths.md](../component_paths.md) section 5.6.2 says "Rank 0 also prints the records to the
         console" and refers to `files.md` for the format; `files.md` is an outdated hint.
         [spec_update.md](../../spec_update.md) (`files.md`: 19) gives only the fields of the record in the rank log.
         instance_a.md section 5.1.3 says only that the rank "also prints each record to stdout".
      2. **Q25.2.** The text of `reason=` of a CALL_EXCEPTION record when RL60.2 found a problem, and the content of
         `traceback=` in this case. Evidence: instance_a.md section 5.5.3 says "If step 2 found a problem, the reason
         also names it", and RL60 says "its reason then also names that problem". No source gives the joined text or
         the order of its two parts, and no source says if `traceback=` also holds the traceback of a problem of
         RL60.2 that has one (instance_a.md section 5.5.2).
      3. **Q25.3.** The text of `reason=` of an UNSUPPORTED record from an exception of a save that is not
         `UnsupportedData`. Evidence: instance_a.md section 5.5.2 says "The reason then has the type and the message
         of the exception". The form `<type>: <message>` is given only for CALL_EXCEPTION (section 5.5.3), for the
         failure statuses (section 7.3.2) and for `exception=` (section 2.7.2.1). Candidate answer: the same form.
   3. Step 26: none.
   4. Step 27:
      1. **Q27.1.** The text of `reason=` of CALL_A_NOT_APPROPRIATE. Evidence: instance_a.md section 7.1.1.1.1 gives
         the text only as an example (`RL100: ranks of A without DUMPED: 0, 2; ranks of A with CASE_CALLS_MISMATCH:
         1`, "omitting an empty part"), and RL100 says only that the reason names these ranks. Candidate answer: the
         text of the example is the format, and a record with one part has only that part after `RL100: `.
   5. Step 28:
      1. **Q28.1.** The texts that `main()` prints to stderr, and the text of the `RuntimeError` of instance_a.md
         section 4.3. Evidence: instance_a.md sections 2.2.4 and 2.5.1.1 say "prints the reason to stderr", section
         2.2.6.4 says "prints a warning to stderr", and section 4.3 says "raising `RuntimeError` with these four
         values". No source gives a text, and no source gives the content of the warning. Questions: can the
         implementing agent select these texts, so that the tests check only their content? Which content must the
         warning of rank 0 have (candidate: the name of the variable and its value)?
   6. Step 29. No specification file describes the milestone driver. [plan.md](../plan.md) section 3.5.2 says only
      that the run command has a plain timeout, because no launcher enforces the deadlines.
      1. **Q29.1.** How the agent starts the driver: with the path of a script, or as a module with `-m`. E01.4
         (Step 01) gives the directory and the name of the driver and says if it is a module of `harness/`; this
         question does not ask them.
      2. **Q29.2.** The command line of the driver. Which of these values are parameters, and which are fixed: the
         path of the YAML file, the name of the entry, the overrides, the cases, the data directory, the timeout, and
         the instance? Evidence: [test_definition.md](../test_definition.md) section 2.1 defines the configuration
         only as a configuration call of a test module, and the driver runs no pytest. The command line must let
         Step 40 add the instance B and the parameters of B without a change of the interface for A.
      3. **Q29.3.** How the driver gets N, the torchrun options and the runner flags. Evidence: HL120 and
         [spec_update.md](../../spec_update.md) (`processes.md`: 9.2-9.5) give these steps to the launcher, and Step 55
         implements them after this step. The entry `wan2_2.default.gfx950` has no field `num_gpus`
         ([wan2_2.yaml:23-39](../../../../../.ci/benchmark_configs/wan2_2.yaml#L23-L39)), so the launcher computes N
         with `get_nproc_per_node()`. Candidate answers: (a) N and the torchrun options are parameters of the driver,
         and all flags of the flag builder go to the ranks, because the entry has no torchrun option in `args`; (b) the
         driver calls the functions of `xfuser/cli.py` in the order of `main()`, with the copy mark of
         [spec_update.md](../../spec_update.md) (`processes.md`: 9.4); (c) the code of Step 55 for these steps comes
         before this step.
      4. **Q29.4.** The configuration directory of the run (`config_dir`, instance_a.md section 2.2.3). Who creates
         it, and what does the driver do when the directory holds files of an earlier run? Evidence: a rank log that
         exists makes the rank return 1 (instance_a.md section 2.5.1.1), and a data file that exists makes its call
         UNSUPPORTED (instance_a.md section 5.3.8.2).
      5. **Q29.5.** The timeout: its default value, and what the driver does when the timeout ends (which processes
         it stops, with which signals, and its exit code). Evidence: the deadlines of TD100 are values of the
         launcher; no source gives a value or a stop procedure for a direct start.
      6. **Q29.6.** The environment of the ranks. Does the driver set `HSA_DISABLE_COREDUMP_ON_EXCEPTION` (TD130 gives
         this to the launcher)? Does it do the checks of `PYTHONOPTIMIZE`, `PET_VIRTUAL_LOCAL_RANK`, `PET_MAX_RESTARTS`
         and `TORCH_FORCE_WEIGHTS_ONLY_LOAD` ([spec_update.md](../../spec_update.md) `processes.md`: 11.1, 17 and 24;
         Step 55)?
      7. **Q29.7.** The output and the exit code of the driver. Does the driver examine the rank logs for the success
         criteria of Step 31, or does the agent of Step 31 examine them? Evidence: the reader of the rank logs comes
         with Step 37.
      8. **Q29.8.** The tests of the driver. Does a test run the driver on CPU with the fake runner of Step 22?
   7. Step 30: none. E17.8 (Step 17) gives the rendezvous of the test, and E01.2 (Step 01) gives the place of the
      helpers of the tests.
   8. Step 31. [plan.md](../plan.md) section 3.5.5.1 gives the success criteria of M1; the points below are not in
      it.
      1. **Q31.1.** The cases of the run. Evidence: test_definition.md section 2.1 lists four component paths for
         `wan2_2.default.gfx950`, as the example of a test module. Candidate answer: these four paths.
      2. **Q31.2.** Does the run of M1 leave its configuration directory, with the rank logs and the data files of
         A, in place for Step 41 (Q41.1 uses the answer)? E01.4 (Step 01) gives the directory of the data of the
         milestones and when this data is deleted; this question does not ask them.
      3. **Q31.3.** The value of the timeout for this run. Evidence: TD100.1 gives 5, 10, 2 and 2 minutes for
         phase=loading, phase=run, phase=after_run and phase=cleanup of A, and phase=replay has no phase deadline;
         these are deadlines of the launcher.
      4. **Q31.4.** Does M1 succeed when a rank writes FIDELITY_FAILED or a failure status of the fidelity check for
         a call, or when a call gets UNSUPPORTED or CALL_EXCEPTION in place of DUMPED? Evidence: the success criteria
         name only "a fidelity status". Until Step 44, a call whose inputs have views of one storage with different
         dtypes is UNSUPPORTED (Step 19.6.5), so the answer also decides if M1 succeeds with this state.
      5. **Q31.5.** The results that the agent records as facts. Candidates: the duration of each phase from the
         timestamps of the `phase=` records, against TD100.1; the number of the calls of each case, against
         test_definition.md section 3.3.4; the size of the data files; the statuses of each rank.
5. **Procedure** ([plan.md](../plan.md) sections 3.3.4-3.3.6).
   1. The agent that runs this step examines each entity of item 3 against the sources. It shows the user the exact
      list of what is missing, and stops. The user has the specification updated in a specification session. The steps
      that use an entity are blocked until the entity is defined.
   2. The agent asks the user each question of item 4. It writes each answer into item 5 of the step that uses it
      (Step 31.8). Each such edit, and each status edit, goes through the modification gate of the user.
   3. When an entity is defined, the agent writes the file and the section of its definition into the table of item 6.
      This location is authoritative for the later steps, also when the file is otherwise an outdated hint.
   4. This step can run before the code of the earlier steps exists. It needs only the steps of item 2.
   5. With E23.2, the agent also shows the user Q43.1 and Q43.2, and E42.1 and E42.5 (all in Step 42), because their
      answers can need a field of the class `SupportFacts` (items 3.2.2.1.2, 3.2.2.1.6 and 3.2.2.3). Step 42 stays the
      owner of these questions and entities.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E23.1 | |
   | E23.2 | |
   | E23.3 | |
   | E23.4 | |
   | E23.5 | |
   | E23.6 | |

7. **Pass criteria.**
   1. Each entity E23.1-E23.6 has its location in the table of item 6, and the specification at that location answers
      each point of the "Undefined" list of the entity.
   2. For E23.2, instance_a.md section 3.4.2.2 states the user decision of item 3.2.5.
   3. Each question Q25.1-Q25.3, Q27.1, Q28.1 and Q29.1-Q29.8 has its answer in item 5 of its step, and each
      question Q31.1-Q31.5 has its answer in Step 31.8.

## Step 24: `ExtensionPoints` base class

1. **Type and goal.** `code`. Implement `harness/extension_points.py` with the class `ExtensionPoints`: one method for
   each extension point, with the behavior of A. Create `harness/support.py` with the class `SupportFacts` only
   (the candidate of E23.2; the location of E23.2 decides).
2. **Prerequisites.** Steps 07 (`ListsOfA`), 14 (`RankInput`) and 23 (gate: E23.1, E23.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/extension_points.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness/support.py` (mandated: instance_a.md section 2.3). This step creates the file with
      the class `SupportFacts` only, if the location of E23.2 confirms the candidate of E23.2.2.2.
   3. `<harness tests>/test_extension_points.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IA10, IB10, RL80, RL100, RL120, HL100).
   2. Up-to-date specification: instance_a.md sections 2.3, 2.4 and 6.4.6; [index.md](../index.md) section 3.2.8; the
      locations of E23.1 and E23.2 in the table of Step 23.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 13 and 14;
      `harness_tests.md (new file)`: 17).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `ExtensionPoints.__init__(self, rank_input: RankInput)` stores `self._rank_input = rank_input` (instance_a.md
      section 2.4.1).
   2. The class has one method for each row of the table of instance_a.md section 2.4.1, with the signature of the
      row and the behavior of the column "A":
      1. `process_setup()`: nothing.
      2. `pre_build_support_reasons(actual, facts) -> list[str]`: returns `[]`.
      3. `support_reasons(config, facts) -> list[str]`: returns `[]`.
      4. `after_load(runner)`: nothing.
      5. `model_execution_context()`: returns `contextlib.nullcontext()`.
      6. `pause_audit()`: returns `contextlib.nullcontext()`.
      7. `after_run_shared(rank) -> tuple[object, object]`: returns `(None, None)`.
      8. `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases) -> ListsOfA`:
         returns `ListsOfA([], {}, [])`.
      9. `dumped_call_settled(call_id: str, paths: tuple[str, ...]) -> None`: nothing.
      10. `cast_inputs_of_a(args, kwargs) -> tuple[tuple, dict]`: returns `(args, kwargs)`.
   3. If the location of E23.1 adds an extension point, the class also has its method, with the behavior of A that the
      location gives.
   4. The docstring of each method states the contract for B (instance_a.md section 2.4.1). Its content comes from the
      columns "Place" and "B" of the row of the method. The outdated `instance_b.md` is not a source of these texts.
   5. The class has no check of the instance (instance_a.md section 2.4.1: "the shared program has no checks of the
      instance").
   6. `support.py` holds the frozen dataclass `SupportFacts` with exactly the fields of the location of E23.2. Reasons:
      `extension_points.py` depends on `support.py` for this class (instance_a.md section 2.3), and Step 43 adds the
      functions of `support.py` without a change of the class. If the location of E23.2 gives another way to get the
      type, this step follows it.
   7. Imports: `extension_points.py` imports `rank_input.py`, `replay_lists.py` and `support.py`, and no torch and no
      xfuser at module level (instance_a.md sections 2.3 and 2.3.3). `support.py` imports no torch, no xfuser, no
      rank log and no pytest (instance_a.md section 2.3).
   8. This step does not implement: `InstanceB` (Steps 34, 35, 38 and 39); the functions
      `pre_build_unsupported_reasons()` and `unsupported_reasons()` of `support.py` and the facts functions of
      `xdit_runner.py` (Step 43); the calls of `pre_build_support_reasons()` and `support_reasons()` (Step 43, at the
      two places that Step 28 holds); the calls of the other extension points (Steps 25-28).
7. **Estimated production code lines.** About 60: about 45 for `extension_points.py`, and about 15 for `SupportFacts`
   (this part depends on the location of E23.2).
8. **Required tests.**
   1. Each method of `ExtensionPoints(rank_input)` gives the result of item 6.2. `cast_inputs_of_a(args, kwargs)`
      returns the same two objects. The two context managers enter and exit, and `pause_audit()` works when it is
      entered inside itself.
   2. In a fresh interpreter, `import harness.extension_points` leaves `sys.modules` without `torch`, without `xfuser`
      and without their submodules (instance_a.md section 2.3.3).
   3. If this step creates `support.py` (item 3.2): in a fresh interpreter, `import harness.support` leaves
      `sys.modules` without `torch`, `xfuser` and `pytest` ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 17; instance_a.md sections 2.3 and 2.3.4).
   4. If this step creates `support.py` (item 3.2): `SupportFacts` is frozen, and it has the fields of the location of
      E23.2. Otherwise, the test of the class is in the step that the location of E23.2 names for the class.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_extension_points.py`.
   2. Checklist:
      1. Each method name, parameter list and result agrees with the table of instance_a.md section 2.4.1 and with
         the location of E23.1.
      2. If this step creates `support.py`: `SupportFacts` agrees with the location of E23.2, and `support.py` holds
         nothing else.
      3. The import tests run in a fresh interpreter.

## Step 25: `phase=run` capture

1. **Type and goal.** `code`. Implement `harness/capture.py` with `run_phase()` and `Capture`: the path checks, the
   interception records, the pipeline run, the capture of RL60, the synchronizations of RL65.1-RL65.3, and the saves
   inside `excluded()` (RL70). The step implements the complete procedure of [instance_a.md](../instance_a.md) section
   5 and stays in one piece.
2. **Prerequisites.** Steps 02 (`data_file_name()`, `check_basename_length()`), 10 and 11 (`resolve_paths()`), 12
   (`CallTracker`, `CallObserver`), 15 (the writer, `end_with_exception()`), 16 (`device.py`), 19 (`save_inputs()`,
   `save_outputs()`, `UnsupportedData`, the content identifiers), 24 (`ExtensionPoints`) and 23 (gate: E23.4, E23.5,
   Q25.1-Q25.3). Gate entities and questions of earlier gates: E13.1 (the keys of the records) and E13.4 (Step 13),
   E17.1 (Step 17), and Q09.2 (asked in Step 01; its answer is in Step 09.5).
3. **Target files.**
   1. `xDiT/tests/component/harness/capture.py` (mandated: instance_a.md section 2.3).
   2. `<harness tests>/test_capture.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP85.6, CP140, IA20, IA30, IA80, RL60, RL65, RL70,
      FD30.6, FD40, HL80, HL140, HLS17 rows 1-4 and 18).
   2. Up-to-date specification: instance_a.md sections 2.3, 2.4, 2.5.4, 2.7.2, 2.8.3, 5 and 6.4.3.1;
      [component_paths.md](../component_paths.md) sections 4.1, 5.1, 5.5 and 5.6; the locations of E23.4 and E23.5 in
      the table of Step 23; the locations of E13.4 (`warnings=`) and E17.1 (content identifiers).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 17 and 19;
      `harness_tests.md (new file)`: 21.6, 22.1-22.4 and 22.6-22.10).
   4. Facts: [stored-exception-keeps-locals.md](../_facts/stored-exception-keeps-locals.md).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q25.1: not answered (asked in Step 23).
   2. Q25.2: not answered (asked in Step 23).
   3. Q25.3: not answered (asked in Step 23).
6. **Scope and key invariants.**
   1. **`run_phase()`** has the interface of the location of E23.5 and does the steps of instance_a.md section 5.1 in
      this order:
      1. It calls `resolve_paths(runner.model, cases)`. For each case of `cases` with an entry in
         `PathResolution.errors`, in the order of `cases`, it writes `status=UNRESOLVABLE_PATH case=<case_id>
         reason=<reason>` (section 5.1.1; CP140).
      2. It makes the capture with the cases without a path error and with `points`, and then
         `CallTracker(resolution, capture)` (section 5.1.2).
      3. For each record of `tracker.interception_records()`, in its order, it writes `call_rule=<rule>
         mechanism=<mechanism> element=<element> cases=<list of case identifiers>`, without `case=`. The rank with
         `LOCAL_RANK` 0 also prints each record to stdout, in the form of the answer to Q25.1 (section 5.1.3;
         component_paths.md section 5.6).
      4. It calls `runner.run(input_args)` once, inside `with points.model_execution_context():` and `with
         tracker.counting():`. The two contexts wrap this call only. The call also runs when each case has a path
         error. `run_phase()` ignores the return value (section 5.1.4).
      5. It returns the capture, the tracker and the `set[str]` of the case identifiers of the UNRESOLVABLE_PATH
         records. It removes no interception (section 5.1.5).
      6. It catches no exception of items 6.1.1-6.1.4. Such an exception, also an exception that leaves
         `runner.run()`, ends the rank through the top level of Step 28 (sections 5.1.6 and 5.5.5).
   2. **State of `Capture`** (section 5.2.1): the unseen cases set, at the start the cases without a path error in the
      order of `cases`; the call-to-case map; the replay list; and the basenames of the data files of each call of the
      map. `Capture` gives this state through the interface of the location of E23.5.
   3. **`call_started(case_id, call_id, args, kwargs)`** runs its body inside `with points.pause_audit():` and does
      these steps (section 5.2.3):
      1. RL65.3: it calls `device.synchronize()`. If the call raises, the capture adds the note `before the call
         <call_id> of the case <case_id> (RL65.3)` with `add_note()` and calls `end_with_exception(exc, writer)`. The
         call then has no ABOUT_TO_START record (section 5.6.2).
      2. RL60.1, in this order: it removes the case from the unseen cases set, if the case is in it; it adds the call
         to the call-to-case map; it makes the two basenames with `data_file_name(instance, rank, call_id,
         content_id)`, with the content identifiers of the inputs file and of the outputs file; then it writes
         `status=ABOUT_TO_START case=<case_id> call=<call_id> files=[[<inputs file>], [<outputs file>]]`. The map
         has the call before the record exists (sections 5.2.3.2 and 6.4.3.1).
      3. RL60.2, inside `writer.excluded()`: it gets the random-number states with `device.get_rng_states()`, outside
         the `try` of the problems of the call. Then it calls `check_basename_length()` for both basenames, and
         `save_inputs(path, args, kwargs, rng_states)`, where `path` is `config_dir` joined with the basename of the
         inputs file (sections 5.2.3.3, 5.3.2.1 and 5.8.1.4).
      4. A problem of RL60.2 is `(reason: str, traceback_text: str | None)`. The capture makes it inside the `except`
         clause and keeps no exception object (section 5.2.3.3). The rules of section 5.5.2 give its content:
         1. The capture catches the `ValueError` of `check_basename_length()` around this call only. The reason is
            the message, and the problem has no traceback text.
         2. An `UnsupportedData` of `save_inputs()` is a problem of the data: the reason is its reason, and the
            problem has no traceback text (section 5.5.1).
         3. Each other `Exception` of `save_inputs()`, for example an `OSError` or an out-of-memory error, gives a
            reason with the type and the message of the exception (the answer to Q25.3) and the formatted traceback
            (the location of E23.4).
      5. `save_inputs()` returns the warnings of the call. A save that raises returns no warnings (section 5.3).
      6. It returns a token with the case identifier, the call identifier, the basenames, the problem of RL60.2 or
         `None`, and the list of the warnings of the call (section 5.2.3.4). The token agrees with the answer to
         Q09.2 in Step 09.5 (can `call_started()` return `None` as its token).
   4. **`call_ended(token, result, exception)`** runs its body inside `with points.pause_audit():` and does these
      steps (section 5.2.4):
      1. If `exception` is `None`, it calls `device.synchronize()` (RL65.1). An exception of this call becomes the
         exception of the call.
      2. If the call raised, or the synchronization of item 6.4.1 raised: it writes `status=CALL_EXCEPTION
         case=<case_id> call=<call_id> reason=<type>: <message> traceback=<text>`. If RL60.2 found a problem, the
         reason also names it, as the answer to Q25.2 says, and no UNSUPPORTED record exists for the call (section
         5.5.3). Then it calls `device.synchronize()` (RL65.2); if this call raises, the capture calls
         `end_with_exception(exc, writer)` (section 5.6.4). It does not do RL60.4 and RL60.5. If the call raised,
         `call_ended()` returns. If the synchronization of item 6.4.1 raised, `call_ended()` raises that exception at
         the end of this item.
      3. Otherwise, if RL60.2 found a problem: it writes `status=UNSUPPORTED case=<case_id> call=<call_id>
         reason=<reason>`, with `traceback=` only if the problem has a traceback text. It saves no outputs.
      4. Otherwise, RL60.4, inside `writer.excluded()`: it calls `save_outputs(path, result)`. If the save raises an
         `Exception`, the capture makes the problem as item 6.3.4.2 or 6.3.4.3 says and writes UNSUPPORTED with it.
         Otherwise, RL60.5: it writes `status=DUMPED case=<case_id> call=<call_id> files=<files>`, with the value of
         `files=` of the ABOUT_TO_START record, and appends the call identifier to the replay list.
      5. The record of items 6.4.2-6.4.4 comes after the `excluded()` blocks of the call. It carries the warnings of
         the call, in the form of E13.4, and then the list of the warnings is empty (section 5.2.4; FD30.6).
   5. **Exceptions inside the capture** (section 5.2.5). `call_started()` does not raise, and `call_ended()` raises
      only the exception of item 6.4.1. The capture catches each other `Exception` of the two methods, for example a
      `ValueError` of `data_file_name()` or an exception of `device.get_rng_states()`, and calls
      `end_with_exception(exc, writer)`. The exception that `call_ended()` raises at the end of item 6.4.2 is not such
      an exception. An error of a write of the rank log ends the rank in the writer (instance_a.md section 2.5.6).
   6. **Nested calls.** Each open call of a selected case gets its own `call_ended()`, so its own CALL_EXCEPTION
      record and its own synchronization of RL65.2 (section 5.5.4).
   7. **`device.py`.** The capture calls `device.synchronize()` and `device.get_rng_states()` through the module
      object `device`, and it does not test `is_cpu_mode()` at the call (instance_a.md section 2.8.3).
   8. **`duration_excluded`.** Only the saves of items 6.3.3 and 6.4.4 run inside `excluded()`. The records, the path
      checks, the installation of the interceptions, the interception records and the synchronizations run outside
      (section 5.7).
   9. **After the run.** `dumped_paths(call_id) -> tuple[str, ...]` returns `config_dir` joined with each basename of
      the field `files=` of the DUMPED record of the call. The capture does not call `dumped_call_settled()` (section
      5.8).
   10. `capture.py` imports no pytest. Its dependencies are those of its row in instance_a.md section 2.3.
   11. This step does not implement: the warnings of FD30.5 in `save_inputs()` (Step 44; the capture carries the
       warnings that `save_inputs()` returns); the top level and the exit codes (Step 28); the tests of the capture in
       a rank process with a runner that fails (Steps 47 and 48).
   12. State until Step 44 (Step 19.6.5): `save_inputs()` returns an empty list, and for inputs with views of
       one storage with different dtypes `torch.save()` raises, so the call gets UNSUPPORTED with `traceback=`
       (item 6.3.4.3; instance_a.md sections 5.3.5.1 and 5.5.2).
7. **Estimated production code lines.** About 160. The procedure is cohesive, so the step stays in one piece.
8. **Required tests.** The tests run in the test process on CPU, with stand-ins that the test makes: a runner object
   with `model` (a small tree of `torch.nn.Module` objects; HL20 permits this for the tests of the harness) and
   `run(input_args)`; a subclass of `ExtensionPoints` that records its calls; replacements of `device.synchronize()`,
   `device.get_rng_states()` and `end_with_exception()`. The replacement of `end_with_exception()` records its
   arguments and raises a `BaseException` of the test. Reason: `end_with_exception()` ends the process through
   `end_rank()` and `os._exit()` and does not return (instance_a.md sections 2.7.1 and 2.7.2), so the code after its
   call must not run in the test, and the capture does not catch a `BaseException` that is not an `Exception` (item
   6.5). `resolve_paths()`, `CallTracker`, the writer and the saves are the code of the earlier steps.
   1. A call of a selected case: ABOUT_TO_START and DUMPED with the same `files=`; both files exist; the replay list,
      the call-to-case map and `dumped_paths()` have the call ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 22.7).
   2. The UNRESOLVABLE_PATH records are in the order of `cases`; the returned set has their cases; then the CP85.6
      records come in the order of `interception_records()`, without `case=`; only rank 0 prints them; a call that no
      case selects has no record ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.9).
   3. `runner.run()` runs once also when each case has a path error. `model_execution_context()` is entered once,
      around `runner.run()` only. `pause_audit()` is entered around the bodies of `call_started()` and `call_ended()`.
   4. The call-to-case map has the call when the writer gets the ABOUT_TO_START record (item 6.3.2).
   5. Nested calls with an exception: one CALL_EXCEPTION for each open call, each with its synchronization of RL65.2,
      and the caller of the outer call gets the exception ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 22.1).
   6. A problem of RL60.2 and then an exception of the call: one CALL_EXCEPTION whose reason names both, and no
      UNSUPPORTED ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.2).
   7. An exception of the synchronization of RL65.1: CALL_EXCEPTION, no outputs file, the synchronization of RL65.2 runs
      after the record, and the caller of the component gets the exception ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 22.3).
   8. An exception of the synchronization of RL65.2: `end_with_exception()` gets it. An exception of the synchronization
      of RL65.3: no ABOUT_TO_START, and `end_with_exception()` gets the exception with the note of item 6.3.1
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.6, the part without a rank process).
   9. UNSUPPORTED: a basename longer than 255 bytes (the reason is the message of the `ValueError`, no `traceback=`, the
      component still runs, no outputs file); an `UnsupportedData` of `save_inputs()` (no `traceback=`); an inputs file
      that exists already (`traceback=` present); outputs with a mapping key that is not a `str`, and with an object
      that TM40 does not permit; an outputs file that exists already ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 22.4 and 22.8, and 21.4 for the record of one value that FD30.3 does not permit;
      the tests of each condition of the data are in Steps 18, 19 and 44).
   10. `duration_excluded` grows by the time of the saves and not by the time of the synchronizations
       ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.10).
   11. Warnings: with a stand-in for `save_inputs()` that returns two warnings, both are in the record that ends the
       call, and ABOUT_TO_START has none ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.6 and
       22.7).
   12. Defects: an exception of `data_file_name()` and an exception of `device.get_rng_states()` reach
       `end_with_exception()`; the exception of RL65.1 does not.
   13. The token holds only texts for a problem of RL60.2, and no exception object.
   14. An exception that the stand-in pipeline does not handle leaves `run_phase()` after the CALL_EXCEPTION record
       ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.5, the part without a rank process).
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_capture.py`.
   2. Checklist:
      1. The order of the steps agrees with instance_a.md sections 5.1, 5.2.3 and 5.2.4.
      2. The `try` of the problems of the call wraps only `check_basename_length()` and the saves; `get_rng_states()`
         is outside it.
      3. No exception object stays in a token or in the capture.
      4. `device.*` is called through the module object.
      5. The texts of Q25.1-Q25.3 agree with the answers in item 5.
      6. No pytest import.

## Step 26: `phase=after_run`

1. **Type and goal.** `code`. Implement `harness/after_run.py` with `after_run_phase()`: the NOT_REACHED records, the
   one gather of RL80, the CASE_CALLS_MISMATCH records, the lists of A, and the CALL_A_NOT_FOUND records.
2. **Prerequisites.** Steps 07 (`compare_replay_lists()`, `ListsOfA`), 15 (the writer), 24 (`ExtensionPoints`), 25
   (`Capture`) and 23 (gate: E23.5). Gate entities of an earlier gate: E13.1 (the keys of the records) and E13.4
   (Step 13).
3. **Target files.**
   1. `xDiT/tests/component/harness/after_run.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `<harness tests>/test_after_run.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL80, RL120, IA30, HLS17 rows 19, 20 and 26).
   2. Up-to-date specification: instance_a.md sections 2.3, 2.4, 5.8, 6.1 and 6.3; the location of E23.5 in the table
      of Step 23; the location of E13.4 (`warnings=`).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 20; `harness_tests.md (new file)`: 23).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `after_run_phase()` has the interface of the location of E23.5. It gets the capture with its state after the
      run, the `set[str]` of the case identifiers of the UNRESOLVABLE_PATH records, the extension-point object, the
      writer, the rank number `int(LOCAL_RANK)` and W (instance_a.md section 6.1).
   2. It does the steps of instance_a.md section 6.1 in this order:
      1. For each case of the unseen cases set, in the order of `cases`, it writes `status=NOT_REACHED
         case=<case_id>` (section 6.1.1).
      2. `replay_items` is the replay list as a list of `(call_id, case_id)` tuples, with the case identifier from
         the call-to-case map. `local_shared, local_state = points.after_run_shared(rank)` (section 6.1.2).
      3. `gathered` is a list of W items `None`. The rank calls `torch.distributed.all_gather_object(gathered,
         (replay_items, local_shared))` once, on the default process group (section 6.1.3; RL80 requires one call).
      4. `comparison = compare_replay_lists([pair[0] for pair in gathered])` (section 6.1.4).
      5. For each `mark` of `comparison.marks[rank]`, in order: it writes `status=CASE_CALLS_MISMATCH case=<case_id>
         call=<call_id>`, with `reason=<reason>` only when `mark.reason is not None` (no `reason=null`), and then it
         calls `points.dumped_call_settled(mark.call_id, capture.dumped_paths(mark.call_id))` (sections 6.1.5 and
         6.3.1).
      6. `lists = points.lists_of_a(comparison.final, [pair[1] for pair in gathered], local_state, recorded_calls,
         case_level_cases)`. `recorded_calls` is the set of the keys of the call-to-case map. `case_level_cases` is
         the set of the case identifiers of the UNRESOLVABLE_PATH and NOT_REACHED records of the rank (section
         6.1.6).
      7. For each `(call_id, case_id)` of `lists.not_found`, in its order, it writes `status=CALL_A_NOT_FOUND
         case=<case_id> call=<call_id>`. It calls no `dumped_call_settled()` for these calls (section 6.1.7).
      8. It returns `(comparison.final, lists.calls, lists.not_appropriate)` (section 6.1.8).
   3. No record of this phase carries a warning. NOT_REACHED has no field `warnings=`; the two call records have the
      form of E13.4 for a record without warnings (section 6.1.9).
   4. `after_run_phase()` catches no exception. An exception of the gather, of an extension point or of
      `dumped_call_settled()` ends the rank through the top level of Step 28 (section 6.1.10).
   5. The function has no check of the instance: in A, the methods of `ExtensionPoints` return `(None, None)` and an
      empty `ListsOfA`, so A writes no CALL_A_NOT_FOUND (instance_a.md sections 2.4.1 and 6.1.6).
   6. `after_run.py` imports no pytest (instance_a.md section 2.3).
   7. This step does not implement: the barrier before `phase=after_run` and the barrier at the end of
      phase=after_run, which `main()` owns (Step 28; instance_a.md section 6); the variant of B (Step 38); the tests
      with `gloo` and two ranks (Steps 30, 48 and 49).
7. **Estimated production code lines.** About 60.
8. **Required tests.** The tests run in the test process, with a stand-in for `torch.distributed.all_gather_object()`
   that fills the list with the pairs of two ranks, a `Capture` or a stand-in with the interface of E23.5, and a
   subclass of `ExtensionPoints` that records its calls and returns the lists that the test gives.
   1. The order of the records: NOT_REACHED in the order of `cases`, then CASE_CALLS_MISMATCH, then
      CALL_A_NOT_FOUND. A NOT_REACHED record has no field `warnings=` (item 6.3).
   2. CASE_CALLS_MISMATCH: `reason=` only on a mark with a reason, and no field `reason` on the other marks; one
      `dumped_call_settled()` call directly after each record, with the paths of `dumped_paths()`.
   3. `all_gather_object()` is called once, with the pair `(replay_items, local_shared)`.
   4. The arguments of `lists_of_a()`: `recorded_calls` and `case_level_cases` as item 6.2.6 says, also with a case
      that has UNRESOLVABLE_PATH and a case that has NOT_REACHED.
   5. The result tuple with the lists of A (all empty) and with the lists that the stand-in returns.
   6. An exception of the stand-in gather or of `dumped_call_settled()` leaves `after_run_phase()`.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_after_run.py`.
   2. Checklist:
      1. One `all_gather_object()` call.
      2. The field `reason` is absent, not `null`, when `mark.reason is None`.
      3. The steps and their order agree with instance_a.md section 6.1.
      4. No check of the instance, and no pytest import.

## Step 27: `phase=replay`

1. **Type and goal.** `code`. Implement `harness/replay.py` with `replay_phase()`: the fidelity checks, the
   CALL_A_NOT_APPROPRIATE records, the replays of the inputs of A, and the procedure of RL100 for one call with its
   failure statuses and the lock step. The step implements the complete procedure of
   [instance_a.md](../instance_a.md) section 7 and stays in one piece.
2. **Prerequisites.** Steps 02 (`data_file_name()`), 12 (`replay_target()`), 15 (the writer, `end_with_exception()`),
   16 (`device.py`), 19 (`save_outputs()`), 20 (`read_inputs()`, `read_outputs()`, `compare_outputs()`, and
   `alignment_warnings()` only with option 1 of Q20.1, item 6.3.3), 24 (`ExtensionPoints`), 25 (`Capture`) and 23
   (gate: E23.4, E23.5, Q27.1). Gate entities and questions of earlier gates: E13.1 (the keys of the records) and
   E13.4 (Step 13), and E17.1 and Q20.1 (Step 17; the answer to Q20.1 is in Step 20.5).
3. **Target files.**
   1. `xDiT/tests/component/harness/replay.py` (mandated: instance_a.md section 2.3).
   2. `<harness tests>/test_replay.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IA20, IA40, IA50, IA80, IB50, RL65, RL90, RL100, RL120,
      FD30.4, FD30.6, HL140, HLS17 rows 5-15 and 27).
   2. Up-to-date specification: instance_a.md sections 2.3, 2.4, 2.7.2, 2.8.3, 5.8, 7.1-7.6 and 10;
      [component_paths.md](../component_paths.md) section 5.7; the locations of E23.4 and E23.5 in the table of Step
      23; the locations of E13.4 (`warnings=`) and E17.1 (content identifiers).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 21; `harness_tests.md (new file)`: 21.6,
      24.2-24.4, 24.6-24.9).
   4. Facts: [stored-exception-keeps-locals.md](../_facts/stored-exception-keeps-locals.md);
      [weights-only-env-override.md](../_facts/weights-only-env-override.md).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q27.1: not answered (asked in Step 23).
6. **Scope and key invariants.**
   1. **Interface.** `replay_phase(lists, capture, tracker, points, writer, instance, config_dir, rank)`. `lists` is
      the 3-tuple `(final, calls, not_appropriate)` of Step 26 (instance_a.md section 7). The case of each call comes
      from the call-to-case map of the capture (section 7.1).
   2. **Steps of the phase** (section 7.1), in this order:
      1. For each call of `final`, in its order: the procedure of item 6.3 as a fidelity check. If the call is a key
         of `not_appropriate`, directly after the procedure: the record `status=CALL_A_NOT_APPROPRIATE case=<case_id>
         call=<call_id> reason=<reason>`, and then `points.dumped_call_settled(call_id,
         capture.dumped_paths(call_id))`. `<reason>` names the ranks of A without DUMPED and the ranks of A with
         CASE_CALLS_MISMATCH from `not_appropriate[call_id]`, without an empty part, with the text of the answer to
         Q27.1 (section 7.1.1.1).
      2. Then, for each call of `calls`, in its order: the procedure of item 6.3 as a replay of the inputs of A
         (section 7.1.2).
      3. `replay_phase()` has no check of the instance and does not read the fidelity check override flag. With the
         empty lists of A, it runs only the fidelity checks (sections 7.1.4 and 7.1.5).
   3. **Procedure for one call** (section 7.2). It gets the call identifier, the case identifier and the kind of the
      replay. The procedure has the seven steps of RL100 ([requirements.md](../requirements.md); instance_a.md
      sections 7.2.1-7.2.7). In the text of this plan step, "step 1" to "step 7" in lower case are these steps of
      RL100, not steps of this plan.
      1. RL100 step 1. A fidelity check writes `status=PRE_FIDELITY case=<case_id> call=<call_id>`. A replay of the
         inputs of A writes `status=PRE_REPLAY case=<case_id> call=<call_id> file=<basename>`, where `<basename>` is
         `data_file_name(instance, rank, call_id, content_id)` with the content identifier of the outputs of a replay
         of the inputs of A. The rank does not check the length of this basename (section 7.2.1).
      2. RL100 step 2, the read. A fidelity check calls `read_inputs()` and `read_outputs()` on `config_dir` joined
         with `data_file_name(instance, rank, call_id, content_id)`, with the content identifiers of the inputs file
         and of the outputs file. A replay of the inputs of A calls `read_inputs()` on `config_dir` joined with
         `data_file_name("A", rank, call_id, content_id)`, with the content identifier of the inputs file, and then
         `points.cast_inputs_of_a(read.args, read.kwargs)`; the replay uses the arguments that this call returns.
         `read_inputs()` gets `cpu_mode=device.is_cpu_mode()` (sections 7.2.2.1, 7.2.2.2 and 7.4.1.2).
      3. RL100 step 2, the alignment. `alignment_warnings(read, args, kwargs)` examines the arguments of the replay,
         and the rank appends its warnings to the list of the warnings of the call (section 7.2.2.3). This call is
         not inside the `try` of the read or of the cast (item 6.6). The answer to Q20.1 in Step 20.5
         decides which step holds three things: the call of `alignment_warnings()` in `replay.py`; the test of
         [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 24.6), which is the test of item 8.7;
         and the defect test for `alignment_warnings()`, which is a part of the test of item 8.9.
         1. With option 1 of Q20.1, the function exists from Step 20 on with the signature of section 7.5 and
            returns an empty list until Step 44. This step holds the call and the two tests. Step 44 changes only
            the body of the function.
         2. With option 2 of Q20.1, the function does not exist before Step 44. This step then holds no call of the
            function, no test of item 8.7 and no `alignment_warnings()` part of the test of item 8.9, and Step 20 is
            a prerequisite of this step only for the reads and `compare_outputs()`. Step 44 holds the call and the
            two tests: it has `replay.py` and the test file of this step as target files, and this step as a
            prerequisite.
      4. RL100.3 and RL100.5. `device.synchronize()`, and then `torch.distributed.barrier()` on the default process
         group (sections 7.2.3 and 7.2.5). If the synchronization raises, the rank adds the note `in step <3 or 5> of
         the <fidelity check or replay of the inputs of A> of the call <call_id> of the case <case_id> (RL65.4)` with
         `add_note()` and calls `end_with_exception(err, writer)` (section 7.3.4).
      5. RL100.4. The rank gets `target = tracker.replay_target(case_id)` and follows the code of section 7.2.4:
         `saved = device.get_rng_states()`; inside `try`: `device.set_rng_states(rng_states)`, then `with
         points.model_execution_context(): result = target(*args, **kwargs)` and `device.synchronize()` (RL65.1); for
         a replay of the inputs of A, `save_outputs(path, result)` with `path` equal to `config_dir` joined with the
         basename of step 1; after a failure, the failure record and the synchronization of RL65.2; in `finally`:
         `device.set_rng_states(saved)`. After the `finally`, for a failure in a replay of the inputs of A:
         `points.dumped_call_settled(call_id, capture.dumped_paths(call_id))`. `rng_states` is `read.rng_states`.
         Only `target(*args, **kwargs)` runs inside `model_execution_context()`.
      6. RL100.6, fidelity check only. `differences = compare_outputs(expected, result)`. An empty list gives
         `status=FIDELITY_PASSED case=<case_id> call=<call_id>`. Otherwise the record is `status=FIDELITY_FAILED
         case=<case_id> call=<call_id> reason=<differences>`, with the items joined by `; ` (section 7.2.6).
      7. RL100.7, replay of the inputs of A only. `status=REPLAYED case=<case_id> call=<call_id>
         file=<basename>`, with the basename of step 1, and then `points.dumped_call_settled(call_id,
         capture.dumped_paths(call_id))` (section 7.2.7).
   4. **Failure statuses** (section 7.3.1). Only an `Exception` of these steps gives a failure status, in place of the
      status of step 6 or 7:
      1. `read_inputs()` or `read_outputs()`: FIDELITY_READ_FAILED or REPLAY_READ_FAILED.
      2. `cast_inputs_of_a()`: REPLAY_CAST_FAILED.
      3. The call, or the synchronization of RL65.1 directly after it: FIDELITY_EXCEPTION or REPLAY_EXCEPTION.
      4. `save_outputs()`, also `UnsupportedData`: REPLAY_WRITE_FAILED.
   5. **After a failure** (sections 7.3.2 and 7.3.3):
      1. The record is `status=<failure> case=<case_id> call=<call_id> reason=<type>: <message> traceback=<text>`,
         with the texts of the location of E23.4. The rank writes it when the failure occurs; in step 4, before the
         restore of the random-number states.
      2. Directly after the record: `device.synchronize()` (RL65.2). If it raises, the rank calls
         `end_with_exception(err, writer)`, also after a failure of step 2.
      3. In a replay of the inputs of A, after the synchronization of RL65.2 (and in step 4 after the restore of the
         random-number states): `points.dumped_call_settled()`.
      4. After a failure of step 2, the procedure does not run step 4 and runs steps 3 and 5. After a failure of step
         4, it runs step 5. It does not run steps 6 and 7.
   6. **Defects** (section 7.3.5). The procedure catches no other exception. An exception of a barrier, of
      `device.get_rng_states()` or `device.set_rng_states()`, of `replay_target()`, of `data_file_name()`, of
      `alignment_warnings()` (with option 1 of Q20.1, item 6.3.3), of `dumped_call_settled()` or of
      `compare_outputs()`, and each `BaseException` that is not an `Exception`, leaves `replay_phase()` and ends the
      rank through the top level of Step 28.
   7. **Warnings** (section 7.2.8). The record that ends the procedure (the status of step 6 or 7, or the failure
      status) carries the warnings of the call, in the form of E13.4, and then the list is empty. PRE_FIDELITY,
      PRE_REPLAY and CALL_A_NOT_APPROPRIATE have the form of a record without warnings.
   8. **Memory** (section 7.2.9). After the alignment check, the procedure keeps of the result of `read_inputs()`
      only the arguments of the replay and `read.rng_states`. After a failure of step 2, it clears `read`,
      `expected`, `args` and `kwargs` before steps 3 and 5. `failure` keeps the texts and not the exception. The
      procedure keeps no reference to the inputs, to the outputs of the read or to the result after it ends.
   9. **`device.py`.** `replay.py` calls `device.synchronize()`, `device.get_rng_states()` and
      `device.set_rng_states()` through the module object `device`, and it does not test `is_cpu_mode()` at these
      calls (instance_a.md section 2.8.3).
   10. `replay.py` imports no pytest. Its dependencies are those of its row in instance_a.md section 2.3.
   11. This step does not implement: the check inside `alignment_warnings()` (Step 44; item 6.3.3 gives the effect
       of the answer to Q20.1 on this step); `InstanceB.cast_inputs_of_a()` and the deletion in
       `dumped_call_settled()` (Steps 38 and 39); the barrier at the end of phase=replay (Step 28); the tests with
       `gloo` and two ranks (Steps 30, 48 and 49).
7. **Estimated production code lines.** About 160. The procedure is cohesive, so the step stays in one piece.
8. **Required tests.** The tests run in the test process on CPU, with stand-ins that the test makes: a replacement of
   `torch.distributed.barrier()` that counts its calls; replacements of the functions of the module `device`; a
   tracker stand-in with `replay_target()`; a capture stand-in with the interface of E23.5; a subclass of
   `ExtensionPoints` that records its calls; a replacement of `end_with_exception()` that records its arguments and
   raises a `BaseException` of the test (the reason is in Step 25.8; the procedure does not catch such an
   exception, item 6.6). The data files come from `save_inputs()` and `save_outputs()` of Step 19, also the inputs
   files with the instance `"A"` for the replays of the inputs of A.
   1. Each status of HLS17 rows 5-15 and 27: FIDELITY_PASSED; FIDELITY_FAILED with the differences joined by `; `;
      FIDELITY_READ_FAILED and REPLAY_READ_FAILED (a missing file, and a file that `torch.load()` rejects);
      REPLAY_CAST_FAILED; FIDELITY_EXCEPTION and REPLAY_EXCEPTION, from the call and from the synchronization of RL65.1;
      REPLAY_WRITE_FAILED; REPLAYED; CALL_A_NOT_APPROPRIATE with only the first part, with only the second part, and
      with both parts. Each failure record has `reason=` and `traceback=` ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 24.2).
   2. A failure of step 2 does not run step 4, and the barriers of steps 3 and 5 still run; a failure of step 4 runs
      step 5 ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.2).
   3. The random-number states after the procedure are the states before it, also after an exception of the call
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.3).
   4. The order: all fidelity checks come before the first PRE_REPLAY; CALL_A_NOT_APPROPRIATE comes directly after the
      record that ends the fidelity check of its call, also after a failure status; `dumped_call_settled()` runs after
      REPLAYED, after CALL_A_NOT_APPROPRIATE, and after the synchronization of RL65.2 (and the restore of the states) of
      a failure of a replay of the inputs of A, and not after a status of a fidelity check
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.4).
   5. The paths: a fidelity check reads the files of `instance`; a replay of the inputs of A reads the inputs file of
      `"A"` and writes the file of the field `file=`.
   6. `model_execution_context()` is active only during `target(*args, **kwargs)`.
   7. Warnings (with option 1 of Q20.1, item 6.3.3): with a stand-in for `alignment_warnings()` that returns two
      warnings, both are in the record that ends the procedure, and PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE
      have none; the next record of the call has none ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 21.6 and 24.6).
   8. An exception of the synchronization of step 3 and of step 5: `end_with_exception()` gets the exception with the
      note of item 6.3.4. An exception of the synchronization of RL65.2, after a failure of step 2 and after a failure
      of step 4: `end_with_exception()` gets it, and the failure record exists ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 24.8, the part without a rank process).
   9. Defects: an exception of `compare_outputs()`, of `replay_target()`, of the barrier and, with option 1 of Q20.1
      (item 6.3.3), of `alignment_warnings()` leaves `replay_phase()`, and the call has no failure status.
   10. With the empty lists of A, the rank log has no PRE_REPLAY and no CALL_A_NOT_APPROPRIATE
       ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.9).
   11. With `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` in `os.environ` and an inputs file that the weights-only unpickler
       rejects, the `reason=` of FIDELITY_READ_FAILED names the variable (instance_a.md section 7.4.4). The test of
       [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 24.7) with a rank that the test starts
       directly is in Step 48.
   12. After the procedure of a call, no object of the procedure refers to the inputs or to the result (a `weakref`
       to an input tensor is dead while the garbage collector is disabled).
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_replay.py`.
   2. Checklist:
      1. The steps and their order agree with instance_a.md sections 7.1-7.3, and step 4 agrees with the code of
         section 7.2.4.
      2. Only the read, the cast, the call with its synchronization, and `save_outputs()` give failure statuses.
      3. No exception object stays in a variable after its `except` clause.
      4. `device.*` is called through the module object.
      5. No check of the instance, and no pytest import.

## Step 28: Rank entrypoint `harness/instance_rank.py`

1. **Type and goal.** `code`. Implement `harness/instance_rank.py`: `main()` with the complete order of the phases, the
   barriers between the phases, the read of `XDITTEST_RUNNER_FACTORY`, and the top level of the exceptions and exit
   codes. The calls of the support checks are not in this step; Step 43 adds them at the two places that this step
   prepares.
2. **Prerequisites.** Steps 14 (`RankInput`), 15 (the writer, `end_rank()`, `end_with_exception()`), 16 (`device.py`),
   21 (`xdit_runner.py`), 22 (the fake runner, for the tests), 24, 25, 26, 27 and 23 (gate: E23.1, E23.3, E23.5, Q28.1).
   Gate entities of earlier gates: E01.1 and E01.2 (Step 01; the import of the fake runner module in a rank, and the
   marker of the tests that start `gloo` ranks), E13.1 (the keys of the records), E13.2 and E13.6 (Step 13), and
   E17.8 (Step 17).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_rank.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `<harness tests>/test_instance_rank.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL10, RL20, RL30, RL40, RL50, RL80, RL90, RL125, RL130,
      IA80, HL20, HL80, HL120, HL140).
   2. Up-to-date specification: instance_a.md sections 2.1-2.3, 2.6, 2.7, 3.1-3.3, 3.4.4, 4, 6 and 8; the locations
      of E23.1, E23.3 and E23.5 in the table of Step 23; the locations of E13.2 (the form of `started=true` and
      `finished=true`) and E13.6 (the exception types of `RankInput`) in the table of Step 13; the location of E17.8
      in the table of Step 17; the answers to Q15.1 (Step 15.5) and to Q21.1 (Step 21.5).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 14; `harness_tests.md (new file)`: 11, 12, 16
      and 17).
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q28.1: not answered (asked in Step 23).
6. **Scope and key invariants.**
   1. **Imports** (instance_a.md sections 2.3.2 and 2.3.3). At module level, `instance_rank.py` imports no torch, no
      xfuser, and no module that imports them. It imports `xdit_runner.py`, `device.py`, `call_tracking.py`,
      `capture.py`, `data_files.py`, `after_run.py`, `replay.py`, `torch` and `torch.distributed` only inside
      functions, after `points.process_setup()`. No module imports `instance_rank.py`.
   2. **`main()`** does these steps in this order and returns its exit code:
      1. It checks that `len(sys.argv) == 2`, reads the rank input with `RankInput.from_json(sys.argv[1])`, checks
         that `LOCAL_RANK` matches `0|[1-9][0-9]*` and `LOCAL_WORLD_SIZE` matches `[1-9][0-9]*`, and that `W >= 1`
         and `0 <= rank < W`. It reads the factory variable only as `os.environ.get("XDITTEST_RUNNER_FACTORY")`. On
         an error of these checks it prints the reason to stderr and returns 1, and it creates no rank log
         (sections 2.2.4, 2.2.6.2 and 2.6.1.1). The location of E13.6 gives the exception types of
         `RankInput.from_json()` that `main()` handles in this way.
      2. It creates its rank log with the writer of Step 15, with the constructor of the answer to Q15.1. On an
         error of the creation it prints the reason to stderr and returns 1, and it writes nothing into the file
         (section 2.5.1). Then it writes `started=true world_size=<W>`, with W equal to `int(LOCAL_WORLD_SIZE)`
         (section 2.6.1.2; RL30).
      3. If the variable is present in `os.environ`, also with the value `""`, it writes `runner_factory=<value>`,
         and the rank with `int(LOCAL_RANK) == 0` prints a warning to stderr (sections 2.2.6 and 2.6.1.3).
      4. It makes the extension-point object, `ExtensionPoints(rank_input)` in A, at the place and with the handling
         of errors that the location of E23.3 gives. `InstanceB` comes with Step 34.
      5. phase=initialization: `start_phase("initialization")`; `points.process_setup()` as the first step; directly
         after it, the rank enters `torch.inference_mode()`, and the block stays until the rank ends; the setup of
         logging through `xdit_runner.py`, with the custom-factory path when the value of item 6.2.1 is not `None`,
         through the function and the parameter of the answer to Q21.1; `load_factory(spec)` (sections 2.6.1.4 and
         3.1).
      6. It writes `flags=<the runner flags>` and then calls `parse_flags()` (sections 3.2.1 and 3.2.2). A
         `SystemExit` of argparse leaves `main()` (section 3.2.3).
      7. The place of the pre-build support check (section 3.2.4). `main()` has here a list of reasons that is empty
         in this step. If the list is not empty, `main()` writes the instance-level record `status=UNSUPPORTED
         reason=<reasons>`, with the reasons joined by `; `, and returns 1 without a call of `build_runner()`
         (section 3.4.4).
      8. `build_runner(namespace, factory)` (section 3.3.1).
      9. The place of the post-build support check (section 3.4.2), with the same list, record and return code as
         item 6.2.7.
      10. phase=loading: `start_phase("loading")`; `input_args = load_model(...)`; then the check that
          `torch.distributed.is_initialized()` is true, that `torch.distributed.get_rank()` is equal to
          `int(LOCAL_RANK)` and that `torch.distributed.get_world_size()` is equal to W, with a `RuntimeError`
          otherwise (with these four values for a mismatch); then `device.configure_mode()`; then
          `points.after_load(runner)` (sections 4.2-4.4).
      11. phase=run: `start_phase("run")`; `run_phase()`; then `torch.distributed.barrier()` on the default process
          group, while the rank is still in phase=run (instance_a.md sections 5 and 6).
      12. phase=after_run: `start_phase("after_run")`; `after_run_phase()`; then `torch.distributed.barrier()`, while
          the rank is still in phase=after_run (sections 6 and 6.1.8).
      13. phase=replay: `start_phase("replay")`; `replay_phase(lists, capture, tracker, points, writer, instance,
          config_dir, rank)`; then `torch.distributed.barrier()`, while the rank is still in phase=replay (sections 7
          and 8.1).
      14. phase=cleanup: `start_phase("cleanup")`; `runner.cleanup()`; the record `finished=true`; return 0
          (sections 8.2 and 8.3).
   3. If the location of E23.1 adds an extension point, `main()` calls it at the place that the location gives.
   4. The three barriers of items 6.2.11-6.2.13 run outside `model_execution_context()` (instance_a.md sections 6 and
      8.1.3). For each of the three, this also follows from instance_a.md section 2.4.1: the context is entered only
      around `runner.run(input_args)` and around `target(*args, **kwargs)`.
   5. **Top level** (instance_a.md sections 2.7.1 and 2.7.2). The file runs `main()` only inside `if __name__ ==
      "__main__":`. The block calls `end_rank(code, writer)` with the return code of `main()`. It catches each
      `BaseException` that leaves `main()`, also `SystemExit` and `KeyboardInterrupt`, and calls
      `end_with_exception(exc, writer)`. The block gets the writer as the location of E23.3 says.
   6. **Exit codes** (instance_a.md section 2.7.3). The exit code is 0 only after `finished=true`. The returns of
      items 6.2.1, 6.2.2, 6.2.7 and 6.2.9 write no record `exception=`.
   7. `main()` has no check of the instance besides the selection of the class of the extension-point object
      (instance_a.md section 2.4.1), and it has no check of N of its own (instance_a.md section 3.3.3).
   8. This step does not implement: the calls `pre_build_support_facts()`, `pre_build_unsupported_reasons()`,
      `points.pre_build_support_reasons()`, `support_facts()`, `unsupported_reasons()` and `points.support_reasons()`,
      and the parse of `expected_flags` (Step 43, which fills the lists of items 6.2.7 and 6.2.9 and tests the
      UNSUPPORTED record); `InstanceB` (Step 34); the tests with several ranks (Step 30) and with a runner that fails
      (Steps 47 and 48).
   9. State until Step 43. The lists of items 6.2.7 and 6.2.9 are always empty. Thus a rank writes no instance-level
      record `status=UNSUPPORTED`, and it does not use the fields `expected_flags` and `expected_fields` of the rank
      input. A configuration with a condition of instance_a.md section 3.4.1.2, or with a mismatch of the expected
      settings (instance_a.md section 3.4.3), is not rejected: the rank goes on with `build_runner()` and the phases,
      and it reaches `finished=true` or ends with an exception.
   10. State until Step 34. `main()` makes only the object of A (item 6.2.4). For a rank input with the field
       `instance` equal to `"B"` (instance_a.md section 2.2.3), `main()` raises `NotImplementedError` at the place of
       the creation of the extension-point object, so the rank ends through the top level of item 6.5 with exit code
       1 and never runs B with the behavior of A. No source defines this state; it is an implementation choice of
       this step. Step 34 puts the creation of `InstanceB(rank_input)` in the place of this line. No test of this
       step starts a rank with a rank input of B.
7. **Estimated production code lines.** About 125. The order of `main()` is one procedure, so the step stays in one
   piece.
8. **Required tests.** The tests start one rank as a subprocess `python -m harness.instance_rank <rank input>`, with
   instance A, W equal to 1, the fake runner of Step 22 in `XDITTEST_RUNNER_FACTORY`, and the environment of
   instance_a.md section 2.2.5 as the location of E17.8 says. The rank imports `harness` and the module of the fake
   runner as the location of E01.1 says. They run on CPU. The marker of the tests that start `gloo` ranks follows the
   location of E01.2 (E01.2.1.6 in Step 01).
   1. In a fresh interpreter, `import harness.instance_rank` leaves `sys.modules` without `torch`, without `xfuser` and
      without their submodules, and does not run `main()` ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 17).
   2. Errors before the rank log: a wrong number of arguments; a rank input that `RankInput.from_json()` rejects;
      `LOCAL_RANK` and `LOCAL_WORLD_SIZE` that are absent, not canonical (`01`, `+1`, `1.0`) or out of range. Each
      gives exit code 1, a reason on stderr, and no rank log.
   3. A rank log that exists before the start: exit code 1, a reason on stderr, and the file is unchanged
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12).
   4. The best case: exit code 0; the first record is `started=true world_size=1`; `runner_factory=<value>` follows it;
      the six `phase=` records are in order; `flags=` is in phase=initialization; the last record is `finished=true`;
      the log has no record `exception=` ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12).
      Rank 0 prints the warning to stderr.
   5. `XDITTEST_RUNNER_FACTORY=""`: the records `runner_factory=""` and `exception=`, and exit code 1 (instance_a.md
      section 2.2.6).
   6. `--help` in the runner flags: the record `exception=` with `SystemExit`, and exit code 1. A flag that the parser
      rejects: the same, and `flags=` is in the rank log before it ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 12; instance_a.md sections 2.7.3.2 and 3.2).
   7. Not in this step: an exception in each phase, a runner that does not initialize `torch.distributed` or initializes
      it with other rank numbers or another world size, and the UNSUPPORTED ends ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 12; Steps 43 and 48).
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_instance_rank.py`.
   2. Checklist:
      1. The import test runs in a fresh interpreter.
      2. The order of `main()` agrees with instance_a.md section 2.6.1, and each barrier is in the phase that
         instance_a.md sections 6 and 8.1 give.
      3. Each end of the rank goes through `end_rank()` or `end_with_exception()`.
      4. The writer reaches the `__main__` block as the location of E23.3 says, without hidden global state.
      5. Step 43 can add the support checks at items 6.2.7 and 6.2.9 without a change of another line of `main()`.
      6. A rank input of B does not run with the object of A (item 6.10).

## Step 29: torchrun command builder and milestone driver

1. **Type and goal.** `code`. Implement the pure builder of the torchrun command of an instance (the argument list,
   the `$` escape of the rank input, and the printed command), and the milestone driver: a script that builds the rank
   input of A for one configuration and starts torchrun directly, with a plain timeout.
2. **Prerequisites.** Steps 01 (E01.1, E01.4), 05 (`ci_shared.py`), 08 (the merged xDiT settings and the forced
   settings of layer 2), 13 (E13.6: the text form of `to_json()`), 14 (`RankInput`) and 23 (gate: E23.6,
   Q29.1-Q29.8). The code of this step does not import `instance_rank.py`; a run of the driver needs Step 28.
3. **Target files.**
   1. `xDiT/tests/component/harness/torchrun_command.py` (suggested).
   2. `<milestone driver location>/<driver file>` (suggested; location and name from Step 01, E01.4).
   3. `<harness tests>/test_torchrun_command.py` (suggested; location from Step 01).
   4. `<harness tests>/test_milestone_driver.py` (suggested; location from Step 01; its content follows the answer to
      Q29.8).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, TD50, TD90, RL10).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.1.1, 2.2 and 7.4.5;
      [test_definition.md](../test_definition.md) sections 2.1, 3.1.5.5, 3.1.6 and 3.2; [index.md](../index.md)
      section 2.2.3; the location of E23.6 in the table of Step 23; the locations of E01.1 and E01.4 in the table of
      Step 01; the location of E13.6 in the table of Step 13.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 9.4, 9.7, 11, 12, 16 and 21;
      `xdit_changes.md`: 6); [ci_refactoring.md](../future_work/ci_refactoring.md) sections 1.3, 1.4, 2.4 and 2.5.
   4. Facts: [torchrun-macros-substitute.md](../_facts/torchrun-macros-substitute.md).
   5. Design basis: [processes.md](../processes.md) sections 1.4 and 1.5 (torchrun with the options of the xDiT CLI
      and a module of the harness in place of `xfuser.runner`). The module name `harness.worker` of its section 1.5
      conflicts with instance_a.md section 2.1.1, which applies: the module is `harness.instance_rank`.
5. **Answers to single-step questions.**
   1. Q29.1: not answered (asked in Step 23).
   2. Q29.2: not answered (asked in Step 23).
   3. Q29.3: not answered (asked in Step 23).
   4. Q29.4: not answered (asked in Step 23).
   5. Q29.5: not answered (asked in Step 23).
   6. Q29.6: not answered (asked in Step 23).
   7. Q29.7: not answered (asked in Step 23).
   8. Q29.8: not answered (asked in Step 23).
6. **Scope and key invariants.**
   1. **The command.** The builder has the interface of the location of E23.6 and returns `[sys.executable, "-m",
      "torch.distributed.run", "--nproc_per_node=<value>", "--nnodes=<value>", "--node_rank=<value>",
      "--master_addr=<value>", "--master_port=<value>", "-m", "harness.instance_rank", <the escaped rank input>]`
      ([spec_update.md](../../spec_update.md) `processes.md`: 11). The five options have the order and the form of
      [cli.py:206-210](../../../../xfuser/cli.py#L206-L210) ([spec_update.md](../../spec_update.md)
      `processes.md`: 9.7).
   2. **The escape.** The last argument is the text of `RankInput.to_json()` with each `$` replaced by `$$`.
      `RankInput.to_json()` itself stays unescaped (instance_a.md section 2.2.2; [spec_update.md](../../spec_update.md)
      `processes.md`: 12). Reason: torchrun runs `string.Template.safe_substitute()` on each argument of a rank (the
      fact file of item 4.4).
   3. **The printed command.** A function gives the text of the command in the form of the location of E23.6
      ([spec_update.md](../../spec_update.md) `processes.md`: 11, "The launcher prints the command").
   4. **Pure code.** The builder reads no environment variable and no file, and it starts no process. Its module
      imports no torch. Reason: the command needs no function of torch, because torchrun runs as a subprocess. No
      source requires a launcher without torch: instance_a.md section 7.4.5 says only that the launcher can use
      `weights_only_env.py` without an import of torch. A builder without torch keeps this possible for the code
      that builds the command.
   5. **Source of the options.** A comment at the lines of item 6.1 names the command of `main()` of
      [cli.py:202-213](../../../../xfuser/cli.py#L202-L213) as the source of the form of the five options
      ([spec_update.md](../../spec_update.md) `processes.md`: 9.7 and 11). Reason: the two commands must stay equal when
      `cli.py` changes, and a reader finds the counterpart only through this comment. The command has no counterpart in
      [run.py](../../../../../.ci/run.py), so it gets no mark "Shared with CI"
      ([ci_refactoring.md](../future_work/ci_refactoring.md) section 2 lists the shared code). The copy mark of
      [spec_update.md](../../spec_update.md) (`processes.md`: 9.4) is for the order of the steps of `main()`
      ([cli.py:181-197](../../../../xfuser/cli.py#L181-L197)), which Step 55 holds.
   6. **The driver.** The driver builds one `RankInput` for instance A of one configuration, builds the command with the
      builder, prints it, and starts it as a subprocess with a plain timeout. It uses no launcher and no pytest. Reason:
      Step 31 runs before the launcher exists, so no launcher enforces the deadlines ([plan.md](../plan.md) section
      3.5.2). The driver makes the package `harness` importable in the ranks, from the working directory or from
      `PYTHONPATH`, as the location of E01.1 says ([spec_update.md](../../spec_update.md) `processes.md`: 11).
   7. **The settings and the flags of the driver.** The driver gets the entry, the merged xDiT settings and the
      forced settings of TD90 from the code of Steps 05 and 08, and the flags, `expected_flags` and `expected_fields`
      from the flag builder of `harness/ci_shared.py` and from Step 08 (test_definition.md sections 3.1.6 and 3.2;
      instance_a.md section 2.2.3). The driver holds no second copy of code of
      [run.py](../../../../../.ci/run.py): the duplicates of CI stay in `harness/ci_shared.py`, which is shared with
      CI and is a subject of the CI refactoring (ci_refactoring.md sections 1.3 and 1.4).
   8. **The other parts of the driver** follow the answers to Q29.1-Q29.8: its start and its command line, the source
      of N, of the torchrun options and of the runner flags, the configuration directory, the timeout and the stop of
      the processes, the environment, the output and the exit code, and its tests.
   9. If an answer puts the order of the steps of `main()` of `xfuser/cli.py` into the driver, a comment marks these
      lines as a copy ([spec_update.md](../../spec_update.md) `processes.md`: 9.4). If an answer needs code of `run.py`
      that `harness/ci_shared.py` does not have, the code goes into `harness/ci_shared.py` with the mark of
      ci_refactoring.md section 1.3, and it gives the same result as its counterpart in `run.py` (ci_refactoring.md
      section 1.5).
   10. This step does not implement: the launcher steps of HL120 (the parse with `_launcher_parser()`, the extraction
       of the torchrun options, the check of a shortened option, the computation of N, and the checks of N, `--nnodes`
       and `--node_rank`), the checks of the environment, the check for rank logs that exist, the environment of
       TD130, and the check of the size of the escaped rank input against `MAX_ARG_STRLEN` (all Step 55); the
       deadlines and the processing of the rank logs (Steps 56-58); the rank input of B (Stage 2).
7. **Estimated production code lines.** About 120: about 30 for the builder, and about 90 for the driver (this part
   depends on the answers to Q29.2-Q29.7).
8. **Required tests.**
   1. The command: for given torchrun options and a given rank input, the result is exactly the list of item 6.1.
   2. The escape: a rank input whose fields hold `$`, `$$`, `$local_rank` and `${local_rank}`. The last argument has
      each `$` doubled, `RankInput.to_json()` is unchanged, and `macros.substitute([argument], "3")` of
      `torch.distributed.elastic.utils.api` gives a text that `RankInput.from_json()` reads as the same rank input.
      The test with a real torchrun start is in Step 60.
   3. The printed command has the form of the location of E23.6.
   4. In a fresh interpreter, the import of the builder module leaves `sys.modules` without `torch`.
   5. The driver, without a start of torchrun: the rank input that it builds for the configuration of the answer to
      Q29.2 has the instance `"A"`, the cases, the flags with the forced settings of TD90, `expected_flags` and
      `expected_fields`.
   6. The driver with a stand-in command that does not end: the timeout path does what the answer to Q29.5 says, and
      no process of the stand-in stays.
   7. The tests that the answer to Q29.8 adds.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_torchrun_command.py
      <harness tests>/test_milestone_driver.py`.
   2. Checklist:
      1. The argument list agrees with [spec_update.md](../../spec_update.md) (`processes.md`: 11) and with
         `cli.py:206-210`.
      2. Only the argument of the command is escaped.
      3. The comment of item 6.5 is present, and the driver has no copy of code of `run.py`.
      4. The driver agrees with the answers in item 5.
      5. The builder module has no torch import and no side effect.

## Step 30: A on the fake runner: several ranks, best case

1. **Type and goal.** `test`. Run instance A with two ranks on the fake runner, with `gloo`, on CPU, through a direct
   start of torchrun, and examine the rank logs and the data files of the best case. This is the first test of the
   complete rank program across ranks.
2. **Prerequisites.** Steps 22 (the fake runner), 28 (the rank program), 29 (the command builder) and 23 (gate:
   E23.6). Gate entities of earlier gates: E01.1 and E01.2 (Step 01), E13.1-E13.4 (Step 13) and E17.8 (Step 17).
3. **Target files.**
   1. `<harness tests>/test_rank_program_a.py` (suggested; location from Step 01).
   2. `<harness tests>/torchrun_run.py` (suggested; location and import from Step 01, E01.2): the helper of item
      6.3. The name does not match `test_*.py`, so pytest does not collect the file.
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL20, HL120, HL140, IA20-IA40, RL10-RL130, HLS16, HLS17
      rows 1, 2, 5 and 6).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.1, 2.2.5, 2.2.6, 2.5.4, 2.6, 2.7.3, 2.8,
      5-8 and 10; [component_paths.md](../component_paths.md) section 5.6; the location of E23.6 in the table of Step
      23; the location of E17.8 in the table of Step 17; the locations of E13.1-E13.4 (the form of the records); the
      locations of E01.1 and E01.2 in the table of Step 01.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 2, 11, 12, 16, 23 and
      24.9).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. The test builds a `RankInput` for instance A with cases of the fake runner of Step 22, builds the command with the
      builder of Step 29 for two ranks, and starts it as a subprocess, with `XDITTEST_RUNNER_FACTORY` set to the fake
      runner and the rendezvous of the location of E17.8. The ranks import `harness` and the module of the fake runner
      as the location of E01.1 says. Two ranks is the number of [spec_update.md](../../spec_update.md)
      (`harness_tests.md (new file)`: 23 and 24). HL20 permits the fake runner for the tests of the harness.
   2. The run uses no launcher and no pytest session inside the test. The fake runner initializes `gloo`, so each rank
      runs in CPU mode (instance_a.md sections 2.2.6.1.3 and 2.8.1; HL140). The marker of a test that starts `gloo`
      ranks follows the location of E01.2 (E01.2.1.6 in Step 01).
   3. A helper starts torchrun with a time limit. When the limit ends, the helper kills the processes of torchrun
      and the ranks, and the test fails. Reason: a hang of a rank must not block the test session, and no launcher
      enforces deadlines in this test. The tests of Steps 40, 47, 48 and 49 use the same helper.
   4. The test reads the rank logs with a function of its own that decodes the lines as JSON, because the reader of
      the rank logs comes with Step 37. The function is test code only, in the test file of this step: no harness
      module and no test of another step uses it. [plan.md](../plan.md) section 2.5 limits the rule of the one
      rank-log model to the harness modules, so the function is permitted. The tests of Steps 40 and 48 read the rank
      logs with the reader of Step 37.
   5. Best case only. This step does not test: failures and different replay lists (Step 48); crashes and hangs
      (Step 59); instance B (Steps 40 and 49); the launcher (Steps 59 and 60); the `$` round trip through torchrun
      (Step 60).
7. **Estimated production code lines.** 0 (test code only).
8. **Required tests.** One run, with these checks for each rank r of 0 and 1 and for each case of the rank input:
   1. The exit code of torchrun is 0 (instance_a.md section 2.7.3).
   2. The rank log `A_rank_<r>.jsonl` exists in `config_dir`; its first record is `started=true world_size=2`; the
      record `runner_factory=<value>` follows (RL10, RL30; instance_a.md section 2.6.2).
   3. The `phase=` records are initialization, loading, run, after_run, replay and cleanup, in this order; `flags=`
      is in phase=initialization; the records of phase=run have `duration_excluded`, and the other records do not
      (instance_a.md sections 2.1.2, 2.5.4.2 and 3.2.1).
   4. The CP85.6 records agree with the elements of the cases (component_paths.md section 5.6).
   5. Each call has ABOUT_TO_START and DUMPED with the same `files=`, then PRE_FIDELITY and FIDELITY_PASSED. Each
      sequence of the statuses of a call is permitted by HLS17.
   6. Both ranks have the same call identifiers in the same order in their fidelity checks (instance_a.md section
      6.2.5.1). No rank log has CASE_CALLS_MISMATCH, NOT_REACHED, UNRESOLVABLE_PATH or UNSUPPORTED.
   7. No rank log has PRE_REPLAY, CALL_A_NOT_APPROPRIATE or CALL_A_NOT_FOUND ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 24.9; instance_a.md section 10.1).
   8. The last record is `finished=true`, and no rank log has a record `exception=`
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12).
   9. The data files of the field `files=` of each DUMPED record exist after the run: A deletes no data file
      (instance_a.md section 7.2.2.2; RL120).
   10. After the test, no process of the run stays.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_rank_program_a.py`.
   2. Checklist:
      1. The run starts real torchrun with the command of Step 29 and two ranks.
      2. The checks cover both ranks and all cases of the rank input.
      3. The test runs on CPU and makes no CUDA call.
      4. The timeout path stops all processes of the run.

## Step 31: Milestone M1: A on Wan2.2

1. **Type and goal.** `milestone`. Run instance A of the real harness code on the real model, and show that each rank
   dumps the calls, reads them back, replays them, and ends correctly. [index.md](../index.md) section 2.1.1 gives the
   reason: version 1 must validate its risky assumptions first.
2. **Prerequisites.** Steps 28, 29 and 30, and Step 23 (gate: Q31.1-Q31.5). Gate entity of an earlier gate: E01.4
   (Step 01; the directory of the data of the milestones). The facts of Step 03 describe a run of this configuration
   without harness code.
3. **What runs.**
   1. The harness code of Steps 14-29, with the configuration `wan2_2.default.gfx950` of
      [test_definition.md](../test_definition.md) section 2.1, with the override `num_inference_steps: 5`, on 8 GPUs.
      The entry has `ulysses_degree` 8 (index.md section 2.2.3).
   2. The milestone driver of Step 29 starts torchrun directly. The run uses no launcher and no pytest.
   3. `XDITTEST_RUNNER_FACTORY` is absent from the environment, so the factory is `xfuser.runner:xFuserModelRunner`
      ([instance_a.md](../instance_a.md) section 2.2.6).
   4. Instance A only. The cases and the timeout come from the answers to Q31.1 and Q31.3. The data directory is
      at the location of E01.4, and the answer to Q31.2 says if the configuration directory stays for Step 41.
   5. Not in the run. The code of Steps 14-29 does not have these parts, so the run does not show them:
      1. the support checks and the check of the expected settings (Step 43; Step 28.6.9): no rank writes
         an instance-level UNSUPPORTED;
      2. the handling of FD30.5 (Step 44; Step 19.6.5): a call whose inputs have views of one storage with
         different dtypes is UNSUPPORTED, and storages that overlap give no warning;
      3. the alignment warnings of FD30.4 (Step 44; Step 27.6.3.3);
      4. instance B, with the lists of A, the replays of the inputs of A, and the comparison of A with B (Stage 2;
         Step 41 is the milestone M2);
      5. the launcher: the steps of HL120, the checks of the environment, the deadlines of TD100, and the statuses
         that the launcher appends to the rank logs (Stage 4). The driver follows the answers to Q29.3, Q29.5 and
         Q29.6 for these points;
      6. the pytest part: the test modules, the fixtures, the resolution of the statuses, the checks and the metrics
         (Stages 5-7).
4. **Permission and command rules.**
   1. The agent asks the user for permission for each run ([plan.md](../plan.md) section 3.5.1). The command is
      `/opt/brr/brr run --gpus 8 -- <the command of the driver>`, with the command line of the answers to Q29.1 and
      Q29.2.
   2. The driver uses a plain timeout, because no launcher enforces the deadlines ([plan.md](../plan.md) section
      3.5.2).
   3. The agent does not change xDiT source code. If the run needs such a change, the agent stops and asks the user
      (HL90; [plan.md](../plan.md) section 3.5.4).
   4. Each edit of a fact file, of a plan file or of a specification file goes through the modification gate of the
      user.
5. **Success criteria.** With the answer to Q31.4 for the statuses that count:
   1. torchrun ends before the timeout. Its exit code is evidence and not a criterion: a nonzero exit code after
      `finished=true` in all rank logs is a normal end (TD120.3; [instance_a.md](../instance_a.md) section 8.5).
   2. Each of the 8 rank logs `A_rank_<r>.jsonl` has `started=true world_size=8`, the six `phase=` records, and
      `finished=true` as its last record.
   3. Each rank has DUMPED records for the calls of the cases, and the data files of these records exist.
   4. Each rank has PRE_FIDELITY and a status of the fidelity check for each call of its final replay list.
6. **What to record and where.**
   1. The agent records the results that other sessions can use in the facts database
      [_facts/](../_facts/), as its `_rules.md` says ([plan.md](../plan.md) section 3.5.3). The answer to Q31.5
      gives the list of the results.
   2. The agent tells the user the result of the run with the evidence: the command, the exit code, and the records
      of the rank logs that show each criterion of item 5.
7. **What to do on failure.**
   1. The agent stops. It shows the user the evidence: the exit code, the output of the run, and the last records of
      each rank log.
   2. If the cause needs a change of xDiT source code: item 4.3 applies, and Step 51 owns the change.
   3. If the cause contradicts a statement of the specification or an answer of a gate step: this is a change of an
      earlier decision. The agent tells the user the problem and a suggestion, with all effects on the requirements,
      the specification, the plan and the code ([plan.md](../plan.md) section 3.4.2).
   4. If the cause is a defect of the code of an earlier step: the agent tells the user the defect and a correction,
      and it corrects the code only with the approval of the user. Then the run repeats, with a permission of its own.
   5. The milestone is not passed until one run meets all criteria of item 5.
8. **Answers to single-step questions.**
   1. Q31.1: not answered (asked in Step 23).
   2. Q31.2: not answered (asked in Step 23).
   3. Q31.3: not answered (asked in Step 23).
   4. Q31.4: not answered (asked in Step 23).
   5. Q31.5: not answered (asked in Step 23).
