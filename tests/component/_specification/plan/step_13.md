# Step 13: Specification gate: rank-log record format and `RankInput` JSON form

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `gate`. The step contains no coding. It makes sure that the specification defines the format
   of the rank-log records and the JSON form of the rank input before Steps 14 and 15 write code for them. It also
   collects the answers to the single-step questions of Steps 14-16.
2. **Prerequisites.** None. The step can run before the code steps of Stage 0 are done ([plan_step_gate.md](../plan_step_gate.md): 3.3.6).
3. **Shared entities.**
   1. **E13.1: Record fields: keys and value types.**
      1. Undefined:
         1. No up-to-date file states the general rule (each line is one JSON object, and the key of a field is its
            name in the `name=value` notation) and holds one list of all record fields with the key and the JSON
            value type of each. [index.md](../index.md): 5.3 and [instance_a_2_6.md](../instance_a_2_6.md): 2.6.2 point to [files.md](../files.md) for the encoding and the names of the fields, and `files.md` has
            no definition of the rank-log records.
         2. (Empty.)
         3. The definitions of E13.1-E13.4 must cover each record of a rank log: the records that a rank writes,
            and the records that the append helper of Step 37 writes for the launcher
            (`started=false world_size=<N>`, [requirements_RL.md](../requirements_RL.md): RL10; the status records of [requirements_TD.md](../requirements_TD.md): TD120) and for the pytest part
            (`case=<case_id> pass=true`, [requirements_PI.md](../requirements_PI.md): PI30). E36.4 (Step 36) asks which function makes the line of a
            record that the helper appends.
      2. Fixed by the sources:
         1. A record is one line of strict JSON with its `\n`. The writer makes it from a `dict` of fields
            (`write(fields)`), and a reader gets the fields as `record.get("status")`, `record["call"]` and
            `record["case"]` ([instance_a_2_5.md](../instance_a_2_5.md): 2.5.2, [instance_a_6_4.md](../instance_a_6_4.md): 6.4.1.1).
         2. The value types that the writer accepts (instance_a_2_5.md: 2.5.6).
         3. `timestamp`: UTC, ISO 8601 `YYYY-MM-DDThh:mm:ss.nnnnnnnnnZ`, only in the records with `started`. `since_start`: a finite `float` in seconds, in each record (RL10;
            instance_a_2_5.md: 2.5.2).
         4. `duration_excluded`: a finite `float` in seconds, only in the records of phase=run, `0.0` in the record `phase=run`
            (RL70; instance_a_2_5.md: 2.5.4). `duration`: a finite `float` in seconds, only in the statuses that RL75 lists.
         5. `started` and `world_size` (RL30; RL10 for the record `started=false world_size=<N>` of the launcher; W
            is `int(LOCAL_WORLD_SIZE)`, instance_a_2_6.md: 2.6.1.2); `runner_factory`
            ([instance_a_2_2.md](../instance_a_2_2.md): 2.2.6.4); `phase` with one of six names (instance_a_2_5.md: 2.5.2); `flags`, a list of `str`, and
            `finished` (instance_a_2_6.md: 2.6.2).
         6. `status`, `reason`, `case` and `call` ([requirements_HLS.md](../requirements_HLS.md): HLS30, RL10). `case` and `call` are `str`
            (instance_a_6_4.md: 6.4.1.1). The reason of the instance-level UNSUPPORTED joins
            the reasons with `; ` ([instance_a_3_4.md](../instance_a_3_4.md): 3.4.4).
         7. `exception` with the text `<type>: <message>`, and `traceback` with the formatted traceback
            ([instance_a_2_7.md](../instance_a_2_7.md): 2.7.2.1).
         8. `files`: a list of two lists of basenames, the inputs file and the outputs file (RL60.1;
            [instance_a_5_2.md](../instance_a_5_2.md): 5.2.3.2). `file`: one basename ([instance_a_7_2.md](../instance_a_7_2.md): 7.2.1, 7.2.7).
         9. `call_rule`, `mechanism`, `element` and `cases` of the interception records
            ([component_paths_5.md](../component_paths_5.md): 5.6.1; [instance_a_5_1.md](../instance_a_5_1.md): 5.1.3).
         10. `pass` in the record `case=<case_id> pass=true` (PI30). E13.4 covers `warnings`.
      3. Candidate owning file (candidate; the user decides): instance_a_2_5.md: 2.5.2 for the
         keys `timestamp` and `since_start`; [files_new.md](../files_new.md) or instance_a_2_6.md: 2.6.2 for the general rule and the list.
      4. Used by: Steps 15, 25, 26, 27 and 28 (records that a rank writes), Step 30 (the form of the records in its
         tests), Step 37 (reader, record model, append helper), and Steps 57 and 72 (the records that they append). The
         entities E36.1, E36.2 and E36.4 (Step 36) build on this entity.
      5. User decisions: the keys of the time fields are `timestamp` and `since_start`, and instance_a_2_5.md: 2.5.2 states them.
   2. **E13.2: JSON type of `started`, `finished`, `pass` and `world_size`.**
      1. Undefined:
         1. `started`, `finished` and `pass`: the JSON values `true` and `false`, or the strings `"true"` and
            `"false"`.
         2. `world_size`: a JSON number, or a string.
      2. Fixed by the sources: only the `name=value` notation: `started=true world_size=<W>` (RL30),
         `started=false world_size=<N>` (RL10), `finished=true` (instance_a_2_6.md: 2.6.2)
         and `pass=true` (PI30). The writer accepts `bool` and `int` values (instance_a_2_5.md: 2.5.6). W is `int(LOCAL_WORLD_SIZE)` (instance_a_2_6.md: 2.6.1.2).
      3. Candidate owning file (candidate; the user decides): the file of E13.1.
      4. Used by: Step 28 (`started`, `finished`), Step 30 (the form of the records in its tests), Step 37 (record
         model), Step 57 (`started=false`), Step 72 (`pass`). The entity E36.4 (Step 36) builds on this entity.
      5. User decisions: none.
   3. **E13.3: `ensure_ascii`.**
      1. Undefined:
         1. `ensure_ascii=True` or `ensure_ascii=False` for the rank-log records, also for the records that the
            append helper of Step 37 writes.
         2. The same choice for the text of `RankInput.to_json()`, which goes into one command-line argument
            (instance_a_2_2.md: 2.2.2).
         3. Whether one value applies to every JSON text that the harness writes (also the launcher input of E52.1
            and the metrics file of E65.3). If not, the strict JSON helper of Step 14 needs a parameter for it.
      2. Fixed by the sources: the rank creates its rank log with `encoding="utf-8"`
         (instance_a_2_5.md: 2.5.1). These fields can hold characters other than ASCII:
         `case`, `call`, `element`, `cases`, `flags`, `exception`, `traceback`, `reason` and `runner_factory`.
      3. Candidate owning file (candidate; the user decides): the file of E13.1.
      4. Used by: Steps 14, 15 and 37, Step 30 (the form of the records in its tests), and through E52.1 and E65.3
         Steps 58 and 70. The entity E36.4 (Step 36) builds on this entity.
      5. User decisions: none.
   4. **E13.4: Form of `warnings=`.**
      1. Undefined:
         1. A status record of a call without warnings: no key `warnings`, or `"warnings": []`.
            instance_a_5_2.md: 5.2.3.2, 5.2.4, [instance_a_6_1.md](../instance_a_6_1.md): 6.1.9 and instance_a_7_2.md: 7.2.8 point to `files.md`
            for this form.
         2. The records that have no call (case-level and instance-level statuses, `phase=`, `exception=` and the
            other records of instance_a_2_6.md: 2.6.2): never a key `warnings`, or the form
            of a call status record without warnings.
         3. The records that the append helper of Step 37 writes, which come from a process without a list of
            warnings: the status records that the launcher appends (TD120), the record
            `started=false world_size=<N>` (RL10) and the record `case=<case_id> pass=true` (PI30). Do they have
            the form of a call status record without warnings, or never a key `warnings`?
      2. Fixed by the sources: `warnings` is a list of `str` on a status record of a call
         ([requirements_FD.md](../requirements_FD.md): FD30.6). The rank writes the list of the call into the
         next status record of the call and then empties the list (FD30.6). The record that ends a call of the
         capture or the procedure of a replay carries the warnings (instance_a_5_2.md: 5.2.4, instance_a_7_2.md: 7.2.8). PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE have the form of a record without
         warnings (instance_a_7_2.md: 7.2.8).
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
      2. Fixed by the sources: each write uses `allow_nan=False` ([requirements_HL.md](../requirements_HL.md): HL160). Rank logs and rank inputs have no
         float-string decoding (HL160; instance_a_2_2.md: 2.2.2, instance_a_2_5.md: 2.5.6). These are rules
         for the write; no source has a rule for the read.
      3. Candidate owning file (candidate; the user decides): instance_a_2_2.md: 2.2.2 for the
         rank input; the file of E13.1 for the rank logs.
      4. Used by: Step 14 (`RankInput.from_json()` and the helper), Step 37 (reader), through E52.1 Step 58, and Step 70
         only if the answer of Q70.1 (Step 65) adds a reader of the metrics file. The entity E36.1 (Step 36) builds on
         this entity.
      5. User decisions: none.
   6. **E13.6: `RankInput` JSON form.**
      1. Undefined:
         1. The text form of `to_json()` besides strict JSON: `ensure_ascii` (E13.3), the separators and the order
            of the keys. The launcher limits the length of the `$`-escaped text
            (instance_a_2_2.md: 2.2.2), and the code that starts torchrun prints the command
            ([processes_new.md](../processes_new.md): 2).
         2. The exception types that `from_json()`, `__post_init__()` and `to_json()` raise for a check that fails.
            `main()` of the rank (Step 28) turns each such error into a reason on stderr and the return value `1`
            (instance_a_2_2.md: 2.2.4), and the launcher gives the `RankInput` to
            `torchrun_command()`, which calls `to_json()` (processes_new.md: 1; [su_processes.md](../../su_processes.md): 12).
         3. The strictness of the decoding (E13.5).
      2. Fixed by the sources: one JSON object, strict JSON, one command-line argument, and no `$` escaping in
         `to_json()` (instance_a_2_2.md: 2.2.2); the fields and their types (instance_a_2_2.md: 2.2.3);
         the checks, and the method that runs each check (instance_a_2_2.md: 2.2.4); no `"reference"` key in A (instance_a_2_2.md: 2.2.3-2.2.4). The inner fields of `reference` are not a part of this entity: E32.3 (Step 32) covers them.
      3. Candidate owning file (candidate; the user decides): instance_a_2_2.md: 2.2, which owns
         the interface between the launcher and the rank (instance_a_2_2.md: 2.2.1).
      4. Used by: Steps 14, 28 and 29, and Step 55 (the pre-flight checks of the launcher). The entity E32.3 (Step 32)
         refers to this entity.
      5. User decisions: none.
4. **Single-step questions.**
   1. Step 14:
      1. **Q14.1.** Which exception type does the strict JSON helper raise for a value that it rejects (a type
         outside the permitted set, a `dict` key that is not an exact `str`, a non-finite `float`, a circular
         reference)? Evidence: instance_a_2_5.md: 2.5.6 lists the checks and handles "any
         `Exception`" of them in the same way. No source names a type.
   2. Step 15:
      1. **Q15.1.** Which parameters does the constructor of `RankLogWriter` have, and which members tell
         `end_rank()` that the writer is open and close it? Evidence: instance_a_2_5.md: 2.5.1 gives the call `open(path, "x", encoding="utf-8")` and the parts of `path` (`config_dir`,
         `rank_log_name(instance, rank)`), and instance_a_2_7.md: 2.7.1 says "closes `writer` if it is not `None` and open".
         No source gives a signature or a member name. Step 28 calls the constructor.
      2. **Q15.2.** What does `start_phase(name)` do for a name that is not one of the six phase names: does it
         raise to the caller (which type), or does it end the rank as instance_a_2_5.md: 2.5.6 says? Evidence:
         instance_a_2_5.md: 2.5.2 says only "validates `name`"; instance_a_2_5.md: 2.5.6 names
         "validation" among the errors that end the rank, in the text about the field values.
      3. **Q15.3.** What does `end_with_exception()` write when the format of the traceback raises: a record
         `exception=` without `traceback=`, a record with a replacement text, or no record? Evidence:
         instance_a_2_7.md: 2.7.2.1 requires independent `try ... except BaseException:`
         blocks and gives a fallback only for the message (`type(e).__name__` if `str(e)` raises).
   3. Step 16:
      1. **Q16.1.** Which exception type does `set_rng_states()` raise for a `states` value that does not match
         the configured mode? Evidence: [instance_a_2_8.md](../instance_a_2_8.md): 2.8.3.6 says "validates that
         `states` matches the configured mode" and names no exception. instance_a_2_8.md: 2.8.3 names `RuntimeError` only for
         a call before `configure_mode()`.
5. **Procedure** (plan_step_gate.md: 3.3.4).
   1. The agent that runs this step compares each entity of item: 3 with the sources. It does not ask again what
      the sub-items "Fixed by the sources" cite.
   2. It shows the user the exact list of what is not defined, and the questions of item: 4. Then it stops. It
      writes no code and no provisional answer.
   3. The user has the specification updated in a specification session, and answers the questions of item: 4.
   4. The agent checks each entity again. It writes the file and the section of each definition into the table of
      item: 6, and each answer into item 5 of the step that uses it. Each of these edits is a protected document
      modification that the user approves (plan.md: 3.2.8).
   5. A step is blocked only by the entities and the questions of this step that it uses
      (plan_step_gate.md: 3.3.5). Its prerequisites name them.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E13.1 Record fields: keys and value types | [files_new_2.md](../files_new_2.md): 2, and instance_a_2_5.md: 2.5.2 for the keys `timestamp` and `since_start` |
   | E13.2 JSON type of `started`, `finished`, `pass` and `world_size` | files_new_2.md: 2.5 |
   | E13.3 `ensure_ascii` | [files_new_1.md](../files_new_1.md): 1.3 |
   | E13.4 Form of `warnings=` | files_new_2.md: 2.4 |
   | E13.5 Strict decoding | files_new_1.md: 1.5 |
   | E13.6 `RankInput` JSON form | instance_a_2_2.md: 2.2.2-2.2.4, and files_new_1.md: 1.3-1.5 for the encoder and the decoder |

7. **Pass criteria.**
   1. Each entity of item: 3 has a location in the table of item: 6, and the text at that location answers each
      "Undefined" sub-item of the entity.
   2. Each question of item: 4 has its answer in [step_14.md](step_14.md): 5, [step_15.md](step_15.md): 5 or [step_16.md](step_16.md): 5.
