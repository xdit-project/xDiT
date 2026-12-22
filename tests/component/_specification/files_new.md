# JSON text and rank-log records of the harness

This document defines the JSON text that the harness writes and reads, and the records of the rank logs. Where it differs from [files.md](files.md), this document applies.

## 1. JSON text of the harness

1. **Scope.** This section applies to each JSON text that the harness owns: the records of the rank logs, the rank input ([instance_a_2_2.md](instance_a_2_2.md): 2.2.2), the input of the launcher and the metrics file ([requirements_TM.md](requirements_TM.md): TM60). It does not apply to a JSON text that is a value of a runner flag, because the code that builds the flags is shared with CI ([test_definition_3_1.md](test_definition_3_1.md): 3.1.6).
2. **One module.** `harness/json_codec.py` ([instance_a_2_3.md](instance_a_2_3.md): 2.3) holds the encoder `encode_json(value) -> str` and the decoder `decode_json(text) -> object` of this section, and the functions `encode_float()` and `decode_float()` of [requirements_HL.md](requirements_HL.md): HL160 for the float strings of item: 1.6.
3. **Text form.** The harness writes strict JSON (`allow_nan=False`, HL160) with `ensure_ascii=True`, for each JSON text of item: 1.1. The encoder has no parameter for it. Each file with JSON text has the encoding `utf-8`; an open in text mode gives `encoding="utf-8"`.
   1. Reason: a command-line argument, an environment variable or a path that is not valid UTF-8 gives a `str` with lone surrogates, and such a `str` can get into the text of an exception. With `ensure_ascii=False`, the write of this text to a UTF-8 file raises ([json-surrogate-writes.md](_facts/json-surrogate-writes.md): fact 2). The rank would then end without the record that explains the error ([instance_a_2_5.md](instance_a_2_5.md): 2.5.6).
   2. Consequence: a search with `grep` for text with characters other than ASCII, for example in a case identifier, finds nothing in a rank log. A JSON tool such as `jq` shows the decoded text.
4. **Encoder.** The encoder of the rank-log records and of the rank input accepts only the values that instance_a_2_5.md: 2.5.6 permits.
   1. A value of another type, and a `dict` key that is not an exact `str`, raise `TypeError`.
   2. A non-finite `float` and a container that contains itself raise `ValueError`. A container that appears several times without a cycle is valid.
   3. This is the same division as for the xDiT settings (test_definition_3_1.md: 3.1.4.3).
   4. The limits of Python also apply: a value whose nesting is too deep raises `RecursionError`, and an `int` with too many digits raises `ValueError` ([json-depth-limits.md](_facts/json-depth-limits.md): facts 3-4).
5. **Decoder.** One strict decoder serves each read of a JSON text of item: 1.1. It raises `ValueError` for:
   1. a text that is not valid JSON;
   2. the literals `NaN`, `Infinity` and `-Infinity`;
   3. a number with a fraction or an exponent that is too large for a `float`, for example `1e999`;
   4. an object, at any level, that has one key two times;
   5. a text whose nesting is too deep for the decoder of Python.

   Reason: `json.loads()` accepts the texts of item: 1.5.2-1.5.4 without an error, and it raises `RecursionError` for item: 1.5.5 ([json-loads-not-strict.md](_facts/json-loads-not-strict.md): facts 1-3, 5). The harness never writes such a text, so it shows a defect or a damaged file. The decoder does not check the type of the root value. The caller checks it.
6. **Float strings.** The strings `"NaN"`, `"Infinity"` and `"-Infinity"` stand for non-finite floats only in the float-typed metric value fields of the metrics file (HL160, TM70). The encoder and the decoder of this section do not convert them. In each other field, such a string is a normal string value, for example in `case`, `call`, `flags` and `runner_factory`.

## 2. Records of the rank logs

1. **Writers.** This section applies to each record of a rank log: the records of the rank ([requirements_RL.md](requirements_RL.md): RL10), the records that the launcher appends (RL10, [requirements_TD.md](requirements_TD.md): TD120), and the pass record that the pytest part appends ([requirements_PI.md](requirements_PI.md): PI30).
2. **General rule.** Each record is one line: one JSON object in the text form of item: 1.3, and then `\n`. The key of a field is its name in the notation `name=value` ([index.md](index.md): 5.3), and the value has the JSON type of item: 2.5. The order of the keys has no meaning.
3. **Absent fields.** A field that does not apply to a record is absent. It is never `null`. An empty value that applies stays, for example `runner_factory=""` (instance_a_2_2.md: 2.2.6) and an empty list `flags`. The code that makes the record follows this rule; the writer of the rank does not check it.
4. **`warnings=`.** Only a status record of a call can have the field, and only if the call has at least one warning that no earlier record has ([requirements_FD.md](requirements_FD.md): FD30.6). Otherwise the key is absent, not an empty list. The records that the launcher and the pytest part append never have it. A reader treats an absent key as a list without items.
5. **Fields.**

   | Key | JSON type and value | Records |
   |---|---|---|
   | `timestamp` | string, `YYYY-MM-DDThh:mm:ssZ` in UTC | Each record (RL10). |
   | `duration_excluded` | number, a finite `float` | Each record of the rank in phase=run, also `phase=run` and `exception=` (RL70, instance_a_2_5.md: 2.5.4). Never in a record of the launcher or of the pytest part. |
   | `started` | boolean | `true` in the first record of the rank (RL30). `false` in the record that the launcher appends to a rank log without `started=true` (RL10). |
   | `world_size` | number, an integer | The records with `started`. |
   | `runner_factory` | string, can be empty | `runner_factory=<value>` ([instance_a_2_6.md](instance_a_2_6.md): 2.6.2). |
   | `phase` | string, one of the six phase names of instance_a_2_5.md: 2.5.2 | The start of each phase (RL20). |
   | `flags` | array of strings | `flags=<list of str>` ([instance_a_3_2.md](instance_a_3_2.md): 3.2.1). |
   | `finished` | boolean, always `true` | The last record of the rank (RL130). |
   | `exception` | string, `<type>: <message>`, or only `<type>` if `str()` of the exception raises | An exception ends the rank ([instance_a_2_7.md](instance_a_2_7.md): 2.7.2.1). |
   | `traceback` | string, the formatted traceback | The records of item: 2.7. |
   | `status` | string, a status name of [requirements_HLS.md](requirements_HLS.md): HLS15 | Each status record (HLS30). |
   | `reason` | string | The status records of item: 2.6. |
   | `case` | string, the case identifier | Each status record of a case or of a call (HLS30), and the pass record. |
   | `call` | string, the call identifier | Each status record of a call (HLS30). |
   | `files` | array of two arrays of strings: the basenames of the inputs file, and the basenames of the outputs file, with one basename each | ABOUT_TO_START and DUMPED ([instance_a_5_2.md](instance_a_5_2.md): 5.2.3.2, 5.2.4.4). |
   | `file` | string, one basename | PRE_REPLAY and REPLAYED ([instance_a_7_2.md](instance_a_7_2.md): 7.2.1, 7.2.7). |
   | `warnings` | array of strings with at least one item | See item: 2.4. |
   | `call_rule`, `mechanism`, `element` | string | The interception records ([component_paths_5.md](component_paths_5.md): 5.6.1). |
   | `cases` | array of strings, the case identifiers | The interception records. They have no key `case` (HLS30). |
   | `pass` | boolean, always `true` | The record `case=<case_id> pass=true` (PI30). |

   Reason for booleans: a string `"false"` is true in a Python condition.
6. **Statuses with `reason=`:**
   1. UNSUPPORTED of the instance, of a case and of a call;
   2. CRASHED and HANGED of the instance (TD120.2.1);
   3. UNRESOLVABLE_PATH, CALL_EXCEPTION, FIDELITY_FAILED and CALL_A_NOT_APPROPRIATE;
   4. the failure statuses of [instance_a_7_3.md](instance_a_7_3.md): 7.3.1;
   5. CASE_CALLS_MISMATCH, only in the record of the current call of the rank ([instance_a_6_3.md](instance_a_6_3.md): 6.3.1-6.3.2).

   The records of the other statuses, and CRASHED and HANGED of a call (TD120.2.2), have no `reason=`.
7. **Records with `traceback=`:**
   1. `exception=`, except when the format of the traceback fails (instance_a_2_7.md: 2.7.2.1);
   2. CALL_EXCEPTION ([instance_a_5_5.md](instance_a_5_5.md): 5.5.3);
   3. UNSUPPORTED of a call, only for an exception that is not a problem of the data (instance_a_5_5.md: 5.5.2);
   4. the failure statuses of instance_a_7_3.md: 7.3.1 (instance_a_7_3.md: 7.3.2).
