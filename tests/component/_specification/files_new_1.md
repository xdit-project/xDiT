# JSON text, rank-log records and data files of the harness

See [files_new.md](files_new.md)

## 1. JSON text of the harness

1. **Scope.** This section applies to each JSON text that the harness owns: the records of the rank logs, the rank input ([instance_a_2_2.md](instance_a_2_2.md): 2.2.2), the input of the launcher, the list of case identifiers that rank 0 prints ([instance_a_5_1.md](instance_a_5_1.md): 5.1.3) and the metrics file ([requirements_TM.md](requirements_TM.md): TM60). It does not apply to a JSON text that is a value of a runner flag, because the code that builds the flags is shared with CI ([test_definition_3_1.md](test_definition_3_1.md): 3.1.6).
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
