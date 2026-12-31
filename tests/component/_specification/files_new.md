# JSON text, rank-log records and data files of the harness

This document defines the JSON text that the harness writes and reads, the records of the rank logs, the names and the content of the data files of a call, the read of the rank logs and the append to them, and the record model of a rank log. Where it differs from [files.md](files.md), this document applies.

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

## 2. Records of the rank logs

1. **Writers.** This section applies to each record of a rank log: the records of the rank ([requirements_RL.md](requirements_RL.md): RL10), the records that the launcher appends (RL10, [requirements_TD.md](requirements_TD.md): TD120), and the pass record that the pytest part appends ([requirements_PI.md](requirements_PI.md): PI30).
2. **General rule.** Each record is one line: one JSON object in the text form of item: 1.3, and then `\n`. The key of a field is its name in the notation `name=value` ([index.md](index.md): 5.3), and the value has the JSON type of item: 2.5. The order of the keys has no meaning. A rank log can also have lines that are not records, because a process ended while it wrote them: item: 4.2.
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
   | `audit_issues` | string, the first text of `AuditIssues.combine()` ([instance_a_2_4.md](instance_a_2_4.md): 2.4.4.3) | The audit issues of B outside of the captured calls (instance_a_5_1.md: 5.1.4.1). The record has no `case`, no `call` and no `status`. |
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
7. **Records with `traceback=`,** except when the format of the traceback fails, also in its reduced form (instance_a_2_7.md: 2.7.2.1):
   1. `exception=`;
   2. CALL_EXCEPTION ([instance_a_5_5.md](instance_a_5_5.md): 5.5.3);
   3. UNSUPPORTED of a call, only for an exception that is not a problem of the data, or for a call that has only audit issues (instance_a_5_5.md: 5.5.2);
   4. the failure statuses of instance_a_7_3.md: 7.3.1 (instance_a_7_3.md: 7.3.2);
   5. `audit_issues=`.

## 3. Data files of a call

1. **Names.** A rank writes the data of a call (FD30) into the configuration directory `<xdit_data_dir>/<config_name>/` (FD20). The basename of a data file is `<instance>_<rank>_<call_part>_<content_id>` (TD75), for example `A_3_pipe@1.transformer@2_inputs.pt`. These are all content identifiers. `data_files.py` holds them as constants (instance_a_2_3.md: 2.3):

   | `<content_id>` | Constant | Content of the file | Writer |
   |---|---|---|---|
   | `inputs.pt` | `INPUTS_CONTENT_ID` | The inputs of the call (RL60.2). | A and B |
   | `outputs.pt` | `OUTPUTS_CONTENT_ID` | The outputs of the call in the capture (RL60.4). | A and B |
   | `replay.pt` | `REPLAY_CONTENT_ID` | The outputs of the replay of the inputs of A (RL100.4). | B only |

   1. Reason for `replay.pt`: a rank of B writes the outputs of the capture and the outputs of the replay for one call identifier. B deletes the files of the DUMPED record when the call settles (RL120), but the test still needs the outputs of the replay (TM10). Thus the two files need different names.
   2. `replay.pt` is not longer than `outputs.pt`. Thus the length check of the basename with `outputs.pt` (FD40, [instance_a_5_3.md](instance_a_5_3.md): 5.3.2.1) also covers the basename with `replay.pt` (instance_a_7_2.md: 7.2.1).
2. **Payloads.** One `torch.save()` call writes each file. Its root object is a `dict`.
   1. The inputs file has these keys:

      | Key | Type | Content |
      |---|---|---|
      | `args` | `tuple` | The positional arguments of the call, with the containers and the objects of the call (item: 3.3-3.4). |
      | `kwargs` | `dict` | The keyword arguments of the call, in the same way. |
      | `rng_states` | `RngStates` ([instance_a_2_8.md](instance_a_2_8.md): 2.8.3.1) | The random-number states before the call. |
      | `data_ptrs` | `dict[str, int]` | The data pointers of the input tensors in the run (FD30.4). It has one entry for each distinct tensor object. The key is the name of the first place of this object in the walk (instance_a_5_3.md: 5.3.7). |

   2. The outputs files (`outputs.pt` and `replay.pt`) have one form: the root `dict` maps each output name of TM40 to its leaf, in the order of the walk ([test_definition_5_2.md](test_definition_5_2.md): 5.2). Each tensor is a plain `torch.Tensor` on the CPU ([instance_a_5_4.md](instance_a_5_4.md): 5.4.2). A NumPy array or a PIL image of the output is in the file as the tensor of its conversion (test_definition_5_2.md: 5.2.2.1). Each other leaf keeps its exact type, for example `numpy.float64`.
      1. Reason for this form: the comparisons use only the names and the leaves (TM10, TM20, FD30.2). With the output object itself in the file, a read would import the class of each dataclass in it, and it would run `__post_init__()` of the diffusers outputs again ([outputs.py:123-128](../../../../external/diffusers/src/diffusers/utils/outputs.py#L123-L128)).
      2. Consequence: the file does not keep the containers. Thus no comparison sees their types ([instance_a_7_7.md](instance_a_7_7.md): 7.7.3).
3. **Leaves of the inputs** (FD30.3). Besides tensors, the inputs can contain only values of these types: `float`, `int`, `bool`, `str`, `None`, `torch.Generator` and `PIL.Image.Image`. The check uses `isinstance()`, so it also accepts subclasses, for example `numpy.float64`, which is a `float`, or `PIL.JpegImagePlugin.JpegImageFile`. instance_a_5_3.md: 5.3.2-5.3.3 and instance_a_5_4.md: 5.4.1 give the rules for the tensors.
   1. The walk does not look inside these values. The cast of [requirements_IB.md](requirements_IB.md): IB18 finds each tensor in the containers of item: 3.4, but not a tensor inside a value of these types, for example in the `info` dictionary of an image ([known_limitations.md](known_limitations.md): 3.6). This is a deviation from FD30.3 that HL70 permits.
   2. Reasons for the last two types: `scheduler.step()` can get a generator, and helpers such as `preprocess()` of a video processor get an image ([component-argument-types.md](_facts/component-argument-types.md): facts 3-4, 9). `torch.save()` keeps the state of a generator and the content of an image, also for a generator on a CUDA device ([cuda-save-load-cross-process.md](_facts/cuda-save-load-cross-process.md): facts 1-2). The read makes such a generator on the device index of the run. This is the device of the rank that reads, because rank r of A and rank r of B use the same device (instance_a_2_8.md: 2.8.3). known_limitations.md: 58-59 give the cases in which the replay differs from the call.
   3. Each other value makes the call UNSUPPORTED, for example a `torch.dtype`, a `torch.device`, a NumPy array, a `torch.Size`, an enum member that is not also a `str`, an `int` or a `float`, a function, or a configuration object that is not a dataclass instance. Reason: the traced calls of the configuration `wan2_2.default.gfx950` (index.md: 2.2.3) do not need such values (component-argument-types.md: consequence 2). Other components can get them, for example a NumPy array and a `torch.device` in `set_timesteps()` of a scheduler. known_limitations.md: 3.5 names the known arguments that this rule excludes. Also, the cast of B converts only tensors, so a `torch.dtype` argument would select the dtype of A in B.
4. **Containers of the inputs** (FD30.3). The inputs can contain these containers:
   1. a value whose exact type is `tuple`, `list`, `dict`, `collections.OrderedDict` or `collections.defaultdict`;
   2. a named tuple: an instance of `tuple` whose type has the attribute `_fields`;
   3. a dataclass instance that is not also an instance of `tuple`, `list`, `set`, `frozenset` or `collections.abc.Mapping`.
   4. Order of the checks. The walk (instance_a_5_3.md: 5.3.7) checks a value in this order: a tensor (`isinstance()` of `torch.Tensor`), a leaf of item: 3.3, a `tuple`, a `list` or a named tuple, a mapping, a dataclass instance. A value that matches none of them makes the call UNSUPPORTED.
   5. These values always make the call UNSUPPORTED, also without a tensor in them: a `set` or a `frozenset`, a `BaseOutput` of diffusers, an instance of a subclass of `tuple`, `list` or `dict` whose exact type is not in item: 3.4.1 and that is not a named tuple, a mapping with a key that is not a `str`, and a container that contains itself.
   6. Reason for the exact types: the harness must make a copy of each container with other tensors (instance_a_5_3.md: 5.3.5.3), and it has a rule for the copy of these types only.
   7. Reason for the rejected values: a `set` has no fixed order, so its items have no stable names, and a key that is not a `str` has no name in the syntax of TM40. Components return a `BaseOutput`, but no known component gets one as an argument (component-argument-types.md: fact 1).

## 4. Read and append of the rank logs

`harness/rank_log_reader.py` (instance_a_2_3.md: 2.3) is the only code that decodes a line of a rank log and the only code that appends records to a rank log after its rank ended. The launcher, the pytest part and `InstanceB` use it. It has these functions:

```python
def read_records(path: str | os.PathLike[str]) -> list[dict[str, object]]: ...
def append_records(path: str | os.PathLike[str], records: Sequence[dict[str, object]]) -> None: ...
```

1. **Read.** `read_records()` reads a whole rank log. It returns its records in file order, each as the `dict` of its JSON object. It skips the truncated lines (item: 4.2).
   1. It splits the file only at the byte `\n`, and decodes each line as `utf-8` and then with `decode_json()` (item: 1.5). A line that is not valid UTF-8 is handled as a text that is not valid JSON. A record is a JSON object whose `timestamp` has the format of item: 2.5. The function checks no other field: the code that uses a field checks it.
   2. An I/O error leaves the function as the `OSError` of Python, also the `FileNotFoundError` of a rank log that does not exist. A line that is neither a record nor a truncated line raises `ValueError` with the path, the line number and the reason. Such a line shows a defect or a damaged file.
   3. **No offset** (User's decision). No function continues a read at the place where an earlier read ended. The launcher reads each rank log completely each time that it polls (TD110). Reason: a poll needs the state of the rank log and not only its new records, so no state between two reads exists that can be wrong, and all callers use one function. A poll of 8 rank logs with 2750 records each needs about 0.2 s (calculated from the measured time of one log). [future_work/index_new.md](future_work/index_new.md): 9 describes the effect of much larger rank logs.
2. **Truncated lines** (User's decision). If a process ends while it writes a record, for example because of a kill, the last line of the rank log is incomplete.
   1. The last line of a file can be without `\n`. If `decode_json()` accepts the text of this line, only the `\n` is missing, and the reader handles the line as each other line: it is a record, or it raises `ValueError` (item: 4.1.2), for example for `null`. Otherwise it is a truncated line. This rule is exact, because a record is a JSON object and no incomplete part of a JSON object is valid JSON.
   2. `append_records()` ends such a last line before it writes its own records. If `decode_json()` accepts the text of the line, it writes only `\n`. Otherwise it writes the mark `[truncated]` and then `\n`. A line that ends with this mark is a truncated line. A record always ends with `}`, so it never ends with the mark.
   3. The two rules give each reader the same records, before and after an append. Reason why this is necessary: the launcher selects the statuses that it appends from the records that it reads. If the read did not count a DUMPED record without its `\n`, the launcher would append CRASHED to the call, and a later reader would see CRASHED after DUMPED, which HLS17.16 does not permit.
   4. No code reports a truncated line (User's decision). Reasons:
      1. While the instance runs, a truncated line at the end of the file is normal: the rank can be writing it, and the next read gives the complete record.
      2. After the instance ended, a rank log has a truncated line of its rank only if the rank was killed or a write of the rank failed. Such a rank did not write `finished=true`, so the instance did not end normally (TD120), and it is implicit that a record can be lost. The other records of the rank log count as they are.
      3. If pytest is killed while it appends a pass record, the rank log has either no pass record of the case or a complete one, possibly without its `\n` (item: 4.2.1). PI60.2.2 and PI30 use the pass records that the rank logs then have.
   5. Alternatives that are not used: a rule that depends on the position of the line, because the reader would need the order of the records of the launcher; a field in the next record, because it changes the format of the records; and a skip of each invalid line, because it hides damaged records.
3. **A rank log that does not exist.** `read_records()` raises. In the code of the harness, only `InstanceB` uses it directly. Tests that check the raw records use it too. Reason: each rank log of A that B needs exists when B runs, if A and B have the same N and the launcher of A finished its work on the rank logs, or if each rank of A completed in a run without the launcher ([instance_a_6_4.md](instance_a_6_4.md): 6.4.1.2). The launcher and the pytest part use the functions of item: 5.4, for which such a rank log is a log without records (HL120). For the launcher, this is the normal state before the rank creates its rank log (TD100.4).
4. **Append.** `append_records()` appends the records to the rank log `path`, in their order (User's decision).
   1. `record_line()` (instance_a_2_5.md: 2.5.2) makes each line. The function raises `ValueError` for a record with the key `duration_excluded`, because only a rank writes this key (item: 2.5). It makes all lines before it opens the file, so a record that `record_line()` or this check rejects does not change the file.
   2. It ends an incomplete last line as item: 4.2.2 says, for each caller. It changes and deletes nothing in the file.
   3. If the rank log does not exist, the function creates it. Only the launcher needs this (RL10).
   4. It writes everything with one write and closes the file. It does not call `os.fsync()`, for the reason of instance_a_2_5.md: 2.5.3. An `OSError` goes to the caller. If a write stops in the middle, the next append ends the incomplete line.
   5. **Precondition:** no process of the instance writes to the rank log. For the launcher, the code that stops the instance must guarantee this. For the pytest part in a fresh run, `run_in_pty()` guarantees it: the configuration fixture starts each launcher through this function, and its supervisor stops all descendant processes before it returns (HL130). [harness_tests.md](harness_tests.md): 7.2.6 gives the exceptions. In a rerun, no launcher runs (PI10.2), `run_in_pty()` stopped the processes of the earlier session in the same way and with the same exceptions, and the user makes sure that no other session uses the data directory (FD10).

## 5. Record model of the rank logs

`harness/rank_log_model.py` (instance_a_2_3.md: 2.3) makes the state of a rank log from its records. The launcher and the pytest part use it. It is the only code with the classes of HLS16 and with the rule for N of the pytest part.

1. **Classes of the call statuses.** `call_class(instance: str, status: str) -> CallClass` returns `CallClass.OPEN`, `CallClass.SETTLED` or `CallClass.PENDING` for the last status of a call in the instance `"A"` or `"B"` (HLS16). Each status that is neither open nor settled in the instance is pending (HLS16.3), also a name that HLS17 does not have. The other columns of HLS17 are not in this module, because only the check of the transitions uses them.
2. **Types.**

   ```python
   @dataclass(frozen=True)
   class StatusRecord:
       status: str
       time: datetime
       position: int                    # index of the record among the records of the rank log
       reason: str | None
       files: list[list[str]] | None
       file: str | None
       warnings: list[str]              # [] if the key is absent

   @dataclass
   class CallLog:
       case_id: str
       call_id: str
       call_class: CallClass            # the class of the last status
       statuses: list[StatusRecord]     # in file order, never empty

   @dataclass
   class CaseLog:
       statuses: list[StatusRecord]     # the case-level statuses, in file order
       calls: dict[str, CallLog]        # by call identifier, in the order of the first record
       pass_positions: list[int]        # the `position` of each record `pass=true`

       @property
       def passed(self) -> bool: ...    # `pass_positions` is not empty

   @dataclass
   class RankLog:
       path: Path                       # also if the file does not exist
       started: bool                    # the first valid record with `started` has the value `true`
       world_size: int | None           # the value of the same record, None if the key is absent
       finished: bool
       phase: str | None                # the last phase, and the time of its record
       phase_time: datetime | None
       duration_excluded: float         # the latest value, 0.0 without a value
       last_time: datetime | None       # the time of the last record
       cases: dict[str, CaseLog]        # each case with at least one valid record
       instance_statuses: list[StatusRecord]
       audit_issues: str | None
       invalid_records: list[dict[str, object]]    # item: 5.3.1

       @property
       def open_calls(self) -> list[CallLog]: ...
   ```

   1. A call is found by its case and its call identifier, `cases[case_id].calls[call_id]`. Reason: HLS30 says "that call of that case". A record with a wrong case thus gives a separate call. The check of the transitions finds it only if the wrong case breaks a sequence of statuses. No code compares the cases of one call identifier, because each rank takes the case of a call from one map (instance_a_5_2.md: 5.2.3.2).
   2. `position` and `pass_positions` give the order between the case-level records, the call-level records and the pass records of one case, which HLS17 also restricts.
   3. The deadline of an open call runs from `statuses[-1].time` (TD100.3).
3. **Faults in a rank log.** The model reports a fault to its caller and never hides it. It raises only the exceptions of item: 4.1.2, 5.4.2, because the launcher must also process the rank logs of an instance that has a fault.
   1. `invalid_records` holds these records. Such a record has no effect on the other fields of the model, except that its `timestamp` counts for `last_time`:
      1. a record that breaks a rule of HLS30;
      2. a record in which a field that the model uses has another type than item: 2.5 gives, for example `"false"` for `pass`. The type of the decoded Python value counts: `duration_excluded` must be a `float`, and `files` must have two lists with one `str` each;
      3. a record in which `pass` or `finished` is `false`, or in which `world_size` is not a positive `int`, for example `true`, `1.0`, `0` or `null`;
      4. a DUMPED record without `files`, and a PRE_REPLAY or REPLAYED record without `file`;
      5. each later record with the key `started`, after the first valid one.
   2. A sequence of statuses that HLS17 does not permit stays in the lists as it is. Only the check of the transitions examines it.
4. **Functions.**
   1. `read_rank_log(config_dir: str | os.PathLike[str], instance: str, rank: int) -> RankLog` reads one rank log. If the file does not exist, it returns a `RankLog` without records. Other exceptions of `read_records()` leave the function. It does not compare `world_size` with the N of the launcher. The launcher does this for each record with `started=true`, also in `invalid_records` (RL10).
   2. `read_rank_logs(config_dir: str | os.PathLike[str], instance: str) -> list[RankLog]` reads the rank logs of an instance for the pytest part, in the order of the ranks. It has the rule for N of HL120: N is the `world_size` of the log of rank 0. Without this value, the result is `[]`, which means that the instance has no records. But if the log of rank 0 then has invalid records (item: 5.3.1), the function raises `ValueError` with the path and these records, because an empty result would hide them. The function never lists the directory.
   3. The launcher calls `read_rank_log()` for each rank 0 to N-1, with its own N.
