# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 5. phase=run and the capture

See [instance_a_5.md](instance_a_5.md)

### 5.5 UNSUPPORTED and CALL_EXCEPTION

1. **Conditions of UNSUPPORTED** ([requirements_RL.md](requirements_RL.md): RL60, [requirements_HLS.md](requirements_HLS.md): HLS17.3).

   | RL60 step | Condition | Section |
   |---|---|---|
   | 2 | A basename of the data files of the call is longer than 255 bytes ([requirements_FD.md](requirements_FD.md): FD40). | [instance_a_5_3.md](instance_a_5_3.md): 5.3.2.1 |
   | 2 | An input has a type that FD30.3 does not permit, a cyclic container, or an uninitialized dataclass field. | instance_a_5_3.md: 5.3.2.2, 5.3.7 |
   | 2 | An input tensor has a dtype that is not permitted. | instance_a_5_3.md: 5.3.3 |
   | 2 | An input tensor has the neg bit (`t.is_neg()`). | instance_a_5_3.md: 5.3.2.4 |
   | 2 | An input tensor of a dtype of instance_a_5_3.md: 5.3.2.5 has a storage size that is not divisible by `element_size()`. | instance_a_5_3.md: 5.3.2.5 |
   | 2 | A clone for the views with different dtypes fails. | instance_a_5_3.md: 5.3.5.5 |
   | 2 | The open or the write of the inputs file fails, also for an existing file. | instance_a_5_3.md: 5.3.8.2 |
   | 3 | In B, the call has an audit issue ([requirements_IB.md](requirements_IB.md): IB35). | [instance_a_5_2.md](instance_a_5_2.md): 5.2.4.3 |
   | 4 | The walk of [requirements_TM.md](requirements_TM.md): TM40 rejects an output (non-`str` mapping key, unsupported value, a NumPy array or a PIL image that the conversion does not accept, cyclic container, or uninitialized dataclass field). | [instance_a_5_4.md](instance_a_5_4.md): 5.4.1 |
   | 4 | An output tensor fails `is_supported_tensor()` or has dtype `torch.float4_e2m1fn_x2` or a `bits` dtype. | instance_a_5_4.md: 5.4.1 |
   | 4 | The open or the write of the outputs file fails. | instance_a_5_4.md: 5.4.2-5.4.3 |

   The rank writes `status=UNSUPPORTED case=<case_id> call=<call_id> duration=<seconds> reason=<reason>` (RL75, instance_a_5_2.md: 5.2.4.1) when the call returns, also for
   a problem in RL60.2. The text of a reason is free wording that names the problem, also for each `UnsupportedData` of `data_files.py`. If the problem is in one input or output, the reason starts with `input <name>: ` or `output <name>: `. The name of an input is the name of the walk (instance_a_5_3.md: 5.3.7.3), for example `input kwargs["x"][1]: `. The name of an output is `repr()` of its output name, as in [instance_a_7_7.md](instance_a_7_7.md): 7.7.5, because this name can be empty, for example `output '[0]': `. Reason for the free wording: only a person reads the text, and the name helps to find the value. For an exception that is not a problem of the data, and for an audit issue, the record also has `traceback=` (item: 5.5.2). If the call has a problem in RL60.2 and an audit issue, the reason names both ([instance_a_2_4.md](instance_a_2_4.md): 2.4.4.3). If the call
   raises, CALL_EXCEPTION replaces this record (item: 5.5.3).
2. **Exceptions of the saves.** `save_inputs()` and `save_outputs()` raise `UnsupportedData` for the problems of the
   data, and `check_basename_length()` raises `ValueError` for a basename that is too long (instance_a_5_3.md: 5.3.2.1). The
   capture catches this `ValueError` around the call of `check_basename_length()` only, and the reason is its
   message. `capture.py` turns every other `Exception` of a save into the reason of UNSUPPORTED. For `UnsupportedData`, the reason is the message of the exception, without its type and without `traceback=`. For each other exception, for example an `OSError` or an out-of-memory error, the reason is `<type>: <message>`, and the record also has the field `traceback=` with the formatted traceback of the
   exception, as CALL_EXCEPTION has (item: 5.5.3). `exception_texts()` gives both texts, and the record has no `traceback=` if the second text is `None` ([instance_a_2_7.md](instance_a_2_7.md): 2.7.2.1). Reasons: HLS17.3 covers each call whose data the rank cannot dump,
   and `call_started()` must not raise ([component_paths_5.md](component_paths_5.md): 5.5.4). An exception that is not a problem of the
   data can come from a defect of the harness or from the environment, and the traceback helps to find it ([requirements_HL.md](requirements_HL.md): HL80).
   If the call has only audit issues, `traceback=` is the traceback of the first one. If RL60.2 also found a problem, `traceback=` follows the rules above for that problem (instance_a_2_4.md: 2.4.4.3).
3. **CALL_EXCEPTION** (RL60, RL65.1). The record is `status=CALL_EXCEPTION case=<case_id> call=<call_id>
   reason=<type>: <message> traceback=<text>`, with the texts of `exception_texts()` for the exception, as in the record
   `exception=` ([instance_a_2_6.md](instance_a_2_6.md): 2.6.2). If the rank found a problem in RL60.2, the record replaces
   UNSUPPORTED (RL60), and the reason is `<type>: <message>; inputs not saved: <problem>`, where `<problem>` is the reason of the problem in RL60.2. If the call has audit issues, `combine()` adds their text at the end of the reason: `<type>: <message>; dtype audit: <count> issue(s), first: <first>`, or the same after `<problem>` (instance_a_2_4.md: 2.4.4.3). The field `traceback=` has only the formatted traceback of the exception of the call, also if the problem or the audit issue has a traceback of its own. Reason for a separate
   field: the traceback helps to debug the call (HL80), and the reason goes into the message of [requirements_PM.md](requirements_PM.md): PM70, where a long
   traceback would make the message hard to read.
4. **Nested calls.** If an exception passes through several open calls of selected cases, each of them gets its own
   `call_ended()` (component_paths_5.md: 5.5.7), and thus its own CALL_EXCEPTION record and its own
   synchronization of RL65.2 (RL60).
5. **An exception that the pipeline does not handle.** After the record, the exception goes on to the caller, so the
   pipeline handles it as it does without the harness (RL60). If the pipeline does not handle it, the exception
   leaves `runner.run()` and ends the rank through instance_a_2_7.md: 2.7.2: the record `exception=`, exit code 1, a crash
   ([requirements_IA.md](requirements_IA.md): IA80). The call keeps CALL_EXCEPTION, which is settled (HLS16), so [requirements_TD.md](requirements_TD.md): TD120.2.2 appends nothing to it (instance_a_2_7.md: 2.7.5).
