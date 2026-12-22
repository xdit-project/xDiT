# Handover for the specification update

See [spec_update.md](spec_update.md)

## files.md

Coverage: [requirements_FD.md](_specification/requirements_FD.md): FD10-FD40, [requirements_TD.md](_specification/requirements_TD.md): TD75, [requirements_RL.md](_specification/requirements_RL.md): RL10 (file names and record fields), [requirements_HLS.md](_specification/requirements_HLS.md): HLS30, [requirements_HL.md](_specification/requirements_HL.md): HL80, HL160, [requirements_PI.md](_specification/requirements_PI.md): PI20.2, PI30 (the records
and the deletion), PI60.3 (the deletion of the configuration directory), [requirements_TM.md](_specification/requirements_TM.md): TM60 and TM70 (the file and the record
format), [requirements_UC.md](_specification/requirements_UC.md): UC6.

1. [files.md](_specification/files.md): 1: `_data/`, `_metrics/` and `_locks/` next to the test module. PI20 and FD10: `--xdit_data_dir` and
   `--xdit_metrics_dir`, relative to `os.getcwd()`. There is no lock: FD10 says that no code prevents parallel
   sessions.
2. files.md: 2, 6: the requirements do not mention a marker file. Ask the user whether it stays.
3. files.md: 2-4: state files. Use the rank logs (RL10, HLS30). The data file names follow TD75, FD40 and Appendix A.
4. files.md: 5: fresh run and reuse run. Use PI60.2 and PI60.3.
5. files.md: 7: the data files follow FD30: `torch.save()` and `torch.load()` with `weights_only=False`, without
   safetensors and without JSON. HL160 does not apply to the data files, because they are not JSON.
6. files.md: 8: the files that stay follow PI30, RL120 and TD150.
7. files.md: 9: one metrics file for each case at `<xdit_metrics_dir>/<configuration_name>/<F(case_id)>.jsonl`, with
   one record for each run of the test function that computed a metric value (TM60, TM70, PI20.2.2).
8. Use the terms of [index.md](_specification/index.md): 3 ("call identifier", "rerun", "rank log").
9. TM40:
   [test_definition_5_2.md](_specification/test_definition_5_2.md): 5.2 gives the order
   of the walk over a value: a leaf (tensor, `float`, `int`, `bool`, `str`, `None`), then `tuple` and `list`, then a
   mapping, then a dataclass instance that is not a mapping. Any other value makes the call UNSUPPORTED. The outputs
   file must keep this structure, and FD30.2 needs only the dtype, the sizes and the values of each output. Decide
   between two forms:
   1. The output object itself. `torch.load()` restores a dataclass instance through pickle, which imports the module
      of its class at the read. `torch.save()` fails for a class that pickle cannot reach by its qualified name, for
      example a class defined in a function. The `__reduce__()` of the diffusers `BaseOutput` calls the class again, so
      `__post_init__()` runs at the read
      ([outputs.py:123-128](../../../external/diffusers/src/diffusers/utils/outputs.py#L123-L128)).
   2. The flat mapping from the output names to the leaves. It needs no class at the read. The leaves keep their exact
      type, for example `numpy.float64`; the containers, for example a named tuple, are not kept.

   Recommendation: item: 9.2, because the checks use only the names and the leaves (TM10, TM20). Per user decision
   (2026-12-09), neither the fidelity check ([instance_a_7_7.md](_specification/instance_a_7_7.md): 7.7.3) nor the test function ([su_checks.md](su_checks.md): 12) compares the types of the containers, and `read_outputs()` always returns the flat mapping of item: 9.2
   (item: 18).
10. Component paths can contain characters other than ASCII: a name is any Python identifier in NFKC form ([requirements_CP.md](_specification/requirements_CP.md): CP30), so
    the `case=` and `call=` fields and the `element=` and `cases=` fields of the CP85.6 records can contain them. Say
    how the records are written: with `ensure_ascii=True` (the default of `json.dumps`, as in the example of HL160),
    a `grep` for the raw text in a rank log finds nothing; with `ensure_ascii=False`, the files must be opened with
    `encoding="utf-8"`. The fields with free text can also contain such characters: `flags`, `exception`, `traceback`,
    `reason` and `runner_factory` ([instance_a_2_6.md](_specification/instance_a_2_6.md): 2.6.2).
11. HL160 (User's decision): all JSON writes use strict JSON (`json.dumps(..., allow_nan=False)`). Encoding non-finite
    floats to `"NaN"`, `"Infinity"`, and `"-Infinity"` on write and decoding those strings back to `float` on read
    applies **only** to float-typed metric value fields in TM70 metrics files, never to string fields, rank logs
    (`duration_excluded` is a finite `float`), `RankInput`, or xDiT settings JSON. Thus string fields such as
    `config_name`, `case`, `call`, `flags`, `runner_factory`, and `yaml_entry` have no `"NaN"`/`"Infinity"` string bans.
12. TD75 and RL100.1: in B, the rank logs one field `file=` for the outputs of a replay of the inputs of A. Thus
    the outputs of one call are one data file, although TD75.4 permits several files for one call identifier. Define
    three content identifiers:
    1. the inputs file: the arguments, the random-number states and the data pointers of the inputs
       ([instance_a_5_3.md](_specification/instance_a_5_3.md): 5.3.1 gives the reasons for one file);
    2. the outputs file of the capture ([instance_a_5_4.md](_specification/instance_a_5_4.md): 5.4);
    3. in B, the outputs file of the replay of the inputs of A (RL100.1). It must differ from item: 12.2, because
       a rank of B writes both files for one call identifier, and `dumped_call_settled()` deletes the files of the
       DUMPED record (RL120; [instance_a_2_4.md](_specification/instance_a_2_4.md): 2.4), while the test function still needs the outputs of the
       replay (TM10). Its content identifier must not be longer, in bytes, than the one of item: 12.2. Then the check of
       FD40 in RL60.2 (instance_a_5_3.md: 5.3.2.1), which checks the basename of item: 12.2 for the same call
       identifier in B, also covers the basename of this file. Otherwise a basename that is too long shows only as
       REPLAY_WRITE_FAILED in phase=replay. [instance_a_7_2.md](_specification/instance_a_7_2.md): 7.2.1 relies on this rule and does not check the
       basename in phase=replay.
13. FD30.3: list the types that the inputs can contain. `torch.save()` must be able to save each type, and the cast of
    B must be able to find each tensor in it ([su_instance_b.md](su_instance_b.md): 19).
    1. Both inputs and outputs use `is_supported_tensor(value)` of `harness/data_files.py` (instance_a_5_4.md: 5.4.1): `type(value) in (torch.Tensor, torch.nn.Parameter)`, `value.layout == torch.strided`,
       `not value.is_nested`, `value.device.type in ("cpu", "cuda")`, `not value.is_quantized`, and `value.dtype` not
       in `torch.int1`-`torch.int7` / `torch.uint1`-`torch.uint7` (User's decision). A probe with torch 2.13 showed that
       a nested tensor made with `layout=torch.strided` has the layout `torch.strided`, so the layout check alone does
       not reject it. `save_inputs()` additionally rejects `t.is_neg()`, `t.untyped_storage().nbytes() %
       t.element_size() != 0`, and dtypes outside instance_a_5_3.md: 5.3.3 (excluding `torch.complex32`);
       `requires_grad` on plain `torch.Tensor` and `t.__dict__` are ignored (User's decision).
    2. Decide whether the list has `PIL.Image.Image` and `torch.Generator` values. A probe with torch 2.13 showed a
       round trip of a CPU `torch.Generator` through `torch.save()` and `torch.load()` with the same state. The Wan
       runner calls the pipeline with `image=`, the input image that `diffusers.utils.load_image()` loads as a
       `PIL.Image.Image`, and with `generator=`, a `torch.Generator`
       ([wan.py:279-290](../../../xDiT/xfuser/model_executor/models/runner_models/wan.py#L279-L290),
       [base_model.py:1627-1631](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L1627-L1631),
       [loading_utils.py:14-16](../../../external/diffusers/src/diffusers/utils/loading_utils.py#L14-L16)). Without
       these types, each call of the Wan pipeline that a case selects, for example with the path `pipe`, gets
       UNSUPPORTED (RL60).
    3. Define a closed set of deterministic-order permitted input containers (`tuple`, `list`, `NamedTuple`, `dict`,
       `OrderedDict`, `defaultdict`, non-mapping dataclasses — excluding `set`/`frozenset` containing tensors and
       arbitrary unknown container subclasses) and their exact container+tensor memoized rebuild rules for instance_a_5_3.md: 5.3.5.3, with active-ancestor cycle detection and dataclass `AttributeError` rejection (User's decision).
    4. The walk also checks the dtypes of instance_a_5_3.md: 5.3.3, and names the inputs with the syntax of
       instance_a_5_3.md: 5.3.7 (requiring `str` mapping keys to match TM40 naming deterministically).
14. The records of the rank program (instance_a_2_6.md: 2.6.2) use these fields: `started`, `world_size`,
    `runner_factory`, `phase`, `flags`, the instance-level `status` and `reason`, `exception`, `traceback`, `finished`,
    and `duration_excluded` (finite `float`, starting at `0.0`; [instance_a_2_5.md](_specification/instance_a_2_5.md): 2.5.4). Name the field of the
    timestamp (RL10). Rank logs and `RankInput` use strict JSON (`allow_nan=False`, HL160, no float-string decoding;
    exact `str` dict keys and exact built-in value types; [instance_a_2_2.md](_specification/instance_a_2_2.md): 2.2, instance_a_2_5.md: 2.5.6; User's decision). The
    module of the encoding imports no torch at module level ([instance_a_2_3.md](_specification/instance_a_2_3.md): 2.3.3), so it is not the module of
    the serializer of FD30.
15. (Empty.)
16. After a kill, the last line of a rank log can have no `\n`, and the launcher starts its records on a new line ([su_processes.md](su_processes.md): 15). The line of the rank then ends with `\n` but is not a valid record. Define how the
    shared rank-log reader treats it so the launcher, the pytest part, and `InstanceB.after_run_shared()` (which reads
    rank r of A in phase=after_run after a killed A under TD115; [instance_a_6_4.md](_specification/instance_a_6_4.md): 6.4.1.2) all skip that
    launcher-terminated truncated line while still raising on missing files, I/O errors, or unexpected corrupt records.
    One reader of the rank logs serves the launcher, the pytest part and `InstanceB`. Its module imports no torch at
    module level, as the module of the encoding (item: 14), because `harness/instance_b.py` uses it (instance_a_2_3.md: 2.3.3).
17. The field `warnings=` (FD30.6): a list of `str` on a status record of a call. Add it to the fields of the records.
    Recommendation, Not confirmed: a record without warnings has no field `warnings=`, so that most records stay
    short.
18. The module `harness/data_files.py` (instance_a_2_3.md: 2.3, instance_a_5_3.md: 5.3, instance_a_5_4.md: 5.4, [instance_a_7_4.md](_specification/instance_a_7_4.md): 7.4, [instance_a_7_5.md](_specification/instance_a_7_5.md): 7.5, [instance_a_7_6.md](_specification/instance_a_7_6.md): 7.6, instance_a_7_7.md: 7.7): `save_inputs(path, args,
    kwargs, rng_states) -> list[str]`, `save_outputs(path, result)`, the exception `UnsupportedData(reason)`,
    `is_supported_tensor(t)` (instance_a_5_4.md: 5.4.1), `read_inputs(path, *, cpu_mode=None) -> ReadInputs` and
    `read_outputs(path) -> dict[str, object]` (instance_a_7_4.md: 7.4, validating `data_ptrs`, `rng_states`, and output leaves in
    instance_a_7_2.md: 7.2.2), `alignment_warnings(read, args, kwargs) -> list[str]` (instance_a_7_5.md: 7.5) and
    `compare_outputs(expected, result) -> list[str]` (instance_a_7_7.md: 7.7). The reads call `torch.load()` with
    `weights_only=False` through one helper. `read_inputs()` gives no `map_location`, and `read_outputs()` gives
    `map_location="cpu"`. `read_outputs()` returns the flat mapping of item: 9.2. Describe the format of the inputs file
    (the arguments, the random-number states of [instance_a_2_8.md](_specification/instance_a_2_8.md): 2.8.3.1, and the data pointers with the names of
    the inputs, instance_a_5_3.md: 5.3.6) and of the outputs file (item: 9). Both files are opened with `"xb"` and
    unlink newly created partial files on write failure (instance_a_5_3.md: 5.3.8, instance_a_5_4.md: 5.4.2). In `save_outputs()`,
    each output tensor is detached/moved to plain CPU `torch.Tensor` and cloned on CPU when oversized, non-divisible
    (`nbytes % element_size != 0`), or sharing `data_ptr()` with another output tensor of a different dtype
    (instance_a_5_4.md: 5.4.2; User's decision).
19. The record fields of [instance_a_5.md](_specification/instance_a_5.md): 5: `case=` and `call=`; `files=`, a list of two lists of basenames, the
    inputs file and the outputs file (RL60.1); `reason=` of UNRESOLVABLE_PATH, UNSUPPORTED and CALL_EXCEPTION;
    `traceback=` of CALL_EXCEPTION and of an UNSUPPORTED record from an exception that is not a problem of the data
    ([instance_a_5_5.md](_specification/instance_a_5_5.md): 5.5.2-5.5.3); `warnings=` (item: 17); and the fields `call_rule`,
    `mechanism`, `element` and `cases` of the CP85.6 records ([component_paths_5.md](_specification/component_paths_5.md): 5.6). Add them to the fields
    of the records (item: 14).
20. The records of [instance_a_6.md](_specification/instance_a_6.md): 6: `status=NOT_REACHED case=<case_id>`; `status=CASE_CALLS_MISMATCH
    case=<case_id> call=<call_id>`, with `reason=` only on the mark of the current call of the rank ([instance_a_6_3.md](_specification/instance_a_6_3.md): 6.3); and `status=CALL_A_NOT_FOUND case=<case_id> call=<call_id>`. For the field `warnings=`, the call
    records follow item: 17 for a record without warnings ([instance_a_6_1.md](_specification/instance_a_6_1.md): 6.1.9). Add them to the fields of the
    records (item: 14).
21. The records of [instance_a_7.md](_specification/instance_a_7.md): 7: PRE_FIDELITY; PRE_REPLAY and REPLAYED with `file=<basename>`, the basename
    of the outputs file of item: 12.3; FIDELITY_PASSED; FIDELITY_FAILED with `reason=`, the texts of the differences
    joined by `; ` (instance_a_7_7.md: 7.7.5); the failure statuses with `reason=<type>: <message>` and
    `traceback=` ([instance_a_7_3.md](_specification/instance_a_7_3.md): 7.3.2); and CALL_A_NOT_APPROPRIATE with `reason=`, which names the ranks of A
    without DUMPED and/or with CASE_CALLS_MISMATCH ([instance_a_7_1.md](_specification/instance_a_7_1.md): 7.1.1.1; User's decision). The record that
    ends the procedure of a call carries its warnings, and the other call records follow item: 17 for a record without
    warnings (instance_a_7_2.md: 7.2.8). Add them to the fields of the records (item: 14).
