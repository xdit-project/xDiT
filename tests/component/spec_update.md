# Handover for the specification update

One section for each file in [xDiT/tests/component/_specification/](../../../xDiT/tests/component/_specification/).
"Coverage" is an estimate of the requirement IDs that the file must cover in detail. "(New requirement text)" marks
an item that comes from the changes of HL120, TM10, TM40, CP140, RL60 and IB80 on 2026-12-01. "New requirement text
(2026-12-03)" marks an item that comes from the changes of HL50, HLS15-HLS17, HLS20, TD120.2.3, RL60.1, RL80-RL100
and PM40.2 on 2026-12-03.

## index.md

These items wait for a condition. Keep each item until its condition is true.

1. When `harness_tests.md` exists: add it to the document map (section 6), and link it from the scope item for HL140
   (section 2.2.9).
2. When the update of another file changes what that file covers: update the line of that file in the document map
   (section 6).
3. When an update adds, renames or removes a term that several files use: update the terms (section 3).

## component_paths.md

Coverage: CP10-CP150, HL10 (the kinds of components), UC5, UC9.

## instance_a.md

Coverage: IA10-IA40, IA80, HL20, TD50 (the parsing), CP90, RL10 (what the rank writes), RL20, RL30, RL40, RL50, RL60,
RL65, RL70, RL80, RL90 (the fidelity check), RL100, RL110, RL130.

1. Section 2: describe the life of a rank as the phases of RL10-RL130, with their rank log records. The support check
   is in phase=initialization (RL40, TD200, IB80).
2. Section 4.3: two replays, with NON_DETERMINISTIC_A and REPLAY_MISMATCH_A. IA40 and RL100: one fidelity check
   replay, which gives FIDELITY_PASSED or FIDELITY_FAILED. The flag of IA50 changes only the outcome.
3. Section 2.7: the synchronization at the end of each case. RL100: lock step for each call, with a stream
   synchronization and a barrier before and after each replay.
4. Section 2.8 and section 6: state files and the old statuses. Use rank log records (RL10, HLS30) and the
   statuses of HLS17.
5. Section 3.4: UNSUPPORTED stops the capture for the case. RL60: UNSUPPORTED applies to one call, and the rank
   writes it when the call returns.
6. Section 3.5: the capture records the calls that the selection does not include. The requirements do not need
   this: PM40.4 uses only the calls that have records. Remove it or justify it.
7. Section 7 ("B after A" ended clean): TD115 starts B when at least one call on any rank of A has DUMPED.
8. Add CALL_EXCEPTION (RL60), RL65 (the synchronizations and the device that is not usable), RL80 (NOT_REACHED; item
   14 gives the comparison of the replay lists), RL70 and RL110 (`duration_excluded`), and RL30
   (`started=true world_size=<W>`).
9. New requirement text: when `num_gpus` gives an N that does not match the parallel degrees, the rank fails in xDiT.
   `create_config()` takes the world size from `torch.distributed`
   ([args.py:1902-1907](../../../xDiT/xfuser/config/args.py#L1902-L1907)), and `ParallelConfig` asserts that the
   product of the degrees is equal to it ([config.py:262-264](../../../xDiT/xfuser/config/config.py#L262-L264)).
   `xFuserModelRunner.__init__` calls `create_config()` ([runner.py:94](../../../xDiT/xfuser/runner.py#L94-L94)).
   The `AssertionError` ends the rank, so the instance ends as a crash (IA80, TD120.2).
10. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3 (rank log, call
    identifier, fidelity check override flag).
11. [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 3.1, items 6-7: the
    rank builds the flags from the xDiT settings of its instance with the rules of CI, and parses them with the parser
    of the xDiT runner (TD50). Mark the flag builder as **Shared with CI**
    ([future_work/ci_refactoring.md](../../../xDiT/tests/component/_specification/future_work/ci_refactoring.md),
    section 2, item 4). An error of the parser ends the rank, so the instance ends as a crash (IA80). The rank does not
    call the savers of the runner (`save_output()`, `save_timings()`, `save_profile()`), so the harness needs no
    `--output-directory` (test_definition.md section 3.1, item 6.3).
12. test_definition.md section 3.2, item 4: after the parse, the rank checks each setting that layers 2 and 3 of
    test_definition.md section 3.2 set or remove: the forced settings of TD90 (`warmup_calls` 0, `num_iterations` 1,
    `use_torch_compile` off) in A and B, and the settings of B (`attention_backend`, `cross_attention_backend` and the
    other settings that instance_b.md lists) in B. If a value differs, the rank writes the instance-level UNSUPPORTED
    and exits (RL40).
13. [component_paths.md](../../../xDiT/tests/component/_specification/component_paths.md) sections 4 and 5 give the
    API that the rank uses in phase=run: `resolve_paths()` with the selected cases in the order of `components`,
    `status=UNRESOLVABLE_PATH` for each entry of `PathResolution.errors`, `CallTracker` with the capture as the
    `CallObserver`, the CP85.6 records of `interception_records()` (rank 0 also prints them), `counting()` around the
    run of the runner only, and `replay_target()` for the replays. The capture follows the contract of
    component_paths.md section 5.5: `call_started()` must not raise; `call_ended()` must not raise when the call
    raised, and after a return it raises the exception of the stream synchronization (RL60, RL65.1). The links to
    component_paths.md change: the path checks are in section 4 (the overlap in section 4.4), the interception in
    section 5, and the selection in section 6.2.
14. New requirement text (2026-12-03): RL60.1, RL80 and RL100.
    1. The rank keeps the call-to-case map (RL60.1).
    2. phase=after_run: after the NOT_REACHED records, the ranks compare their replay lists with one
       `all_gather_object()` call. Each shared item is a call identifier with its case identifier. The steps with the
       current call of each rank build the final replay list (RL80; index.md section 3.4.2). A rank logs only the
       marks of its own calls. Only the mark of its own current call has `reason=`, which names the call identifiers
       of the current calls of all ranks and the ranks without a current call. The marks of the other calls of the
       cases of the step have no `reason=`. CASE_CALLS_MISMATCH is a call-level settled status (HLS16, HLS17 row 20).
    3. phase=replay: the fidelity checks run over the final replay list, in its order and in the lock step of RL100.
    4. The limitations of RL80 and HL50: the same calls do not guarantee the same code in the calls, and a case can get
       CASE_CALLS_MISMATCH only because another rank has a call of another case as its current call in the same step.
    5. Make the comparison a pure function of the shared lists that returns the final replay list and the marks of
       each rank, with the variant of B of the instance_b.md section, item 12. Reason: the comparison has many edge
       cases, and a pure function lets the tests of the harness check them without ranks and without
       `torch.distributed` (harness_tests.md section, item 10).

## instance_b.md

Coverage: IB10-IB80, HL40, RL80 (the comparison in B, the list of A's calls, CALL_A_NOT_FOUND), RL90 and RL100 (the
replays of the inputs of A), RL120.

1. Default backends, new requirement text: IB80 makes `sdpa_efficient` the default self-attention backend of B. If
   the user sets the cross-attention backend of B, B passes it to xDiT. Otherwise B removes `cross_attention_backend`
   from its xDiT settings, also when the entry of A sets it, so xDiT uses the self-attention backend of B also for
   cross-attention. Section 3.2 (open question) and section 3.3 (`sdpa_math` for cross-attention) change. The memory
   estimate in [bugs.md](../../../xDiT/tests/component/bugs.md) item 20 is for `SDPA_MATH`, so it does not apply to
   this default.
2. Section 3.1.4: a validation failure ends B with ERROR_B. IB80: a backend that declares a fallback or needs a
   blocked vendor package makes B UNSUPPORTED (RL40). For a model without a separate cross-attention backend, xDiT
   rejects a cross-attention backend
   ([base_model.py:884-897](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L884-L897)), so B
   ends as a crash (IA80). The requirements do not make this an error of their own.
3. Section 4.8: the fidelity check with the two-replay algorithm of A. IA40 and RL100: one replay.
4. Section 4.9: B replays the inputs of A at least two times and compares the replays. RL100: one replay for
   each call, with PRE_REPLAY, REPLAYED and the failure statuses REPLAY_READ_FAILED, REPLAY_CAST_FAILED,
   REPLAY_EXCEPTION and REPLAY_WRITE_FAILED.
5. Sections 4.2 and 4.5: the load dtype and the conversion follow IB18 (the mantissa rule) and IB20 (bf16, or the
   dtype of A if it is more precise).
6. Section 2.4.4: the case state records the warnings of the dtype audit. IB30: B only prints them. That they
   are not recorded is a limitation of version 1.
7. Section 5 (NOT_REACHED_IN_B): IB10.6, PM40.4 and item 12.
8. Add RL120 (B deletes the data files of a DUMPED call after a settled status) and TD150 (the launcher deletes the
   remaining ones).
9. Section 2.2: [bugs.md](../../../xDiT/tests/component/bugs.md) item 5 (B keeps `gemm_config` and the advanced
   precision targets while it sets `gemm_quantization` to `none`).
10. Verify every code link again at xDiT commit `cfaab4d`. Use the statuses of HLS17 and the terms of index.md
    section 3.
11. The parameters of B are the fields of `harness.Reference`
    ([test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 4): `dtype`,
    `self_attention_backend`, `cross_attention_backend`, `fidelity_check_override` and `deadlines`. The configuration
    fixture applies the settings of B as the third layer of test_definition.md section 3.2. The check after the parse
    (test_definition.md section 3.2, item 4.3) covers all settings of this layer: list each setting of B (IB10) with
    the parsed value that the check expects.
12. New requirement text (2026-12-03): RL80, RL90 and RL100 in B.
    1. B runs the comparison of the instance_a.md section, item 14, on its own replay lists. Its fidelity checks use its
       final replay list.
    2. In the same `all_gather_object()` call, rank r of B also shares the call identifiers that have `status=DUMPED`
       in the rank log of rank r of A. Thus rank r of B reads that log in phase=after_run.
    3. The list of A's calls (index.md section 3.4.2.2) is the same on all ranks of B. B replays the inputs of A in its
       order, in the lock step of RL100.
    4. CALL_A_NOT_FOUND (HLS17 row 26): rank r of B writes it after all other records of phase=after_run, for each call
       that has DUMPED in the rank log of rank r of A and has no record in the rank log of rank r of B, unless the case
       has a case-level status (RL80). The rank adds each call that it starts to its call-to-case map (RL60.1), and
       each record of a call follows its ABOUT_TO_START (HLS17), so a call without a record is a call identifier that
       is not a key of the map. `case=` comes from the DUMPED record of A, because the map has no entry for the call.
       The A in the name is not an instance suffix (HLS20).
    5. A call of the final replay list of B that some rank of A did not dump is not in the list of A's calls. Its last
       status in B is a status of the fidelity check, so its case cannot pass (HLS17 row 6, IB10.6).
    6. RL80 uses the DUMPED records of A, so the list of A's calls can contain a call that A later marked with
       CASE_CALLS_MISMATCH. B replays the inputs of A also for such a call. Its case cannot pass, but the test function
       can compute its metrics.

## checks.md

Coverage: TM10, TM20 (the check), TM30, TM35, PM40.5-PM40.6, PM50, PM60, HL150, TM60 and TM70 (what the test
function writes).

1. Section 3.7 refers to `index.md` section 6, which does not exist. TD10 and IA50 define the flags.
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 8 describes them.
2. Sections 2 and 3: the determinism policy, NON_DETERMINISTIC, REPLAY_MISMATCH and NOT_REACHED_IN_B. Use the
   fidelity check override flags (IA50, IA60, PM40.4, PM80). For a call that A dumped and B did not replay, the
   requirements have CALL_A_NOT_FOUND (HLS17 row 26) and HLS17 row 6 (the instance_b.md section, item 12).
3. Section 1: the case state. The test function gets the results of the configuration fixture and the rank logs
   (TD40, PM20).
4. Section 2.6 and section 6.2: TM60 writes one record for each run of the test function that computed at
   least one metric value. A case without metric values writes nothing. TM70 gives the fields. There is one metrics
   file for each case (PI20.2.2).
5. Section 7: the states PASSED and FAILED. PI30: the `case=<case_id> pass=true` records and the deletion of the data
   files, but not with `--xdit_no_cache_passed`.
6. Section 4.2.2, new requirement text: the check of the names covers every output, also the non-tensor outputs
   (TM20). The names follow TM40.
7. Section 6.1: `record_property` is not in the requirements. Keep it or remove it.
8. Verify every code link again. Use the terms of index.md section 3 ("call identifier" instead of "call address";
   HANGED, not HUNG).
9. New requirement text: `harness.Tolerance` has the fields `abs` and `rel` (TM50, test_definition.md section 5.1);
   section 4.2.6 uses `tolerance.max_abs` and `tolerance.rel_l2`. A Python `float` output is compared as a
   0-dimensional floating-point tensor (TM10). The output names follow TM40: only dataclass instances that are not
   mappings have attribute names (test_definition.md section 5.2).
10. The comparison of a metric with its tolerance is strictly less: a metric passes only if it is below its tolerance
    (TM70, user decision 2026-12-01). Reason: a comparison with NaN is false, so a NaN metric fails. Do not use a negated
    comparison such as `not (metric > tolerance)`, which is true for NaN. A tolerance of 0 thus never passes; the user
    is responsible for it (test_definition.md section 5.1, item 4).

## statuses.md

Coverage: HLS10-HLS40, PM10-PM50, PM70, PM80, IA60, HL50, HL60, UC2.

1. Section 1: replace the statuses with those of HLS15-HLS17. The name is HANGED, not HUNG. ERROR,
   NON_DETERMINISTIC, REPLAY_MISMATCH, NOT_REACHED_IN_B, DATA_COMPLETE, PASSED, FAILED and CLEAN do not exist.
2. Section 4: the outcomes follow PM10-PM50. In version 1, an UNSUPPORTED case gets the outcome error through PM20
   (no pair of ranks with DUMPED_A and REPLAYED_B), not skipped (PM30.1). A skip comes only from `pass=true`
   records in a rerun (PM30.2).
3. Section 1: "Users do not see status identifiers" contradicts PM70 (the message lists every rank with its status)
   and HLS10.
4. Section 2 (reuse run): rerun (PI10, PI60.2, PM30.2).
5. Section 3 (statuses of an instance): HLS15.3 (UNSUPPORTED, CRASHED, HANGED). B starts by TD115, not by an
   instance status.
6. Add the warnings of PM80.
7. New requirement text (2026-12-03): CASE_CALLS_MISMATCH is a call-level status, settled in A and in B (HLS15.1,
   HLS16, HLS17 row 20). CALL_A_NOT_FOUND is a call-level settled status of B (HLS17 row 26); the A in its name is not
   an instance suffix (HLS20). The case-level statuses are HLS17 rows 18, 19, 21 and 22 (PM40.2). HL50 also accepts a
   wrong attribution of a failure that comes from the comparison of the replay lists (RL80).

## processes.md

Coverage: HL120, HL130 (the child processes), TD100 (the enforcement), TD110, TD120, TD125, TD130, TD140, TD150, RL10
(what the launcher does with the rank logs), RL70 and RL110 (how the launcher computes the duration).

1. Section 1.4, new requirement text: N comes from `num_gpus` or from `get_nproc_per_node()` (HL120). The xDiT
   guard handles a mismatch with the parallel degrees; see the instance_a.md section, item 9.
2. Section 3.1: `conftest.py` sets `HSA_DISABLE_COREDUMP_ON_EXCEPTION`. TD130: the launcher sets it when it is
   not defined. For B, the launcher also sets `PYTORCH_ALLOC_CONF=expandable_segments:True` when none of
   `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_HIP_ALLOC_CONF` is defined.
3. Section 4: the deadlines follow TD100 (phases, calls, time since the last record) and `duration_excluded` (RL70,
   RL110).
4. Section 5: progress files. Use the rank logs (RL10, RL20).
5. Section 6: every exception ends the instance as ERROR. IA80, RL60 and RL65: an exception of a call is a status of
   the call. Other exceptions end the instance as a crash.
6. Sections 2 and 7: the attribution follows TD120 and TD125. The processing after the end follows RL10 (world sizes,
   created logs, `started=false`), TD140 and TD150.
7. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3.
8. `harness.Deadlines` ([test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md)
   section 6) has the fields `loading`, `run`, `after_run`, `call` and `since_last_record`, with separate values for A
   and B. The decorator checks `num_gpus` during collection (test_definition.md section 3.1, item 4.5), so the launcher
   gets it absent, `None`, or a positive `int`. Mark the use of `num_gpus` as N as **Shared with CI**
   ([future_work/ci_refactoring.md](../../../xDiT/tests/component/_specification/future_work/ci_refactoring.md),
   section 2, item 5).
9. test_definition.md section 3.1, items 4.3, 5.5 and 6: the xDiT settings of an instance go from the configuration
   fixture to the launcher and to the ranks as JSON (HL160); the decorator permits only JSON types in `args`. Without
   `num_gpus`, the launcher builds the flags with the shared flag builder, parses them with `_launcher_parser()` of
   `xfuser/cli.py`, and gives the result to `get_nproc_per_node()`, as `xdit` does.
10. New requirement text (2026-12-03), TD120.2.3: condition (a) names only NOT_REACHED and UNRESOLVABLE_PATH.
    CASE_CALLS_MISMATCH is a call-level status, so one case can have calls with CASE_CALLS_MISMATCH and pending calls
    at the same time. After a crash or a hang, such a case gets FAILED_TO_START when conditions (b) and (c) hold.

## pytest_integration.md

Coverage: TD10 (what the decorator gives the class), TD40, TD70 (the second start), TD85, TD115, PI10, PI20, PI30 (who
appends the pass records), PI40, PI50, PI60, CP150, HL15, HL130 (live output), UC7, UC8.

1. Sections 2 and 3: `make_test`, indirect parametrization and module scope. TD10 and TD40: a class-scoped
   configuration fixture, a function-scoped case fixture and the `pytest_generate_tests()` hook of the class (PI60.1).
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) sections 1.4-1.5 give the
   rules of the configuration class and the names of the members: `test_c`, `xdittest_configuration`,
   `xdittest_case` and `pytest_generate_tests()`. The prefix `xdittest_` is reserved for the members of the harness.
   The class can have other members, also other test functions, fixtures and `pytestmark`. The hook parametrizes only
   `test_c`.
2. Sections 3.4-3.6: the lock, the marker file, the state ABOUT_TO_START and the instance status CLEAN. Use PI60
   (run mode, deletion of the configuration directory), TD115 and FD10 (no lock).
3. Add the options of PI20, the run modes (PI10, PI40, PI60.2) and PI30.
4. Section 2.2 and section 7: the test case IDs follow PI50 (separator `/`, escapes `+XX`, pytest 7.0 or later).
   component_paths.md section 8 only refers to PI50 and to this file. Keep these facts: the `-k` identifier grammar
   `(\w|:|\+|-|\.|\[|\]|\\|/)+`
   ([expression.py:10](../../../../venv/lib/python3.12/site-packages/_pytest/mark/expression.py#L10-L10), pytest
   9.0.3); `-k` matches substrings (PI50); a case whose path has characters other than ASCII (CP30 permits any Python
   identifier) can be selected only by its encoded form, for example `-k "pipe.+C3+A9"` for the name `é`, and the raw
   text does not match (PI50).
5. Section 7: `--ff`, `--nf`, `pytest-xdist` and random-order plugins (TD85); `-k` and reruns (HL15).
6. Collection, new requirement text: test_definition.md section 1.9 lists all errors during collection (among them
   TD20, TD30, HL120, TD70, TD80, CP60, CP140 and FD40), and section 7.4 describes the TD70 checks, also the checks in
   `pytest_generate_tests()` (the module and the name of the class node). Refer to these sections instead of a second
   list. The harness plugin empties the TD70 registry in `pytest_configure` (test_definition.md section 7, item 4.1).
7. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3.

## files.md

Coverage: FD10-FD40, TD75, RL10 (file names and record fields), HLS30, HL80, HL160, PI20.2, PI30 (the records
and the deletion), PI60.3 (the deletion of the configuration directory), TM60 and TM70 (the file and the record
format), UC6.

1. Section 1: `_data/`, `_metrics/` and `_locks/` next to the test module. PI20 and FD10: `--xdit_data_dir` and
   `--xdit_metrics_dir`, relative to `os.getcwd()`. There is no lock: FD10 says that no code prevents parallel
   sessions.
2. Sections 2 and 6: the requirements do not mention a marker file. Ask the user whether it stays.
3. Sections 2-4: state files. Use the rank logs (RL10, HLS30). The data file names follow TD75, FD40 and Appendix A.
4. Section 5: fresh run and reuse run. Use PI60.2 and PI60.3.
5. Section 7: the serialization follows FD30 (memory format, strides) and HL160 (strict JSON, with strings for NaN and
   the infinities).
6. Section 8: the files that stay follow PI30, RL120 and TD150.
7. Section 9: one metrics file for each case at `<xdit_metrics_dir>/<configuration_name>/<F(case_id)>.jsonl`, with
   one record for each run of the test function that computed a metric value (TM60, TM70, PI20.2.2).
8. Use the terms of index.md section 3 ("call identifier", "rerun", "rank log").
9. New requirement text (TM40):
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 5.2 gives the order
   of the walk over a value: a leaf (tensor, `float`, `int`, `bool`, `str`, `None`), then `tuple` and `list`, then a
   mapping, then a dataclass instance that is not a mapping. Any other value makes the call UNSUPPORTED. FD30 must
   store this structure. To restore a dataclass instance, the loader needs its class, for example by an import of its
   module and its qualified name. Decide what happens when the class cannot be imported (for example a class defined
   in a function), and whether the restore calls `__init__`, which can run `__post_init__`. The walk uses
   `isinstance()`, so a subclass gets the names of its base type. Decide whether the data files keep the exact type of
   a subclass, for example `numpy.float64` or a named tuple.
10. Component paths can contain characters other than ASCII: a name is any Python identifier in NFKC form (CP30), so
    the `case=` and `call=` fields and the `element=` and `cases=` fields of the CP85.6 records can contain them. Say
    how the records are written: with `ensure_ascii=True` (the default of `json.dumps`, as in the example of HL160),
    a `grep` for the raw text in a rank log finds nothing; with `ensure_ascii=False`, the files must be opened with
    `encoding="utf-8"`.
11. HL160 reads the strings `NaN` and `Infinity` back as floats. CP140 and TD80 reject them as a first name of a path
    and as a configuration name. Check that no other record field can hold such a string alone. Example: section
    9.3, item 2.5, proposes a field `yaml_entry` for the metrics records. If `overrides` changes `name`, the YAML
    entry can have the name `NaN`, and the reader then gets a float.

## unsupported.md

Coverage: TD200, IB80 (the backends of B), RL40, RL60 (UNSUPPORTED calls), FD40 (data file names longer than 255
bytes), TM40 (mappings with keys that are not strings).

1. Section 1: TD200 lists only step caching and hybrid schedules. VSA, PipeFusion and FSDP stay UNSUPPORTED, but only
   in the specification (user decision, 2026-12-01). Do not add them to the requirements: the requirements are not the
   place for information that is specific to an implementation version.
2. Section 1: the rank detects an unsupported configuration in phase=initialization, after the xDiT parser (RL40,
   TD200). It writes the instance-level UNSUPPORTED and exits, and the launcher appends the case statuses (TD120.1). In version 1, these cases get the outcome error (PM20), not skipped. B does not start, because A has no DUMPED
   call (TD115).
3. Section 2, new requirement text: UNSUPPORTED applies to one call, not to one case (RL60). This includes a data
   file name longer than 255 bytes (FD40) and an output mapping with a key that is not a string (TM40). It also
   includes an output value that is not a leaf, a tuple, a list, a mapping or a dataclass instance (TM40, new text;
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 5.2).
4. The serializer item has no future-work entry ([bugs.md:65](../../../xDiT/tests/component/bugs.md#L65-L65)).
5. Verify every code link again at xDiT commit `cfaab4d`.
6. Section 1: an instance is also UNSUPPORTED when a forced setting of TD90, or in B a setting of B (IB10, IB80), does
   not take effect after the parse, for example because of an `args` key with `-` in place of `_` (test_definition.md
   section 3.2, item 4; RL40).

## xdit_changes.md

Coverage: HL90, the xDiT interfaces that the harness uses.

1. Section 1.1: "It adds hooks and instance-attribute wrappers". CP85 also swaps the class of single objects
   (CP85.2) and replaces attributes with wrappers (CP85.3).
2. Section 1.2, new requirement text: the open question is closed. IB80 makes `sdpa_efficient` the default
   self-attention backend of B. Without a cross-attention backend parameter of B, B removes `cross_attention_backend`
   from its xDiT settings, so xDiT uses the self-attention backend of B also for cross-attention.
3. Section 1.3: ERROR_B does not exist. B ends as a crash (IA80, TD120) or is UNSUPPORTED (IB80).
4. Section 2, new requirement text: add `get_nproc_per_node()` of `cli.py` (HL120), and the check of `create_config()`
   that rejects an N that does not match the parallel degrees (see the instance_a.md section, item 9).
5. Verify every code link again at xDiT commit `cfaab4d`.
6. Section 2: the launcher of the harness uses the private function `_launcher_parser()` of `xfuser/cli.py` to compute
   N without `num_gpus` (test_definition.md section 3.1, item 5.5).

## prototype_changes.md

Coverage: HL130.

1. Section 2.4 ("B only after a clean A"): TD115.
2. Sections 2.2 and 2.8: case states, marker file and lock. Use the rank logs and PI60.
3. Section 2.6: `make_test` and module scope. Use TD10 and TD40.
4. Sections 2.1 and 2.3: the launcher and the deadlines follow TD110, TD140 and TD100.
5. HL130: the harness must not have weaker guarantees for the child processes and for the visibility of their console
   output than the prototype.
6. Verify every code link again at xDiT commit `cfaab4d`.
7. Section 2.5.2 refers to component_paths.md section 6 for the case IDs. component_paths.md section 8 only refers to
   PI50 and pytest_integration.md: the test case ID is `<configuration_name>/<case_part>` (PI50).

## future_work/index.md

Coverage: UC11, HL100 (the harness code that benchmarks will use), the limitations of version 1 that the
requirements accept.

1. Section 1.1 refers to `../index.md` section 3.1. The building principle is now in section 2.1.
2. Section 2.5: "After a failure of A, B does not start". TD115: B runs when at least one call on any rank of A has
   DUMPED.
3. Section 2.7: the determinism policy and `instance_a.md` section 4.3. Use the fidelity check override flag (IA50).
4. Section 2.16: the safety guards of files.md section 6, and the cleaning "only when every recorded case passed".
   Use PI40 and PI60. There is no lock (FD10).
5. Section 2.19: ERROR_B does not exist. An exception during the initialization ends B as a crash (IA80, TD120).
6. Section 2.4: B has the default `sdpa_efficient` (IB80). Check the motivation of the item again.
7. Add items for the limitations that have no item yet: components that run on some ranks only (HL10), several nodes
   (HL120), the same replay lists that do not guarantee the same code in the calls (RL80), a case that gets
   CASE_CALLS_MISMATCH only because another rank has a call of another case as its current call (RL80, HL50),
   general protection of B against lossy features (IB15),
   recorded warnings of the dtype audit (IB30), deadlines that include file operations (TD100.3, RL70),
   failures on some ranks during the replays (RL100), and the module that raises again the exception that its caller
   handles ([component_paths.md](../../../xDiT/tests/component/_specification/component_paths.md) section 5.2, item
   6). A possible solution for the last one: the pre-hook also stores the `__traceback__` of the exception. A probe
   with torch 2.13 and Python 3.12 showed that a raise inside the module replaces this object, and that a module that
   returns keeps it. This changes CP85.1.2. Check each against the existing items first. index.md section 2.3.12 says that this file lists the future work for the limitations of version 1.
8. Section 2.20: name the harness code that benchmarks will use (HL100), for example the model build (TD50, HL20),
   the path resolution and interception (CP10-CP140), and the serialization of data files (FD30). The path code is in
   the modules `harness/component_paths.py` and `harness/call_tracking.py`
   ([component_paths.md](../../../xDiT/tests/component/_specification/component_paths.md) section 1.4).
9. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3.
10. Add an item for the CI refactoring that links
    [ci_refactoring.md](../../../xDiT/tests/component/_specification/future_work/ci_refactoring.md). The limitation:
    in version 1, the harness duplicates code of `.ci/run.py`.
11. New requirement text (2026-12-03): version 1 compares the replay lists of the ranks and replays only the final
    replay list (RL80). If the file describes this comparison or a synchronization of the replay lists as future work,
    change that item: only the limitations of item 7 stay.

## future_work/compiled_mode.md

1. Section 4.6.2: the determinism check does not exist (IA40).
2. Section 4.1.4: version 1 can list attention processors (CP85.2).
3. Verify every code link again at xDiT commit `cfaab4d`.

## future_work/multiple_input_sets.md

1. Section 3.5: the test case IDs follow PI50 (escapes `+XX`). Refer to PI50 and pytest_integration.md instead of
   component_paths.md section 6. component_paths.md section 8 has no rules of its own about test case IDs.
2. Section 3.6: "reuse runs" are reruns (PI10, PI60).
3. Verify every code link again at xDiT commit `cfaab4d`.

## harness_tests.md (new file)

Coverage: HL140, and the exception of HL20 for the tests of the harness.

1. Create the file (user decision, 2026-12-01). It lists the tests of the harness itself, the fake runner that they
   need, and the location of the tests.
2. HL140 names the most important tests: a random rank fails a fidelity check, crashes or hangs, and the pytest
   outcomes of all cases of the configuration are correct; every permutation of logged statuses gives the correct
   pytest outcomes.
3. [bugs.md](../../../xDiT/tests/component/bugs.md) item 0 asks for an explicit list of tests for the behavior across
   ranks.
4. future_work/index.md section 2.15.3.5 describes a fake runner: two pipelines with a shared module, a pipeline
   that the runner calls two times, and a direct call by the runner.
5. HL20 permits the tests of the harness to build components themselves.
6. Ignore the CI layout check ([tests/component/AGENTS.md](../../../xDiT/tests/component/AGENTS.md)).
7. After you create the file, do item 1 of the index.md section.
8. Tests for the errors during collection of
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 1.9. These tests run
   pytest several times in one process, for example with `pytester`, so they depend on the reset of the TD70 registry
   in `pytest_configure` (test_definition.md section 7, item 4.1).
9. Tests of the path code of
   [component_paths.md](../../../xDiT/tests/component/_specification/component_paths.md). They need no model: fake
   objects are enough.
   1. The parser (section 2): every error during collection, also names that are not identifiers, names that are not
      in NFKC form, the first names `NaN` and `Infinity`, digits other than ASCII, and the call number 0 on the last
      element.
   2. The path checks (section 4): each path error of section 4.5; the order of the paths and the rule that a path
      with a parent error fixes no parent (section 4.3); the parent none, and one element two times in one path
      (section 4.3, item 3); disjoint and overlapping paths (section 4.4); the text in brackets on an `nn.ModuleDict`
      with keys that have only digits; the attribute test with an owner that has `__slots__`, with a property that has
      a setter, and with an owner whose `__setattr__` raises (section 4.2, item 4.3).
   3. The interception (section 5): hooks with nested calls and exceptions, also a call during the handling of another
      exception, and the limitation of section 5.2, item 6; the class swap, also of an object of a class with
      `__slots__` and of a class with a metaclass; the attribute wrapper, also for a method that a wrapper with
      `__getattr__` forwards, a classmethod, and a bound method stored under another name; the undo of each test;
      counting off during replays; the contract of section 5.5.
   4. Counters, selection and call identifiers (section 6): the resets of the children, `:0` on an element that the
      run never calls, calls from outside the call of the parent, and unique identifiers.
   5. Names that are not ASCII: the round trips of `tstcase_id()` and `path_id_to_file_part()`, selection with `-k` by
      the encoded form, and the limit of 255 bytes with CJK names.
10. New requirement text (2026-12-03): tests of the comparison of RL80 (the instance_a.md section, item 14.5), without
    ranks: equal lists; a call that one rank does not have; a call that only one rank has; two calls in different
    orders on two ranks; a rank with an empty list; a case that gets CASE_CALLS_MISMATCH only because of the current
    call of another rank (HL50); the marks of the later calls of the cases of a step, and the calls of these cases that
    are already in the final replay list and keep their place. In B: the list of A's calls when some rank of A did not
    dump a call; CALL_A_NOT_FOUND for a call that B did not make, and no CALL_A_NOT_FOUND for a call that is open in B
    (component_paths.md section 5.5, item 6) or for a call of a case with a case-level status in B.
