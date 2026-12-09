# Handover for the specification update

One section for each file in [xDiT/tests/component/_specification/](../../../xDiT/tests/component/_specification/).
"Coverage" is an estimate of the requirement IDs that the file must cover in detail.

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

Coverage: IA10-IA60, IA80, HL20, HL50, HL80, HL100 (the modules), HL120 (the check of N), HL140 (CPU mode), TD50 (the
parsing), TD200, CP85.5, CP90, HLS17 (the statuses that a rank writes), RL10 (what the rank writes), RL20-RL70, RL80
(also the variant of B), RL90, RL100 (also the replay of the inputs of A), RL120 (the places of the deletion), RL125,
RL130, FD30 (the save and the read of the data of a call, the alignment check and the warnings).

## instance_b.md

Coverage: IB10-IB80, HL40, RL80 (a reference to instance_a.md section 6, which describes the variant of B), RL90 and
RL100 (a reference to instance_a.md section 7, which describes the replays of the inputs of A; instance_b.md describes
the cast of RL100 step 2), RL120, FD30.1 and FD30.4 (the cast of the inputs of A).

1. Default backends: IB80 makes `sdpa_efficient` the default self-attention backend of B. If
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
3. Section 4.8: the fidelity check with the two-replay algorithm of A. IA40 and RL100: one replay. instance_a.md
   section 7 describes the fidelity check of A and B, and instance_b.md refers to it.
4. Section 4.9: B replays the inputs of A at least two times and compares the replays. RL100: one replay for
   each call, with PRE_REPLAY, REPLAYED and the failure statuses REPLAY_READ_FAILED, REPLAY_CAST_FAILED,
   REPLAY_EXCEPTION and REPLAY_WRITE_FAILED. instance_a.md sections 7.1-7.3 describe this replay. instance_b.md refers
   to them and describes only the cast of RL100 step 2 (items 13.8 and 19).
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
    (test_definition.md section 3.2, item 4.3) covers all settings of this layer: list each setting of B (IB10), and
    whether layer 3 sets it or removes it. The configuration fixture gives these settings to the rank in the fields
    `expected_flags` and `expected_fields` of the rank input (instance_a.md sections 2.2 and 3.4, item 3). Layer 3 also
    resets backend-specific attention options (`solattn_beta`, `solattn_beta_schedule`, `solattn_tilt_rank`,
    `sparseattn_block_size`, `mha_v4_kv_splits`, `use_sparseattn_head_balance`, `use_spargeattn_head_balance`),
    `attention_a2a`/`attention_a2a_hadamard`/`attention_a2a_output`, and `ulysses_a2a`/`ulysses_sdma_*` so B does not
    crash in `refuse_unread_options()` or `_resolve_attention_a2a()` or run SDMA transport (IB10.5; User's decision).
    The rank compares two parses with the same parser, so a setting whose parser converts its value needs no rule of its
    own, for example `gemm_quantization` `none`, which the parser converts to a `GemmQuantizationSpec`
    ([args.py:175](../../../xDiT/xfuser/config/args.py#L175-L175),
    [gemm.py:187-190](../../../xDiT/xfuser/config/gemm.py#L187-L190)). The rank input of B also has the field
    `reference` (`dict[str, object] | None`, validated inside `InstanceB.__init__()`; instance_a.md section 2.2): define
    its fields, which are only the parameters of B that the rank uses. They include the reference dtype.
12. RL80, RL90 and RL100 in B.
    1. B runs the comparison of instance_a.md section 6.2 on its own replay lists. Its fidelity checks use its final
       replay list. instance_b.md refers to instance_a.md section 6 for phase=after_run of B.
    2. In the same `all_gather_object()` call, rank r of B also shares the call identifiers that have `status=DUMPED`
       and those that have `status=CASE_CALLS_MISMATCH` in the rank log of rank r of A. Thus rank r of B reads that log
       in phase=after_run. instance_a.md section 6.4.1 describes the read (`InstanceB.after_run_shared()`), and
       instance_b.md refers to it.
    3. The list of A's calls (index.md section 3.4.2.2) is the same on all ranks of B. B replays the inputs of A in its
       order, in the lock step of RL100 (instance_a.md section 7.1).
    4. CALL_A_NOT_FOUND (HLS17 row 26): instance_a.md sections 6.1.7, 6.4.2.2 and 6.4.3 describe it (based on all
       DUMPED records of rank r of A regardless of CASE_CALLS_MISMATCH; User's decision), and instance_b.md refers to
       them. The A in the name is not an instance suffix (HLS20).
    5. A call of the final replay list of B that some rank of A did not dump or marked with CASE_CALLS_MISMATCH is not
       in the list of A's calls (User's decision). When its fidelity check ends, it gets CALL_A_NOT_APPROPRIATE (RL100,
       HLS17 row 27), so its case cannot pass (IB10.6). instance_a.md section 7.1.1.1 describes the record.
    6. Calls that any rank of A marked with CASE_CALLS_MISMATCH are excluded from the list of A's calls (instance_a.md
       section 6.4.5; User's decision), so B does not replay potentially divergent A inputs through collectives.
13. B shares the rank program of A (instance_a.md section 2.4). Its steps are at the extension points of instance_a.md
    section 2.4, in `InstanceB(ExtensionPoints)` of `harness/instance_b.py`, which imports no torch and no xfuser at
    module level (instance_a.md section 2.3.3):
    1. `process_setup()`: the blocked vendor packages (IB10.4) and the matmul precision of IB10.1;
    2. `pre_build_support_reasons(actual, pre_facts)` and `support_reasons(config, facts)`: the reasons of IB80 using
       `SupportFacts` from `xdit_runner.py` (pre-build before `build_runner()` for explicitly named backends, and
       post-build for model-applied defaults; User's decision);
    3. `after_load(runner)`: the cast of IB20;
    4. `model_execution_context()` and `pause_audit()`: the dtype audit of IB30, entered only around
       `runner.run(input_args)` (paused inside `Capture` via `pause_audit()`) and around `target(*args, **kwargs)` in
       RL100 step 4 (User's decision);
    5. `dumped_call_settled(call_id: str, paths: tuple[str, ...])`: the deletion of the files of `paths` (RL120),
       called after RL65.2 synchronization on replay failures (instance_a.md section 7.3.3). Decide what a failed
       deletion does: an exception of an extension point ends the rank (instance_a.md section 2.4.2). The launcher
       deletes the files that remain after B ends (TD150);
    6. `after_run_shared(rank) -> tuple[object, object]`: the read of the rank log of rank r of A returning
       `(shared_value, local_state)` (instance_a.md section 6.4.1);
    7. `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases)`: the list of A's
       calls, the calls for CALL_A_NOT_APPROPRIATE, and the calls for CALL_A_NOT_FOUND (instance_a.md section 6.4.2);
    8. `cast_inputs_of_a(args, kwargs)`: the cast of RL100 step 2 (IB18, item 19). instance_a.md section 2.4 gives the
       contract: the method does not mutate the arguments or the objects in them, the result has the structure of the
       arguments with one object for each object that they contain several times (FD30.1), and each tensor that the
       method does not cast stays the same object, so the alignment check skips exactly the tensors of the cast
       (instance_a.md section 7.5). An `Exception` of the method gives REPLAY_CAST_FAILED (instance_a.md section 7.3).

    instance_a.md section 6.4 describes items 13.6 and 13.7 in full (instance_a.md section 2.4), so instance_b.md only
    refers to it.
14. The load dtype (item 5). B builds and loads the model with the code of A (instance_a.md sections 3.3 and 4), so
    the weights load in the dtypes that the runner model uses. Example: the Wan runner loads its transformers with
    `load_transformer()` without a dtype
    ([wan.py:403-406](../../../xDiT/xfuser/model_executor/models/runner_models/wan.py#L403-L406)), so they get its
    default `torch.bfloat16`
    ([transformer_load.py:153](../../../xDiT/xfuser/model_executor/models/runner_models/loading/transformer_load.py#L153-L153)).
    The other components of the pipeline get `torch_dtype=torch.bfloat16`
    ([wan.py:410](../../../xDiT/xfuser/model_executor/models/runner_models/wan.py#L410-L410)). instance_a.md has no
    extension point in the load. If IB20 needs another load dtype, add one, and write it into the table of
    instance_a.md section 2.4.
15. Open question for the user: xDiT sets the global `torch.backends.cuda.matmul.allow_tf32 = True` during a forward
    pass and restores it afterwards
    ([linear_branch.py:173-178](../../../xDiT/xfuser/model_executor/models/transformers/vdn_minimax_h3/linear_branch.py#L173-L178)).
    In B, this breaks the full fp32 matrix precision of IB10.1 for that component.
16. The checks of IB80 run in two stages (instance_a.md section 3.4; User's decision): pre-build via
    `pre_build_support_reasons(actual, pre_facts)` right after `parse_flags()` (preventing `_validate_config()` from
    crashing on blocked vendor packages such as `aiter` on MiniMax-H3 `AITER_FP8`), and post-build via
    `support_reasons(runner.config, facts)` after `build_runner()` for model-applied defaults. Both read `SupportFacts`
    built by `xdit_runner.py` from `xfuser.core.attention.registry`, so `instance_b.py` does not duplicate attention
    registry lookups. Note that a fallback can also be inside the implementation of a backend: `TRITON_VSA_H3` runs the
    FlexAttention path when its kernel cannot run
    ([kernel.py:36-45](../../../xDiT/xfuser/core/attention/backends/vsa_h3/kernel.py#L36-L45)), and its `Spec` has no
    `fallback` ([spec.py:29-36](../../../xDiT/xfuser/core/attention/backends/vsa_h3/spec.py#L29-L36)), though
    `Sparsity.H3` is already UNSUPPORTED in version 1 (the unsupported.md section, item 9).
17. The audit of IB30 uses `model_execution_context()` around `runner.run(input_args)` and RL100 step 4's
    `target(*args, **kwargs)`, and `pause_audit()` (re-entrant counter inside the `TorchDispatchMode`) inside `Capture`
    (instance_a.md sections 2.4, 5.1.4, 5.2, and 7.2.4; User's decision). Thus harness saves, clones, reads, casts,
    comparisons, `all_gather_object()`, and barriers never trigger false-positive IB30 warnings.
18. The links at instance_b.md:100 (instance_a.md section 2, item 1) change to instance_a.md sections 3 and 4. The link
    at instance_b.md:117 (instance_a.md section 4.3, the algorithm of the fidelity check) changes to instance_a.md
    section 7.2. RL100 has one fidelity check replay (item 3).
19. The cast of RL100 step 2 (IB18) keeps the sizes, the strides, the storage offsets and the storage sharing of the
    inputs, counted in elements (FD30.1). Write it in instance_b.md section 4, item 9.2.
    1. `Tensor.to()` for each tensor does not keep them. A probe with torch 2.13 on the CPU showed that
       `.to(torch.float32)` of a slice with the strides (8, 1) at the storage offset 10 gives the strides (4, 1) at the
       offset 0, and of an expanded tensor with the strides (0, 1) gives the strides (8, 1). Each call also makes its
       own storage, so the sharing is lost.
    2. Recommendation: for each storage of the restored inputs whose dtype the mantissa rule casts, cast the whole
       storage once (a 1-D view of `nbytes // element_size` elements, then `.to(reference_dtype)`), and rebuild each
       view of that storage on the result with `Tensor.set_()`, with the same storage offset, sizes and strides. A
       probe with torch 2.13 on the CPU kept the offset 10 and the strides (8, 1) of the slice, the strides (0, 1) of
       the expanded tensor, and the shared storage. After the read, each storage has one dtype, because the save puts
       the views of other dtypes on clones (instance_a.md section 5.3.5).
    3. The walk keeps one object for an object that the inputs contain several times (FD30.1), for example with a memo
       keyed by `id()`.
    4. The cast of a storage that has only a small view uses the device memory of the whole storage and of its cast
       copy. An out-of-memory error gives REPLAY_CAST_FAILED (RL100).
    5. The tensors that the cast makes have no alignment check (FD30.4; instance_a.md section 7.5). The contract of
       `cast_inputs_of_a()` (item 13.8) makes this possible: each tensor that the cast does not make stays the object of
       the read.
    6. Complex and neg-bit inputs (User's decision): `torch.complex32` is excluded from the permitted input dtypes
       (instance_a.md section 5.3.3), and `t.is_neg()` makes any input tensor UNSUPPORTED (instance_a.md section
       5.3.2.4). Thus `cast_inputs_of_a()` never receives `torch.complex32` or a `neg` view; for views rebuilt with
       `Tensor.set_()`, preserve `t.is_conj()` with `.conj()` and `torch.nn.Parameter` with `requires_grad` (plain
       `torch.Tensor.requires_grad` and `t.__dict__` are ignored; User's decision).

## checks.md

Coverage: TM10, TM20 (the check), TM30, TM35, PM40.5-PM40.6, PM50, PM60, HL150, TM60 and TM70 (what the test
function writes).

1. Section 3.7 refers to `index.md` section 6, which does not exist. TD10 and IA50 define the flags.
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 8 describes them.
2. Sections 2 and 3: the determinism policy, NON_DETERMINISTIC, REPLAY_MISMATCH and NOT_REACHED_IN_B. Use the
   fidelity check override flags (IA50, IA60, PM40.4, PM80). For a call that A dumped and B did not make, the
   requirements have CALL_A_NOT_FOUND (HLS17 row 26). For a call of B's final replay list that some rank of A did not
   dump or marked CASE_CALLS_MISMATCH, they have CALL_A_NOT_APPROPRIATE (HLS17 row 27). For a call whose replay of the
   inputs of A is missing after a crash or a hang, they have HLS17 row 6 (the instance_b.md section, item 12).
3. Section 1: the case state. The test function gets the results of the configuration fixture and the rank logs
   (TD40, PM20).
4. Section 2.6 and section 6.2: TM60 writes one record for each run of the test function that computed at
   least one metric value. A case without metric values writes nothing. TM70 gives the fields. There is one metrics
   file for each case (PI20.2.2).
5. Section 7: the states PASSED and FAILED. PI30: the `case=<case_id> pass=true` records and the deletion of the data
   files, but not with `--xdit_no_cache_passed`.
6. Section 4.2.2: the check of the names covers every output, also the non-tensor outputs
   (TM20). The names follow TM40.
7. Section 6.1: `record_property` is not in the requirements. Keep it or remove it.
8. Verify every code link again. Use the terms of index.md section 3 ("call identifier" instead of "call address";
   HANGED, not HUNG).
9. `harness.Tolerance` has the fields `abs` and `rel` (TM50, test_definition.md section 5.1);
   section 4.2.6 uses `tolerance.max_abs` and `tolerance.rel_l2`. A Python `float` output is compared as a
   0-dimensional floating-point tensor (TM10). The output names follow TM40: only dataclass instances that are not
   mappings have attribute names (test_definition.md section 5.2).
10. The comparison of a metric with its tolerance is strictly less: a metric passes only if it is below its tolerance
    (TM70, user decision 2026-12-01). Reason: a comparison with NaN is false, so a NaN metric fails. Do not use a negated
    comparison such as `not (metric > tolerance)`, which is true for NaN. A tolerance of 0 thus never passes; the user
    is responsible for it (test_definition.md section 5.1, item 4).
11. Output tensors are restricted by `is_supported_tensor()` (instance_a.md section 5.4.1) to exact `torch.Tensor` or
    `torch.nn.Parameter` that are strided, not nested, on `cpu` or `cuda`, not quantized, and not sub-byte integer
    dtypes (`int1`-`int7` and `uint1`-`uint7`), and `save_outputs()` also rejects `torch.float4_e2m1fn_x2` and `bits*`
    dtypes (User's decision). An output can still have a `float8` dtype. TM30 computes the metrics in float64. Say how
    the test function converts `float8` outputs, or what it does if a conversion fails.
12. The outputs that the test function compares
    ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 9): for each call and rank r,
    the outputs file of the capture of rank r of A (the second list of `files=` of its DUMPED record) and the outputs
    file of the replay of the inputs of A on rank r of B (`file=` of its REPLAYED record). The test function reads both
    with `read_outputs()` of `harness/data_files.py` (instance_a.md section 7.4.2), which gives a `dict` from the
    output names of TM40 to the leaves, on the CPU. This mapping does not keep container types or empty containers
    (`()`, `[]`, `{}`), so the structure of TM35 is the set of the output names, as in the fidelity check
    (instance_a.md section 7.7.3; User's decision). A read that fails while `TORCH_FORCE_WEIGHTS_ONLY_LOAD` has a value
    that torch reads as true raises an error that names the variable (instance_a.md section 7.4.4). Say what the test
    function does when a read fails.

## statuses.md

Coverage: HLS10-HLS40, PM10-PM50, PM70, PM80, PM85, PM90, IA60, HL50, HL60, UC2.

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
7. CASE_CALLS_MISMATCH is a call-level status, settled in A and in B (HLS15.1,
   HLS16, HLS17 row 20). CALL_A_NOT_FOUND is a call-level settled status of B (HLS17 row 26); the A in its name is not
   an instance suffix (HLS20). The case-level statuses are HLS17 rows 18, 19, 21 and 22 (PM40.2). HL50 also accepts a
   wrong attribution of a failure that comes from the comparison of the replay lists (RL80).
8. CALL_A_NOT_APPROPRIATE is a call-level settled status of B (HLS16, HLS17 row 27; User's decision). The A in its
   name is not an instance suffix (HLS20). A rank writes it directly after the status of the fidelity check of a call
   in B's final replay list that is excluded from B's list of A's calls because on some rank of A the call has no
   DUMPED record or has a CASE_CALLS_MISMATCH record (HLS16.3). CALL_A_NOT_APPROPRIATE settles the call.
9. phase=cleanup (RL125) comes after phase=replay and after a barrier of all ranks. When phase=replay ends normally, no
   call is pending, and the barrier makes sure that each rank logged its last status of phase=replay. Thus a crash or a
   hang in phase=cleanup adds the instance-level CRASHED or HANGED (TD120.2; instance_a.md section 8.4), and adds a
   call-level status only to an open call from a caught non-`Exception` `BaseException` (instance_a.md section 8.4.2).
   The instance-level status gives no outcome by itself, and PM85 gives a warning.
10. Add the warnings of PM85: one warning for each instance of the configuration whose rank logs have the
    instance-level CRASHED or HANGED, whatever the pytest outcome is, also in a rerun. The message names the instance,
    the status, its reason, and the last `phase=` record of each rank.
11. Add the warnings of PM90. The rank writes the warnings of a call (FD30.4, FD30.5) into the field `warnings=` of the
    next status record of the call (FD30.6). A warning gives no status and no outcome. The warnings that a rank has not
    written when it ends early are lost, because the next record of the call is then a record of the launcher
    (TD120).
12. [instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 10 lists the statuses that a
    rank writes, with the sections that write them. The launcher writes HLS17 rows 16, 17, 21, 22, 24 and 25. Refer to
    that section in place of a second list of the statuses of the ranks.

## processes.md

Coverage: HL120, HL130 (the child processes), TD100 (the enforcement), TD110, TD120, TD125, TD130, TD140, TD150, RL10
(what the launcher does with the rank logs), RL70 (how the launcher computes the duration).

1. Section 1.4: N and the torchrun options follow HL120 (item 9). The xDiT guard handles a mismatch of N with the
   parallel degrees (instance_a.md section 3.3, item 3).
2. Section 3.1: `conftest.py` sets `HSA_DISABLE_COREDUMP_ON_EXCEPTION`. TD130: the launcher sets it when it is
   not defined. For B, the launcher also sets `PYTORCH_ALLOC_CONF=expandable_segments:True` when none of
   `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_HIP_ALLOC_CONF` is defined.
3. Section 4: the deadlines follow TD100 (phases, calls, time since the last record) and `duration_excluded` (RL70).
4. Section 5: progress files. Use the rank logs (RL10, RL20).
5. Section 6: every exception ends the instance as ERROR. IA80, RL60 and RL65: an exception of a call is a status of
   the call. Other exceptions end the instance as a crash. instance_a.md section 2.7 describes the exceptions and the
   exit codes of a rank; section 6 refers to it.
6. Sections 2 and 7: the attribution follows TD120 and TD125. The processing after the end follows RL10 (world sizes,
   created logs, `started=false`), TD140 and TD150.
7. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3.
8. `harness.Deadlines` ([test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md)
   section 6) has the fields `loading`, `run`, `after_run`, `cleanup`, `call` and `since_last_record`, with separate
   values for A and B. The decorator checks `num_gpus` during collection (test_definition.md section 3.1, item 4.5), so
   the launcher gets it absent, `None`, or a positive `int`. Mark the option `--nproc_per_node=<num_gpus>` as **Shared
   with CI** ([future_work/ci_refactoring.md](../../../xDiT/tests/component/_specification/future_work/ci_refactoring.md),
   section 2, item 5).
9. The launcher steps of HL120 (test_definition.md section 3.1, items 4.3, 5.5, 6 and 7):
   1. The xDiT settings of an instance go from the configuration fixture to the launcher as strict JSON
      (`allow_nan=False`, HL160, no float-string decoding; User's decision). The decorator permits only JSON types and
      finite floats in `args` (test_definition.md section 3.1.4.3).
   2. The launcher builds the arguments of `xdit` with the shared flag builder: `--nproc_per_node=<num_gpus>` if the
      field is set, then the flags of TD50. Mark the flag builder **Shared with CI**
      ([future_work/ci_refactoring.md](../../../xDiT/tests/component/_specification/future_work/ci_refactoring.md),
      section 2, items 4 and 5).
   3. Then it runs the steps of `main()` of `xfuser/cli.py`
      ([cli.py:181-197](../../../xDiT/xfuser/cli.py#L181-L197)) with the functions of `cli.py`:
      `_launcher_parser().parse_args()`, `extract_torchrun_args()`, `_shortened_launcher_flag()`, and
      `get_nproc_per_node()` if no argument sets `--nproc_per_node`. `extract_torchrun_args()` keeps the last value
      of an option ([cli.py:114-141](../../../xDiT/xfuser/cli.py#L114-L141)), so an `args` key `nproc_per_node`
      overrides `num_gpus`.
   4. Mark these lines of the launcher as a copy of the order of the steps of `main()`. The refactor of `cli.py`
      removes the copy (the future_work/index.md section, item 12).
   5. The checks of the harness (HL120): N is `int()` of the last value of `--nproc_per_node` and is at least 1,
      `int()` of the value of `--nnodes` is 1, and `int()` of the value of `--node_rank` is 0.
      The strings that torchrun maps to a device count, for example `auto`, `cpu`, `gpu` and `xpu`
      (`determine_local_world_size()` of `torch.distributed.run`, torch 2.13), are errors.
   6. Every error of these steps is a launcher failure (TD140), also the `SystemExit` of a parse error, and the
      `SystemExit(0)` of `help: true` in `args`. Its message must reach the user.
   7. The torchrun options go to torchrun as `main()` gives them
      ([cli.py:202-213](../../../xDiT/xfuser/cli.py#L202-L213)). The runner flags go to the ranks in the rank input
      (instance_a.md section 2.2).
10. TD120.2.3: condition (a) names only NOT_REACHED and UNRESOLVABLE_PATH.
    CASE_CALLS_MISMATCH is a call-level status, so one case can have calls with CASE_CALLS_MISMATCH and pending calls
    at the same time. After a crash or a hang, such a case gets FAILED_TO_START when conditions (b) and (c) hold.
11. The command of the ranks: `[sys.executable, "-m", "torch.distributed.run", <the torchrun options as in
    cli.py:206-210>, "-m", "harness.instance_rank", <the $-escaped rank input>]` (instance_a.md sections 2.2 and 2.3).
    Because `torchrun` runs `macros.substitute()` (`string.Template.safe_substitute(local_rank=...)`) on every worker
    CLI argument, the launcher escapes every `$` in the serialized rank input JSON to `$$` when building this command
    (User's decision). The package `harness` must be importable in the ranks, from the working directory or from
    `PYTHONPATH`. The launcher prints the command.
    1. If `PYTHONOPTIMIZE` is set to a non-empty value that does not parse as integer `0` in the environment of the
       launcher, the launcher fails (TD140) with a message that names the variable. Reason: the variable reaches the
       ranks through torchrun and removes the `assert` statements with which xDiT checks N (instance_a.md section
       3.3.3.1). The launcher does not remove the variable (User's decision). Empty string and integer `0` are allowed
       because CPython keeps `__debug__ == True` for them, matching `PET_*` and `TORCH_FORCE_WEIGHTS_ONLY_LOAD`.
    2. A `-O` option of the Python of the launcher needs no check: torchrun starts each rank with
       `os.getenv("PYTHON_EXEC", sys.executable)` and without the options of its own interpreter
       (`torch.distributed.run`, torch 2.13).
    3. Pre-launch rank-log check (RL10, TD140; User's decision): before starting torchrun, the launcher checks that no
       `<instance>_rank_*.jsonl` file already exists in `config_dir`; if any exists, the launcher fails with a nonzero
       exit code and prints the reason to stderr (preventing stale `finished=true` or instance-level `UNSUPPORTED` logs
       from triggering TD120.3/TD120.1).
12. The launcher builds the rank input (instance_a.md section 2.2) with `RankInput.to_json()` of
    `harness/rank_input.py` (instance_a.md section 2.3), then escapes `$` to `$$` strictly on the torchrun command line.
    Define the input of the launcher: the instance, `config_dir`, the xDiT settings of the instance, `expected_flags`,
    `expected_fields`, the selected cases, the deadlines, and in B the field `reference`.
13. The exit codes and UNSUPPORTED tie-breaking. The launcher sees only the exit code of torchrun, and torchrun stops
    the other ranks when one rank fails. Item 11.3 prevents stale rank logs before launch; if a parallel session creates
    a rank log before a rank opens it, `open(path, "x")` fails and the rank exits with code 1 without writing to the
    file (instance_a.md sections 2.5.1.1 and 2.7). For TD120.1, if multiple ranks wrote instance-level
    `status=UNSUPPORTED` with different reasons, pick the reason deterministically from the lowest-numbered rank that
    logged it (instance_a.md section 3.4.4).
14. The end of an instance:
    1. TD120.3: if each of the N rank logs has `finished=true`, the instance ended normally, also when a rank then
       exits with a nonzero code or the launcher kills it.
    2. A rank that does not exit after `finished=true` is killed after the deadline of TD100.4.
    3. The deadline `cleanup` applies to phase=cleanup (RL125, instance_a.md section 8).
    4. A phase deadline of TD100.1 and TD100.2 ends at the next `phase=` record or at `finished=true`. After
       `finished=true`, only TD100.4 applies (TD100).
    5. The barrier at the end of phase=replay (RL125, instance_a.md section 8, item 1) comes before the record
       `phase=cleanup`, so TD100.4 applies while a rank waits in it.
15. After a kill, the last line of a rank log can have no `\n`. The launcher starts its own records on a new line, and
    it does not read a line without `\n` as a record.
16. The variable `XDITTEST_RUNNER_FACTORY` goes through the launcher and torchrun to the ranks without a change
    (instance_a.md section 2.2, item 6).
17. torchrun reads its options also from the environment variables `PET_<option>` (the actions `env` and `check_env`
    of `torch.distributed.argparse_util`, torch 2.13). Two of them change behavior that the harness relies on:
    1. `PET_MAX_RESTARTS` greater than 0 makes torchrun restart the ranks after a failure, in place of stopping them
       (instance_a.md section 2.7, item 4);
    2. `PET_VIRTUAL_LOCAL_RANK` sets `LOCAL_RANK` to 0 on each rank, so all ranks use the same rank log name
       (instance_a.md section 2.2, item 5).

    User decisions: the launcher fails (TD140) instead of removing the variable (as for `PYTHONOPTIMIZE`, item 11.1)
    when `PET_VIRTUAL_LOCAL_RANK` or `PET_MAX_RESTARTS` is set and `int()` does not read its value as 0. Like
    `PYTHONOPTIMIZE`, these variables allow values that `int()` reads as 0 (while rejecting empty or non-integer
    values). The message names the variable.
    torchrun reads both variables with `int()`, so it also fails on a value that `int()` rejects, but its message does
    not name the rule of the harness. Reasons: items 17.1 and 17.2. Without the check of `PET_VIRTUAL_LOCAL_RANK`, all
    ranks but one fail to create the rank log, and the reason of the crash does not name the variable.
18. The launcher checks the size of the `$`-escaped rank input (item 11): encoded as UTF-8, with its terminating NUL
    byte, it must not be longer than `MAX_ARG_STRLEN` (instance_a.md section 2.2.2; User's decision). A longer rank
    input is a launcher failure (TD140), because the start of the rank would fail with `E2BIG`.
19. N of A and of B. IB10 and HL120 require the same N for A and B. Each launcher computes N from the flags of its own
    instance, and B changes only the settings of layer 3 (test_definition.md section 3.2). Recommendation: the
    launcher of B compares its N with the `world_size` of rank 0 of A, and a difference is a launcher failure
    (TD140). Ask the user.
20. xDiT initializes the default NCCL process group without a `timeout`
    ([parallel_state.py:278-283](../../../xDiT/xfuser/core/distributed/parallel_state.py#L278-L283)), so PyTorch's
    `default_pg_nccl_timeout` (10 minutes in torch 2.13) applies, and `ProcessGroupNCCL::barrier()` ignores
    `BarrierOptions.timeout`
    ([torch-nccl-barrier-timeout.md](../../../xDiT/tests/component/_specification/_notes/torch-nccl-barrier-timeout.md)).
    If a barrier or collective waits longer than 10 minutes (for example under B's 20-minute `run` deadline or A's
    `duration_excluded`), the NCCL watchdog aborts waiting ranks as CRASHED instead of HANGED. Document this as a
    version-1 limitation (instance_a.md section 6.5.3; User's decision).
21. When no argument sets `--master_port`, the launcher gives torchrun the default port 29500 of `xdit`
    ([cli.py:23](../../../xDiT/xfuser/cli.py#L23-L23)). Two instances on one node at the same time collide, and
    torchrun fails. This is the responsibility of the user, as for other parallel sessions (FD10; user decision,
    2026-12-07). Document it.
22. The launcher prints the reason of a nonzero exit to stderr (TD140). The configuration fixture puts it into the
    message of the error of PM10 rule 1 (the pytest_integration.md section, item 10).
23. `duration_excluded` (RL70; [instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section
    5.7) counts only the saves of the capture. The counter grows only when a save ends, so the deadline `run` still
    applies to a rank that hangs in a save. The launcher sees the duration of a save of the inputs only in the next
    record of the rank. The deadline `call` (TD100.3) runs from ABOUT_TO_START to the record that ends the call. Thus it
    includes the saves and the synchronization of the device of RL65.1. It does not include the synchronization of
    RL65.3, which comes before ABOUT_TO_START, nor the synchronization of RL65.2, which comes after CALL_EXCEPTION
    (instance_a.md section 5.6). Describe the computation of the duration of phase=run with these facts.
24. `TORCH_FORCE_WEIGHTS_ONLY_LOAD`: if `forced_weights_only_value(os.environ)` of `harness/weights_only_env.py`
    ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 7.4.5) returns a value, the
    launcher fails (TD140) with a message that names the variable and its value (user decision, 2026-12-09). Reason:
    torch then reads the data files with `weights_only=True`
    ([serialization.py:1479-1494](../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1479-L1494),
    torch 2.13), so the reads of phase=replay can fail with FIDELITY_READ_FAILED or REPLAY_READ_FAILED after a full run
    of the instance. Unlike `PYTHONOPTIMIZE` (item 11.1), the launcher rejects only the values that torch reads as true:
    `1`, `y`, `yes` and `true`, also with upper-case letters.
25. phase=after_run ends with a barrier of all ranks before `phase=replay`, still under the `after_run` deadline
    (RL80, RL90; instance_a.md section 6; User's decision). phase=replay has no phase deadline (TD100.1, TD100.2). The
    deadline `call` (TD100.3) runs from PRE_FIDELITY or PRE_REPLAY to the record that ends the procedure of the call.
    TD100.4 applies to all other steps, also to the synchronization of RL65.2 and the barriers of RL100 steps 3 and 5
    after a failure status, to CALL_A_NOT_APPROPRIATE and to the deletions of RL120
    ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 7). Describe the enforcement of
    the deadlines in phase=after_run and phase=replay with these facts.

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
6. Collection: test_definition.md section 1.9 lists all errors during collection (among them
   TD20, TD30, HL120, TD70, TD80, CP60, CP140 and FD40), and section 7.4 describes the TD70 checks, also the checks in
   `pytest_generate_tests()` (the module and the name of the class node). Refer to these sections instead of a second
   list. The harness plugin empties the TD70 registry in `pytest_configure` (test_definition.md section 7, item 4.1).
7. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3.
8. The configuration fixture makes the fields `expected_flags` and `expected_fields` of the rank input
   ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) sections 2.2 and 3.4.3) in the same code
   that applies layers 2 and 3 of test_definition.md section 3.2: `expected_flags` with the shared flag builder, from
   `--model <model>` and the keys that layers 2 and 3 set; `expected_fields` with the argparse `dest` names of the
   settings that layers 2 and 3 set or remove. It gives the launcher the xDiT settings of the instance, `expected_flags`,
   `expected_fields`, and in B the field `reference` (the processes.md section, item 12).
9. The case fixture issues the warnings of PM85 together with those of PM80: one warning for each instance of the
   configuration whose rank logs have the instance-level CRASHED or HANGED, whatever the pytest outcome is, also in a
   rerun.
10. If the launcher exits with a nonzero code, the configuration fixture puts the reason that the launcher prints to
    stderr into the message of the error of PM10 rule 1 (TD140).
11. `harness/__init__.py` exports its public names lazily and imports no harness module, no torch, no xfuser and no
    pytest at module level (test_definition.md section 1.3). The modules of the fixtures and of `test_c` can import
    pytest and torch at module level, because `harness/__init__.py` imports them only at the first access to a public
    name. The module of the decorator, and the modules that it imports at module level, import no torch and no xfuser,
    because the decorator runs during collection (test_definition.md sections 1.8 and 4). The decorator therefore
    attaches the fixtures and `test_c` without an import of torch at collection time, for example with functions that
    import the torch modules inside their bodies.
12. The case fixture issues the warnings of PM90 together with those of PM80 and PM85: one warning for each call,
    instance and warning text in the `warnings=` fields (FD30.6) of the records of the call, whatever the pytest
    outcome is, also in a rerun. The message names the call identifier, the instance, the ranks whose records have the
    text, and the text.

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
5. Section 7: the data files follow FD30: `torch.save()` and `torch.load()` with `weights_only=False`, without
   safetensors and without JSON. HL160 does not apply to the data files, because they are not JSON.
6. Section 8: the files that stay follow PI30, RL120 and TD150.
7. Section 9: one metrics file for each case at `<xdit_metrics_dir>/<configuration_name>/<F(case_id)>.jsonl`, with
   one record for each run of the test function that computed a metric value (TM60, TM70, PI20.2.2).
8. Use the terms of index.md section 3 ("call identifier", "rerun", "rank log").
9. TM40:
   [test_definition.md](../../../xDiT/tests/component/_specification/test_definition.md) section 5.2 gives the order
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

   Recommendation: item 9.2, because the checks use only the names and the leaves (TM10, TM20). Per user decision
   (2026-12-09), neither the fidelity check (instance_a.md section 7.7.3) nor the test function (the checks.md section,
   item 12) compares the types of the containers, and `read_outputs()` always returns the flat mapping of item 9.2
   (item 18).
10. Component paths can contain characters other than ASCII: a name is any Python identifier in NFKC form (CP30), so
    the `case=` and `call=` fields and the `element=` and `cases=` fields of the CP85.6 records can contain them. Say
    how the records are written: with `ensure_ascii=True` (the default of `json.dumps`, as in the example of HL160),
    a `grep` for the raw text in a rank log finds nothing; with `ensure_ascii=False`, the files must be opened with
    `encoding="utf-8"`. The fields with free text can also contain such characters: `flags`, `exception`, `traceback`,
    `reason` and `runner_factory` (instance_a.md section 2.6, item 2).
11. HL160 (User's decision): all JSON writes use strict JSON (`json.dumps(..., allow_nan=False)`). Encoding non-finite
    floats to `"NaN"`, `"Infinity"`, and `"-Infinity"` on write and decoding those strings back to `float` on read
    applies **only** to float-typed metric value fields in TM70 metrics files, never to string fields, rank logs
    (`duration_excluded` is a finite `float`), `RankInput`, or xDiT settings JSON. Thus string fields such as
    `config_name`, `case`, `call`, `flags`, `runner_factory`, and `yaml_entry` have no `"NaN"`/`"Infinity"` string bans.
12. TD75 and RL100 step 1: in B, the rank logs one field `file=` for the outputs of a replay of the inputs of A. Thus
    the outputs of one call are one data file, although TD75.4 permits several files for one call identifier. Define
    three content identifiers:
    1. the inputs file: the arguments, the random-number states and the data pointers of the inputs
       (instance_a.md section 5.3.1 gives the reasons for one file);
    2. the outputs file of the capture (instance_a.md section 5.4);
    3. in B, the outputs file of the replay of the inputs of A (RL100 step 1). It must differ from item 12.2, because
       a rank of B writes both files for one call identifier, and `dumped_call_settled()` deletes the files of the
       DUMPED record (RL120; instance_a.md section 2.4), while the test function still needs the outputs of the
       replay (TM10). Its content identifier must not be longer, in bytes, than the one of item 12.2. Then the check of
       FD40 in RL60 step 2 (instance_a.md section 5.3.2.1), which checks the basename of item 12.2 for the same call
       identifier in B, also covers the basename of this file. Otherwise a basename that is too long shows only as
       REPLAY_WRITE_FAILED in phase=replay. instance_a.md section 7.2.1 relies on this rule and does not check the
       basename in phase=replay.
13. FD30.3: list the types that the inputs can contain. `torch.save()` must be able to save each type, and the cast of
    B must be able to find each tensor in it (the instance_b.md section, item 19).
    1. Both inputs and outputs use `is_supported_tensor(value)` of `harness/data_files.py` (instance_a.md section
       5.4.1): `type(value) in (torch.Tensor, torch.nn.Parameter)`, `value.layout == torch.strided`,
       `not value.is_nested`, `value.device.type in ("cpu", "cuda")`, `not value.is_quantized`, and `value.dtype` not
       in `torch.int1`-`torch.int7` / `torch.uint1`-`torch.uint7` (User's decision). A probe with torch 2.13 showed that
       a nested tensor made with `layout=torch.strided` has the layout `torch.strided`, so the layout check alone does
       not reject it. `save_inputs()` additionally rejects `t.is_neg()`, `t.untyped_storage().nbytes() %
       t.element_size() != 0`, and dtypes outside instance_a.md section 5.3.3 (excluding `torch.complex32`);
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
       arbitrary unknown container subclasses) and their exact container+tensor memoized rebuild rules for instance_a.md
       section 5.3.5.3, with active-ancestor cycle detection and dataclass `AttributeError` rejection (User's decision).
    4. The walk also checks the dtypes of instance_a.md section 5.3.3, and names the inputs with the syntax of
       instance_a.md section 5.3.7 (requiring `str` mapping keys to match TM40 naming deterministically).
14. The records of the rank program (instance_a.md section 2.6.2) use these fields: `started`, `world_size`,
    `runner_factory`, `phase`, `flags`, the instance-level `status` and `reason`, `exception`, `traceback`, `finished`,
    and `duration_excluded` (finite `float`, starting at `0.0`; instance_a.md section 2.5.4). Name the field of the
    timestamp (RL10). Rank logs and `RankInput` use strict JSON (`allow_nan=False`, HL160, no float-string decoding;
    exact `str` dict keys and exact built-in value types; instance_a.md sections 2.2 and 2.5.6; User's decision). The
    module of the encoding imports no torch at module level (instance_a.md section 2.3.3), so it is not the module of
    the serializer of FD30.
15. The link at files.md:104 (instance_a.md section 3, for an object that the serializer cannot save) changes to
    instance_a.md section 5, where the capture is.
16. After a kill, the last line of a rank log can have no `\n`, and the launcher starts its records on a new line (the
    processes.md section, item 15). The line of the rank then ends with `\n` but is not a valid record. Define how the
    shared rank-log reader treats it so the launcher, the pytest part, and `InstanceB.after_run_shared()` (which reads
    rank r of A in phase=after_run after a killed A under TD115; instance_a.md section 6.4.1.2) all skip that
    launcher-terminated truncated line while still raising on missing files, I/O errors, or unexpected corrupt records.
    One reader of the rank logs serves the launcher, the pytest part and `InstanceB`. Its module imports no torch at
    module level, as the module of the encoding (item 14), because `harness/instance_b.py` uses it (instance_a.md
    section 2.3.3).
17. The field `warnings=` (FD30.6): a list of `str` on a status record of a call. Add it to the fields of the records.
    Recommendation, Not confirmed: a record without warnings has no field `warnings=`, so that most records stay
    short.
18. The module `harness/data_files.py` (instance_a.md sections 2.3, 5.3, 5.4 and 7.4-7.7): `save_inputs(path, args,
    kwargs, rng_states) -> list[str]`, `save_outputs(path, result)`, the exception `UnsupportedData(reason)`,
    `is_supported_tensor(t)` (section 5.4.1), `read_inputs(path, *, cpu_mode=None) -> ReadInputs` and
    `read_outputs(path) -> dict[str, object]` (section 7.4, validating `data_ptrs`, `rng_states`, and output leaves in
    step 2), `alignment_warnings(read, args, kwargs) -> list[str]` (section 7.5) and
    `compare_outputs(expected, result) -> list[str]` (section 7.7). The reads call `torch.load()` with
    `weights_only=False` through one helper. `read_inputs()` gives no `map_location`, and `read_outputs()` gives
    `map_location="cpu"`. `read_outputs()` returns the flat mapping of item 9.2. Describe the format of the inputs file
    (the arguments, the random-number states of instance_a.md section 2.8.3.1, and the data pointers with the names of
    the inputs, instance_a.md section 5.3.6) and of the outputs file (item 9). Both files are opened with `"xb"` and
    unlink newly created partial files on write failure (instance_a.md sections 5.3.8 and 5.4.2). In `save_outputs()`,
    each output tensor is detached/moved to plain CPU `torch.Tensor` and cloned on CPU when oversized, non-divisible
    (`nbytes % element_size != 0`), or sharing `data_ptr()` with another output tensor of a different dtype
    (instance_a.md section 5.4.2; User's decision).
19. The record fields of instance_a.md section 5: `case=` and `call=`; `files=`, a list of two lists of basenames, the
    inputs file and the outputs file (RL60.1); `reason=` of UNRESOLVABLE_PATH, UNSUPPORTED and CALL_EXCEPTION;
    `traceback=` of CALL_EXCEPTION and of an UNSUPPORTED record from an exception that is not a problem of the data
    (instance_a.md sections 5.5.2 and 5.5.3); `warnings=` (item 17); and the fields `call_rule`,
    `mechanism`, `element` and `cases` of the CP85.6 records (component_paths.md section 5.6). Add them to the fields
    of the records (item 14).
20. The records of instance_a.md section 6: `status=NOT_REACHED case=<case_id>`; `status=CASE_CALLS_MISMATCH
    case=<case_id> call=<call_id>`, with `reason=` only on the mark of the current call of the rank (instance_a.md
    section 6.3); and `status=CALL_A_NOT_FOUND case=<case_id> call=<call_id>`. For the field `warnings=`, the call
    records follow item 17 for a record without warnings (instance_a.md section 6.1.9). Add them to the fields of the
    records (item 14).
21. The records of instance_a.md section 7: PRE_FIDELITY; PRE_REPLAY and REPLAYED with `file=<basename>`, the basename
    of the outputs file of item 12.3; FIDELITY_PASSED; FIDELITY_FAILED with `reason=`, the texts of the differences
    joined by `; ` (instance_a.md section 7.7.5); the failure statuses with `reason=<type>: <message>` and
    `traceback=` (instance_a.md section 7.3.2); and CALL_A_NOT_APPROPRIATE with `reason=`, which names the ranks of A
    without DUMPED and/or with CASE_CALLS_MISMATCH (instance_a.md section 7.1.1.1; User's decision). The record that
    ends the procedure of a call carries its warnings, and the other call records follow item 17 for a record without
    warnings (instance_a.md section 7.2.8). Add them to the fields of the records (item 14).

## unsupported.md

Coverage: TD200, IB80 (the backends of B), RL40, RL60 (UNSUPPORTED calls), FD30.3 (the types of the inputs), FD40
(data file names longer than 255 bytes), TM40 (mappings with keys that are not strings).

1. Section 1: TD200 lists step caching, per-step stateful schedules or permutations (hybrid schedules,
   `solattn_beta_schedule`, `use_sparseattn_head_balance` and its deprecated alias `use_spargeattn_head_balance`), and
   the profiler (`profile`) (User's decision). VSA (`Sparsity.VSA`), H3 (`Sparsity.H3`, including `TRITON_VSA_H3` and
   `FLEX_VSA_H3`), PipeFusion, FSDP, `--enable_group_cpu_offload`, and `--enable_sequential_cpu_offload` stay
   UNSUPPORTED in version 1, only in the specification (User's decision). Do not add version-1-only items to the
   requirements: the requirements are not the place for information that is specific to an implementation version.
2. Section 1: the rank detects unsupported configurations in phase=initialization in two stages (RL40, TD200, IB80;
   instance_a.md sections 3.3 and 3.4; User's decision): pre-build directly after `parse_flags()` (expected settings,
   explicit IB80 backends, and explicit unsupported flags) and post-build after `build_runner()` (for model-applied
   defaults and `gemm_config`-derived schedules). It writes the instance-level UNSUPPORTED and exits, and the launcher
   appends the case statuses (TD120.1). In version 1, these cases get the outcome error (PM20), not skipped. B does not
   start, because A has no DUMPED call (TD115).
3. Section 2: UNSUPPORTED applies to one call, not to one case (RL60).
   [instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 5.5.1 lists all conditions: a
   data file name longer than 255 bytes (FD40), an unsupported input type / cyclic container / uninitialized dataclass
   field (FD30.3, item 4), an input dtype outside section 5.3.3 (`torch.complex32` excluded), any input with
   `t.is_neg()`, any input with `nbytes % element_size != 0`, a failed clone or failed write, a TM40 output rejection
   (non-`str` mapping key, unsupported value, cyclic container, or uninitialized dataclass field), an output tensor
   failing `is_supported_tensor()` (not exact `torch.Tensor`/`torch.nn.Parameter`, nested, non-strided, not `cpu`/`cuda`,
   quantized, or `int1`-`int7`/`uint1`-`uint7`), or an output tensor with dtype `torch.float4_e2m1fn_x2` or `bits*`
   (User's decision). Refer to instance_a.md section 5.5.1 instead of a second copy.
4. Section 2, item 2: a call is UNSUPPORTED when its inputs contain a value that FD30.3 does not permit (the files.md
   section, item 13), for example an `nn.Module` (a diffusers attention processor gets one, component_paths.md section
   1.1), a tensor subclass other than `nn.Parameter`, a sparse or a nested tensor, or a tensor on a device other than
   `cpu` and `cuda`. The item has no future-work entry yet
   ([bugs.md:51](../../../xDiT/tests/component/bugs.md#L51-L51)); the future_work/index.md section, item 7, adds it.
5. Verify every code link again at xDiT commit `cfaab4d`.
6. Section 1: an instance is also UNSUPPORTED when a forced setting of TD90, or in B a setting of B (IB10, IB80), does
   not take effect after the parse, for example because of an `args` key with `-` in place of `_` (test_definition.md
   section 3.2.4; RL40). This runs in the pre-build check directly after `parse_flags()` (instance_a.md section 3.4.1).
7. Section 1: the post-build detection reads `runner.config` after the build of the runner (instance_a.md sections 3.3
   and 3.4.2) in addition to the pre-build check on parsed flags (section 3.4.1), because three steps of xDiT change
   settings after the parse:
   1. `xFuserArgs.__post_init__()` ([args.py:411](../../../xDiT/xfuser/config/args.py#L411-L411)) sets `cache_method`
      from `use_fbcache` and `use_teacache` ([args.py:468-482](../../../xDiT/xfuser/config/args.py#L468-L482)).
   2. Through `_resolve_gemm_quantization()` ([args.py:466](../../../xDiT/xfuser/config/args.py#L466-L466)), it also
      sets `use_hybrid_gemm_schedule` from the `hybrid_gemm_schedule` of a `gemm_config` file
      ([args.py:651-662](../../../xDiT/xfuser/config/args.py#L651-L662)).
   3. The constructor of the runner model applies the defaults of the model, for example the default attention backend
      ([base_model.py:792-803](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L792-L803)).

   The link to args.py:552-561 in section 1 is outdated.
8. Section 1: the condition `profile` is `profile` set to true (TD200).
9. Section 1: `TRITON_VSA_H3`, the default attention backend of FastH3
   ([minimax_h3.py:1102](../../../xDiT/xfuser/model_executor/models/runner_models/minimax_h3.py#L1102-L1102)), declares
   `Sparsity.H3` ([spec.py:29-36](../../../xDiT/xfuser/core/attention/backends/vsa_h3/spec.py#L29-L36)). Both
   `Sparsity.VSA` and `Sparsity.H3` (`TRITON_VSA_H3`, `FLEX_VSA_H3`) are UNSUPPORTED in version 1 (User's decision).
10. The conditions for VSA/H3 and IB80 need the `Spec` of each selected attention backend, and the attention registry
    imports torch. `pre_build_unsupported_reasons()` and `unsupported_reasons()` of `support.py` are pure functions
    without xDiT (instance_a.md section 2.3), so `xdit_runner.py` builds `SupportFacts` (instance_a.md section 3.4.2.2)
    for both `support.py` and `instance_b.py`. For each condition, list the field of `actual`/`runner.config` or the
    `SupportFacts` field that shows it.
11. Because explicit CLI unsupported flags (including `--cache_method`, `--use_teacache`, `--use_fbcache`) and expected
    settings are now checked in the pre-build stage before `build_runner()` (instance_a.md section 3.4.1; User's
    decision), `build_runner()` can reject a configuration before the post-build check only when the unsupported
    setting is derived from inside a `gemm_config` file or when the configuration is invalid in xDiT itself. Such a
    configuration ends as a crash (IA80), not as UNSUPPORTED; the user is responsible for it (TD200; instance_a.md
    section 3.3.4.3).

## xdit_changes.md

Coverage: HL90, the xDiT interfaces that the harness uses.

1. Section 1.1: "It adds hooks and instance-attribute wrappers". CP85 also swaps the class of single objects
   (CP85.2) and replaces attributes with wrappers (CP85.3).
2. Section 1.2: the open question is closed. IB80 makes `sdpa_efficient` the default
   self-attention backend of B. Without a cross-attention backend parameter of B, B removes `cross_attention_backend`
   from its xDiT settings, so xDiT uses the self-attention backend of B also for cross-attention.
3. Section 1.3: ERROR_B does not exist. B ends as a crash (IA80, TD120) or is UNSUPPORTED (IB80).
4. Section 2: add `get_nproc_per_node()`, `extract_torchrun_args()` and `TORCHRUN_ARGS` of `cli.py` (HL120), and the
   checks of the parallel configurations that `create_config()` builds, which reject an N that does not match the
   parallel degrees: the sub-configurations of `ParallelConfig` and `ParallelConfig` itself (instance_a.md section 3.3.3).
   Item 6 gives the private functions of `cli.py`.
5. Verify every code link again at xDiT commit `cfaab4d`.
6. Section 2: the launcher of the harness uses the private functions `_launcher_parser()` and
   `_shortened_launcher_flag()` of `xfuser/cli.py` (HL120; test_definition.md section 3.1.5.5 and 3.1.6.4). In
   version 1, the steps of `main()` ([cli.py:181-197](../../../xDiT/xfuser/cli.py#L181-L197)) stay in `main()` (HL90),
   and the launcher copies their order (the future_work/index.md section, item 12).
7. Section 2: the interfaces of xDiT that the rank program uses (instance_a.md sections 2.2, 3 and 4):
   `setup_logging()` of `xfuser/runner.py`, `FlexibleArgumentParser`, `xFuserArgs.add_runner_args()`,
   `xFuserModelRunner` with `config`, `model`, `print_args()`, `preprocess_args()`, `initialize()`, `run()` and
   `cleanup()`, the fields of `xFuserArgs` that the support check reads (unsupported.md), and the attention backend
   registry and `Spec` interface in `xfuser/core/attention/registry.py` (`Sparsity`, fallback, vendor packages) used by
   `xdit_runner.py` to build `SupportFacts`.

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
3. Section 2.7: the determinism policy and `instance_a.md` section 4.3. Use the fidelity check override flag (IA50)
   and the one fidelity check replay of RL100
   ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 7).
4. Section 2.16: the safety guards of files.md section 6, and the cleaning "only when every recorded case passed".
   Use PI40 and PI60. There is no lock (FD10).
5. Section 2.19: ERROR_B does not exist. An exception during the initialization ends B as a crash (IA80, TD120).
6. Section 2.4: B has the default `sdpa_efficient` (IB80). Check the motivation of the item again.
7. Add items for the limitations that have no item yet: components that run on some ranks only (HL10), several nodes
   (HL120), the same replay lists that do not guarantee the same code in the calls (RL80), a case that gets
   CASE_CALLS_MISMATCH only because another rank has a call of another case as its current call (RL80, HL50),
   general protection of B against lossy features (IB15),
   recorded warnings of the dtype audit (IB30), deadlines that include file operations (TD100.3, RL70),
   failures on some ranks during the replays (RL100), the storage sharing between the inputs and objects that are not
   inputs (FD30.7), the restore of objects of the model by reference, for example the module that a diffusers attention
   processor gets as `attn` (FD30.3),    the other types of the inputs that FD30.3 does not permit (unsupported.md section 2), an exact restore of the memory
   sharing of FD30.5 (views of one storage with different dtypes, and storages that overlap), the 10-minute default
   NCCL process-group timeout ceiling on harness barriers (instance_a.md section 6.5.3; User's decision), autograd mode
   changes inside `run()` and inference-tensor mutation during replay (instance_a.md section 7.8.4), the RL65 device
   synchronization limitation (point-to-point communication deadlock and out-of-stream SDMA peer copies; instance_a.md
   section 5.6.1), and the module that raises again the exception that its caller
   handles ([component_paths.md](../../../xDiT/tests/component/_specification/component_paths.md) section 5.2.6). A
   possible solution for the last one: the pre-hook also stores the `__traceback__` of the exception. A probe with
   torch 2.13 and Python 3.12 showed that a raise inside the module replaces this object, and that a module that
   returns keeps it. This changes CP85.1.2. Check each against the existing items first. index.md section 2.3.12 says
   that this file lists the future work for the limitations of version 1.
   After you add the items of the limitations of RL80 and the NCCL timeout, link them from
   [instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 6.5. After you add the items of
   the failures on some ranks during the replays (RL100), storage sharing of FD30.7, and autograd mode (section 7.8.4),
   link them from instance_a.md section 7.8.
8. Section 2.20: name the harness code that benchmarks will use (HL100), for example the model build (TD50, HL20),
   the path resolution and interception (CP10-CP140), and the serialization and comparison of data files (FD30). The
   path code is in the modules `harness/component_paths.py` and `harness/call_tracking.py`
   ([component_paths.md](../../../xDiT/tests/component/_specification/component_paths.md) section 1.4). The model build
   is in `harness/xdit_runner.py`, the support check in `harness/support.py`, and the data files, device helpers,
   weights-only helper, and `compare_outputs()` in `harness/data_files.py`, `harness/device.py`, and
   `harness/weights_only_env.py` ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) sections
   2.3.4 and 7.7.7).
9. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md section 3.
10. Add an item for the CI refactoring that links
    [ci_refactoring.md](../../../xDiT/tests/component/_specification/future_work/ci_refactoring.md). The limitation:
    in version 1, the harness duplicates code of `.ci/run.py`.
11. Version 1 compares the replay lists of the ranks and replays only the final
    replay list (RL80). If the file describes this comparison or a synchronization of the replay lists as future work,
    change that item: only the limitations of item 7 stay.
12. Add an item for a refactor of `xfuser/cli.py`: a public function for the steps of `main()`
    ([cli.py:181-197](../../../xDiT/xfuser/cli.py#L181-L197)) that raises exceptions in place of `parser.error()` and
    `sys.exit()`, and that `xdit` and the launcher of the harness both call. The limitation: in version 1, the launcher
    copies the order of these steps (HL90, HL120;
    [processes.md](../../../xDiT/tests/component/_specification/processes.md)). The function must also handle the
    exits of `argparse.ArgumentParser.parse_args()` itself: in Python 3.12, it ends with `SystemExit(2)` for an
    unrecognized argument and with `SystemExit(0)` for `--help`, also with `exit_on_error=False`.
13. The link at future_work/index.md:88 (`../instance_a.md` section 4.3, the fidelity check) changes to instance_a.md
    section 7.2. Item 3 covers the text of future_work/index.md section 2.7 around this link.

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
      in NFKC form, digits other than ASCII, and the call number 0 on the last element.
   2. The path checks (section 4): each path error of section 4.5; the order of the paths and the rule that a path
      with a parent error fixes no parent (section 4.3); the parent none, and one element two times in one path
      (section 4.3, item 3); disjoint and overlapping paths (section 4.4); the text in brackets on an `nn.ModuleDict`
      with keys that have only digits; the attribute test with an owner that has `__slots__`, with a property that has
      a setter, and with an owner whose `__setattr__` raises (section 4.2, item 4.3).
   3. The interception (section 5): hooks with nested calls and exceptions, also a call during the handling of another
      exception, an unmatched forward hook after an earlier pre-hook fails (empty-stack guard, section 5.2.3), and the
      limitations of section 5.2.6; the class swap, also of an object of a class with `__slots__` and of a class with a
      metaclass; the attribute wrapper, also for a method that a wrapper with `__getattr__` forwards, a classmethod,
      and a bound method stored under another name; the undo of each test; counting off during replays; the contract of
      section 5.5.
   4. Counters, selection and call identifiers (section 6): the resets of the children, `:0` on an element that the
      run never calls, calls from outside the call of the parent, and unique identifiers.
   5. Names that are not ASCII: the round trips of `tstcase_id()` and `path_id_to_file_part()`, selection with `-k` by
      the encoded form, and the limit of 255 bytes with CJK names.
10. Tests of the pure functions of RL80 (instance_a.md sections 6.2 and 6.4.2: `compare_replay_lists()`,
    `calls_of_a()` and `calls_not_found()`), without ranks: the order of the marks of a rank, and `reason=` only on the
    mark of its current call (instance_a.md section 6.3); interleaved items of multiple cases marked in one mismatch
    step on a rank (verifying `lists[i]` order rather than case-grouped order); a matching call appended to `final`
    after a mismatch step; equal lists; a call that one rank does not have; a call that only one rank has; two calls in
    different orders on two ranks; a rank with an empty list; all-empty replay lists; single-rank input (`W == 1`);
    empty `lists` to `compare_replay_lists()`, empty `a_rank_calls` to `calls_of_a()`, and duplicate `call_id`s raising
    `ValueError`; a case that gets CASE_CALLS_MISMATCH only because of the current call of another rank (HL50); the
    marks of the later calls of the cases of a step, and the calls of these cases that are already in the final replay
    list and keep their place. In B: the list of A's calls when some rank of A did not dump a call or marked it
    CASE_CALLS_MISMATCH (User's decision); CALL_A_NOT_FOUND for a call that A dumped (including one with
    CASE_CALLS_MISMATCH in A) and B did not make, and no CALL_A_NOT_FOUND for a call that is open in B
    (component_paths.md section 5.5.6) or for a call of a case with a case-level status in B. In B also: the calls of
    the final replay list that are not in the list of A's calls, with the ranks of A without DUMPED and/or with
    CASE_CALLS_MISMATCH (RL100, HLS17 row 27).
11. The runner factory and its contract
    ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 2.2.6). The fake runner
    of item 4 follows this contract.
12. Tests of the rank program with the fake runner: pre-launch rejection of pre-existing rank logs (TD140, RL10) and
    direct-rank `open(path, "x")` failure (instance_a.md section 2.5.1.1); `$`/`$$`/`$local_rank`/`${local_rank}`
    round-trip through `torchrun` (instance_a.md section 2.2.2); an exception in each phase (the record `exception=`,
    exit code 1); no record `exception=` for the end after the instance-level UNSUPPORTED and for the end after
    `finished=true` (instance_a.md section 2.7); a forced setting spelled with `-` in place of `_` caught pre-build
    (UNSUPPORTED, instance_a.md section 3.4.1); `profile: true` (UNSUPPORTED, TD200); `help: true` in `args`, for a
    rank that the test starts directly, without the launcher, because the launcher rejects it first (item 13); the
    record `runner_factory=`; a fake runner that fails to initialize `torch.distributed` or initializes it with rank
    numbers other than `LOCAL_RANK` or world size other than W (instance_a.md section 4.3: `exception=` with
    `RuntimeError`, exit code 1); and verifying `model_execution_context()` / `pause_audit()` exclude harness ops from
    IB30.
13. Tests of the launcher steps of HL120 (the processes.md section, item 9): `nproc_per_node` in `args` together with
    `num_gpus` (the value in `args` wins); `nproc_per_node: auto`; `nnodes: 2`; `node_rank: 1`; a shortened option, for
    example `nnode`; a flag error; and `help: true`. Each error is a launcher failure (TD140).
14. CALL_A_NOT_APPROPRIATE (HLS17 row 27) in the tests of item 10 and in the tests of the launcher (both missing DUMPED
    and CASE_CALLS_MISMATCH in A). A crash in phase=replay of B before the fidelity check of such a call gives
    FAILED_TO_START to its case when no call of the case has CRASHED or HANGED, because the DUMPED of the call is
    pending (TD120.2.3). A call that already has CALL_A_NOT_APPROPRIATE stays settled.
15. A crash and a hang in phase=cleanup give the instance-level CRASHED or HANGED (and call-level status only for an
    open call from a caught non-`Exception` `BaseException`, instance_a.md section 8.4.2; TD120.2), also when the rank
    that crashes is the first to pass the barrier at the end of phase=replay and another rank is the last to log its
    last status of phase=replay. Each case of the configuration gets the warning of PM85 and no outcome from the crash.
16. The tests run on CPU only, unless the tested behavior needs a GPU (HL140). The fake runner of item 4 initializes
    the default process group with `gloo` in `initialize()` and sets no device, so the rank program runs in CPU mode
    (instance_a.md sections 2.2.6 and 2.8). Name the tests that need a GPU and the reason for each.
17. The imports of the rank program: in a new interpreter, `import harness.instance_rank`, then check that
    `sys.modules` has no `torch` and no `xfuser` module and none of their submodules (instance_a.md section 2.3.3). In
    another new interpreter, `import harness.support` and `import harness.rank_input`, then check that `sys.modules`
    has no `pytest` module (instance_a.md section 2.3.4; test_definition.md section 1.3).
18. `PYTHONOPTIMIZE`: an empty value and integer `0` are allowed, while non-zero or non-integer values are launcher
    failures (TD140; the processes.md section, item 11.1). `PET_VIRTUAL_LOCAL_RANK` and `PET_MAX_RESTARTS`: the value
    `1` and a value that `int()` rejects are launcher failures, and `0` is not (the processes.md section, item 17).
    `TORCH_FORCE_WEIGHTS_ONLY_LOAD`: the values `1`, `Y`, `yes` and `TRUE` are launcher failures, and `0` and an empty
    value are not (the processes.md section, item 24).
19. The check of the expected settings (instance_a.md section 3.4, item 3): an `args` key with `-` in place of `_`,
    and an abbreviation of the flag of a forced setting, give UNSUPPORTED. In B, `gemm_quantization` `none` and a
    removed `cross_attention_backend` match, and an `args` key `cross-attention-backend` gives UNSUPPORTED.
20. The warnings of PM85: one warning for each instance with an instance-level CRASHED or HANGED, also when the cases
    fail, and also in a rerun.
21. Tests of FD30 (the module of the data files; instance_a.md sections 5.3 and 7.5; the instance_b.md section, item
    19):
    1. Round trips of inputs with a slice at a storage offset, a transpose, an expanded tensor (stride 0), a flat view
       of the same storage and a conj view: the same dtype, device, sizes, strides, storage offset, storage size and
       storage bytes, one shared storage after the read, and one object for an object that the inputs contain two
       times.
    2. Views of one storage with two dtypes: no exception of `torch.save()`, one warning, and the tensors of each dtype
       on their own shared storage. Two storages that overlap (a slice of an `UntypedStorage`), and two storages that
       start at the same address with different dtypes: warnings, and separate storages after the read.
    3. The alignment warning for a storage whose data pointer has another remainder than after the read, and no
       alignment check for tensors with 0 elements and no overlap for storages of 0 bytes. The test of the alignment of 512 bytes
       needs a GPU.
    4. Each kind of value that FD30.3 does not permit: UNSUPPORTED.
    5. The cast of B with the layouts of item 21.1: the sizes, strides, storage offsets and sharing in elements, and no
       alignment check for the tensors that the cast makes.
    6. FD30.6: two warnings of one call in one record, no warning in the next record of the call, and the warnings of
       PM90.
22. Tests of the capture ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 5):
    1. nested calls with an exception: a CALL_EXCEPTION record for each open call (section 5.5.4);
    2. a problem in RL60 step 2 and then an exception of the call: one CALL_EXCEPTION whose reason names both
       (section 5.5.3);
    3. an exception of the synchronization of RL65.1 after a return: CALL_EXCEPTION, and the caller gets the
       exception (section 5.6.3). The test replaces the synchronization as item 22.6 says;
    4. outputs that make a call UNSUPPORTED: a mapping with a key that is not a `str`, and another object (TM40);
    5. an exception that the pipeline does not handle: the record `exception=`, exit code 1, and the call keeps
       CALL_EXCEPTION (section 5.5.5);
    6. an exception of the synchronization of RL65.2 and of RL65.3: the record `exception=` and exit code 1; for RL65.3,
       no ABOUT_TO_START of the call, and the `traceback=` of the record `exception=` has the note with the call
       identifier and the case identifier (section 5.6.2). The tests replace the synchronization of `device.py`,
       because in CPU mode it does nothing (HL140). The replacement must happen in the rank process, for example in
       the module of the fake runner factory (instance_a.md section 2.2.6), which the rank imports in
       phase=initialization. `capture.py` and `replay.py` call the functions of `device.py` through the module
       (instance_a.md section 2.8.3), so the replacement takes effect for RL65.1-RL65.4 in both capture and
       phase=replay (item 24);
    7. ABOUT_TO_START and DUMPED with the same `files=`, and the warnings in the record that ends the call (section
       5.2.4);
    8. UNSUPPORTED for a basename longer than 255 bytes, for an input dtype that is not permitted (including
       `torch.complex32`), for any input with `t.is_neg()`, for any input with `nbytes % element_size != 0`, for cyclic
       containers and uninitialized dataclass fields, for an output tensor that fails `is_supported_tensor()` (a
       quantized dtype, sub-byte integer `torch.int1`, sparse/nested/`meta` tensor, or a `torch.Tensor` subclass other
       than `torch.nn.Parameter`), for `torch.float4_e2m1fn_x2` or `bits*` outputs, and for a data file that exists
       already (section 5.5.1);
    9. the order of the UNRESOLVABLE_PATH records and the CP85.6 records, and no record for a call that no case
       selects (sections 5.1 and 5.2.2);
    10. `duration_excluded` grows only by the saves (section 5.7);
    11. the clones of section 5.3.5.2 for views of one storage with different dtypes: an input with the conj bit (the
        read gives the conj bit and the values of the input), and an input of the type `torch.nn.Parameter` (the read
        gives this type and `requires_grad` of the input).
23. Tests of phase=after_run with a fake runner, `gloo` and 2 ranks
    ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 6): replay lists that differ
    between the ranks give the CASE_CALLS_MISMATCH records of section 6.3 on each rank, with `reason=` only on the mark
    of the current call; NOT_REACHED comes before them; in B, CALL_A_NOT_FOUND comes after all other records of the
    phase; with the deadlines of the configuration made short for the test, a rank that ends `runner.run()` later than
    the deadline `after_run` after the other rank does not end the instance as a hang (the pre-`after_run` barrier of
    section 6); and a rank that finishes `after_run_phase()` early waits in the end-of-`after_run` barrier before
    writing `phase=replay` (RL80, RL90).
24. Tests of phase=replay with a fake runner, `gloo` and 2 ranks
    ([instance_a.md](../../../xDiT/tests/component/_specification/instance_a.md) section 7):
    1. HL140: a random rank fails a fidelity check, raises in a replay, or hangs in a replay, and the pytest outcomes
       of all cases of the configuration are correct. A failure on one rank in a call without collectives keeps the
       lock step: the other rank continues with the next call (section 7.3.3.4);
    2. the failures of section 7.3.1: a missing file, a file that `torch.load()` rejects, corrupt `data_ptrs` /
       `rng_states` / output leaves validated in step 2, an exception of `cast_inputs_of_a()`, and an exception of
       `save_outputs()`. Each gives its failure status with `reason=` and `traceback=`; a failure in step 2 skips step
       4, and the barriers of steps 3 and 5 still run;
    3. the random-number states after the procedure are the states before it, also after an exception of the call
       (section 7.6);
    4. the order of the records: in B, all fidelity checks come before the first PRE_REPLAY; CALL_A_NOT_APPROPRIATE
       comes directly after the record that ends the fidelity check of its call; `dumped_call_settled()` runs after
       REPLAYED, after RL65.2 synchronization on replay failures of the inputs of A, and after CALL_A_NOT_APPROPRIATE,
       and not after a status of a fidelity check (sections 7.1 and 7.3.3);
    5. `compare_outputs()` without ranks (section 7.7): the same NaN payload is equal, distinct NaN `float` payloads
       differ and include their hex bytes, and 0.0 and -0.0 differ, as tensors, Python `float`s, and `numpy.float64`s;
       other strides, a conj view, another device, `torch.nn.Parameter` vs plain `torch.Tensor`, and another
       `requires_grad` are equal; another dtype, other sizes, other leaf types, a missing or an extra name (in
       deterministic order), a value that the walk of TM40 rejects (including a mapping with a non-`str` key, cyclic
       containers, and uninitialized dataclass fields), and a tensor in `result` that fails `is_supported_tensor()`
       (sparse, nested, `meta`, quantized, sub-byte integer, or a `torch.Tensor` subclass other than
       `torch.nn.Parameter`) are differences, and none crashes the process; an invalid `expected` entry (even under a
       mismatched key) raises `UnsupportedData`; a device tensor in `expected` is moved to CPU and compared cleanly; a
       `list` in place of a `tuple` and empty containers are equal under leaf-only TM40 flattening;
    6. the warnings of the alignment check (section 7.5; item 21.3 tests the check itself) are in the record that ends
       the procedure, and PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE have none (section 7.2.8);
    7. a read with `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` in the environment of a rank that the test starts directly: the
       `reason=` of the failure status names the variable and the error of `torch.load()` (section 7.4.4). The inputs
       file of the test must hold a type that the weights-only unpickler rejects, for example a `torch.Generator`: a
       file with only tensors and values of the built-in types loads also with `weights_only=True`
       ([torch-weights-only-env-override.md](../../../xDiT/tests/component/_specification/_notes/torch-weights-only-env-override.md));
    8. an exception of the synchronization of step 3 and of step 5: the record `exception=` with the note of section
       7.3.4 in `traceback=`, and exit code 1. The tests replace the synchronization as item 22.6 says;
    9. A writes no PRE_REPLAY and no CALL_A_NOT_APPROPRIATE (section 7.1.4).
