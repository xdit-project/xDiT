# Handover for the specification update

See [spec_update.md](spec_update.md)

## instance_b.md

Coverage: [requirements_IB.md](_specification/requirements_IB.md): IB10-IB80, [requirements_HL.md](_specification/requirements_HL.md): HL40, [requirements_RL.md](_specification/requirements_RL.md): RL80 (a reference to [instance_a_6.md](_specification/instance_a_6.md): 6, which describes the variant of B), RL90 and
RL100 (a reference to [instance_a_7.md](_specification/instance_a_7.md): 7, which describes the replays of the inputs of A; [instance_b.md](_specification/instance_b.md) describes
the cast of RL100.2), RL120, [requirements_FD.md](_specification/requirements_FD.md): FD30.1 and FD30.4 (the cast of the inputs of A).

1. Default backends: IB80 makes `sdpa_efficient` the default self-attention backend of B. If
   the user sets the cross-attention backend of B, B passes it to xDiT. Otherwise B removes `cross_attention_backend`
   from its xDiT settings, also when the entry of A sets it, so xDiT uses the self-attention backend of B also for
   cross-attention. instance_b.md: 3.2 (open question) and instance_b.md: 3.3 (`sdpa_math` for cross-attention) change. The memory
   estimate in [bugs.md](bugs.md): 20 is for `SDPA_MATH`, so it does not apply to
   this default.
2. instance_b.md: 3.1.4: a validation failure ends B with ERROR_B. IB80: a backend that declares a fallback or needs a
   blocked vendor package makes B UNSUPPORTED (RL40). For a model without a separate cross-attention backend, xDiT
   rejects a cross-attention backend
   ([base_model.py:884-897](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L884-L897)), so B
   ends as a crash ([requirements_IA.md](_specification/requirements_IA.md): IA80). The requirements do not make this an error of their own.
3. instance_b.md: 4.8: the fidelity check with the two-replay algorithm of A. IA40 and RL100: one replay. instance_a_7.md: 7 describes the fidelity check of A and B, and instance_b.md refers to it.
4. instance_b.md: 4.9: B replays the inputs of A at least two times and compares the replays. RL100: one replay for
   each call, with PRE_REPLAY, REPLAYED and the failure statuses REPLAY_READ_FAILED, REPLAY_CAST_FAILED,
   REPLAY_EXCEPTION and REPLAY_WRITE_FAILED. [instance_a_7_1.md](_specification/instance_a_7_1.md): 7.1, [instance_a_7_2.md](_specification/instance_a_7_2.md): 7.2, [instance_a_7_3.md](_specification/instance_a_7_3.md): 7.3 describe this replay. instance_b.md refers
   to them and describes only the cast of RL100.2 (item: 13.8, 19).
5. instance_b.md: 4.2, 4.5: the load dtype and the conversion follow IB18 (the mantissa rule) and IB20 (bf16, or the
   dtype of A if it is more precise).
6. instance_b.md: 2.4.4: the case state records the warnings of the dtype audit. IB30: B only prints them. That they
   are not recorded is a limitation of version 1.
7. instance_b.md: 5 (NOT_REACHED_IN_B): IB10.6, [requirements_PM.md](_specification/requirements_PM.md): PM40.4 and item: 12.
8. Add RL120 (B deletes the data files of a DUMPED call after a settled status) and [requirements_TD.md](_specification/requirements_TD.md): TD150 (the launcher deletes the
   remaining ones).
9. instance_b.md: 2.2: bugs.md: 5 (B keeps `gemm_config` and the advanced
   precision targets while it sets `gemm_quantization` to `none`).
10. Verify every code link again at xDiT commit `cfaab4d`. Use the statuses of [requirements_HLS.md](_specification/requirements_HLS.md): HLS17 and the terms of [index.md](_specification/index.md): 3.
11. The parameters of B are the fields of `harness.Reference`
    ([test_definition_4.md](_specification/test_definition_4.md): 4): `dtype`,
    `self_attention_backend`, `cross_attention_backend`, `fidelity_check_override` and `deadlines`. The configuration
    fixture applies the settings of B as the layer of [test_definition_3_2.md](_specification/test_definition_3_2.md): 3.2.3. The check after the parse
    (test_definition_3_2.md: 3.2.4.3) covers all settings of this layer: list each setting of B (IB10), and
    whether the layer of test_definition_3_2.md: 3.2.3 sets it or removes it. The configuration fixture gives these settings to the rank in the fields
    `expected_flags` and `expected_fields` of the rank input ([instance_a_2_2.md](_specification/instance_a_2_2.md): 2.2, [instance_a_3_4.md](_specification/instance_a_3_4.md): 3.4.3). The layer of test_definition_3_2.md: 3.2.3 also
    resets backend-specific attention options (`solattn_beta`, `solattn_beta_schedule`, `solattn_tilt_rank`,
    `sparseattn_block_size`, `mha_v4_kv_splits`, `use_sparseattn_head_balance`, `use_spargeattn_head_balance`),
    `attention_a2a`/`attention_a2a_hadamard`/`attention_a2a_output`, and `ulysses_a2a`/`ulysses_sdma_*` so B does not
    crash in `refuse_unread_options()` or `_resolve_attention_a2a()` or run SDMA transport (IB10.5; User's decision).
    The rank compares two parses with the same parser, so a setting whose parser converts its value needs no rule of its
    own, for example `gemm_quantization` `none`, which the parser converts to a `GemmQuantizationSpec`
    ([args.py:175](../../../xDiT/xfuser/config/args.py#L175-L175),
    [gemm.py:187-190](../../../xDiT/xfuser/config/gemm.py#L187-L190)). The rank input of B also has the field
    `reference` (`dict[str, object] | None`, validated inside `InstanceB.__init__()`; instance_a_2_2.md: 2.2): define
    its fields, which are only the parameters of B that the rank uses. They include the reference dtype.
12. RL80, RL90 and RL100 in B.
    1. B runs the comparison of [instance_a_6_2.md](_specification/instance_a_6_2.md): 6.2 on its own replay lists. Its fidelity checks use its final
       replay list. instance_b.md refers to instance_a_6.md: 6 for phase=after_run of B.
    2. In the same `all_gather_object()` call, rank r of B also shares the call identifiers that have `status=DUMPED`
       and those that have `status=CASE_CALLS_MISMATCH` in the rank log of rank r of A. Thus rank r of B reads that log
       in phase=after_run. [instance_a_6_4.md](_specification/instance_a_6_4.md): 6.4.1 describes the read (`InstanceB.after_run_shared()`), and
       instance_b.md refers to it.
    3. The list of A's calls (index.md: 3.4.2.2) is the same on all ranks of B. B replays the inputs of A in its
       order, in the lock step of RL100 (instance_a_7_1.md: 7.1).
    4. CALL_A_NOT_FOUND (HLS17 row 26): [instance_a_6_1.md](_specification/instance_a_6_1.md): 6.1.7, instance_a_6_4.md: 6.4.2.2, 6.4.3 describe it (based on all
       DUMPED records of rank r of A regardless of CASE_CALLS_MISMATCH; User's decision), and instance_b.md refers to
       them. The A in the name is not an instance suffix (HLS20).
    5. A call of the final replay list of B that some rank of A did not dump or marked with CASE_CALLS_MISMATCH is not
       in the list of A's calls (User's decision). When its fidelity check ends, it gets CALL_A_NOT_APPROPRIATE (RL100,
       HLS17 row 27), so its case cannot pass (IB10.6). instance_a_7_1.md: 7.1.1.1 describes the record.
    6. Calls that any rank of A marked with CASE_CALLS_MISMATCH are excluded from the list of A's calls (instance_a_6_4.md: 6.4.5; User's decision), so B does not replay potentially divergent A inputs through collectives.
13. B shares the rank program of A ([instance_a_2_4.md](_specification/instance_a_2_4.md): 2.4). Its steps are at the extension points of instance_a_2_4.md: 2.4, in `InstanceB(ExtensionPoints)` of `harness/instance_b.py`, which imports no torch and no xfuser at
    module level ([instance_a_2_3.md](_specification/instance_a_2_3.md): 2.3.3):
    1. `process_setup()`: the blocked vendor packages (IB10.4) and the matmul precision of IB10.1;
    2. `pre_build_support_reasons(actual, pre_facts)` and `support_reasons(config, facts)`: the reasons of IB80 using
       `SupportFacts` from `xdit_runner.py` (pre-build before `build_runner()` for explicitly named backends, and
       post-build for model-applied defaults; User's decision);
    3. `after_load(runner)`: the cast of IB20;
    4. `model_execution_context()` and `pause_audit()`: the dtype audit of IB30, entered only around
       `runner.run(input_args)` (paused inside `Capture` via `pause_audit()`) and around `target(*args, **kwargs)` in
       RL100.4 (User's decision);
    5. `dumped_call_settled(call_id: str, paths: tuple[str, ...])`: the deletion of the files of `paths` (RL120),
       called after RL65.2 synchronization on replay failures (instance_a_7_3.md: 7.3.3). Decide what a failed
       deletion does: an exception of an extension point ends the rank (instance_a_2_4.md: 2.4.2). The launcher
       deletes the files that remain after B ends (TD150);
    6. `after_run_shared(rank) -> tuple[object, object]`: the read of the rank log of rank r of A returning
       `(shared_value, local_state)` (instance_a_6_4.md: 6.4.1);
    7. `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases)`: the list of A's
       calls, the calls for CALL_A_NOT_APPROPRIATE, and the calls for CALL_A_NOT_FOUND (instance_a_6_4.md: 6.4.2);
    8. `cast_inputs_of_a(args, kwargs)`: the cast of RL100.2 (IB18; item: 19). instance_a_2_4.md: 2.4 gives the
       contract: the method does not mutate the arguments or the objects in them, the result has the structure of the
       arguments with one object for each object that they contain several times (FD30.1), and each tensor that the
       method does not cast stays the same object, so the alignment check skips exactly the tensors of the cast
       ([instance_a_7_5.md](_specification/instance_a_7_5.md): 7.5). An `Exception` of the method gives REPLAY_CAST_FAILED (instance_a_7_3.md: 7.3).

    instance_a_6_4.md: 6.4 describes item: 13.6-13.7 in full (instance_a_2_4.md: 2.4), so instance_b.md only
    refers to it.
14. The load dtype (item: 5). B builds and loads the model with the code of A ([instance_a_3_3.md](_specification/instance_a_3_3.md): 3.3, [instance_a_4.md](_specification/instance_a_4.md): 4), so
    the weights load in the dtypes that the runner model uses. Example: the Wan runner loads its transformers with
    `load_transformer()` without a dtype
    ([wan.py:403-406](../../../xDiT/xfuser/model_executor/models/runner_models/wan.py#L403-L406)), so they get its
    default `torch.bfloat16`
    ([transformer_load.py:153](../../../xDiT/xfuser/model_executor/models/runner_models/loading/transformer_load.py#L153-L153)).
    The other components of the pipeline get `torch_dtype=torch.bfloat16`
    ([wan.py:410](../../../xDiT/xfuser/model_executor/models/runner_models/wan.py#L410-L410)). [instance_a.md](_specification/instance_a.md) has no
    extension point in the load. If IB20 needs another load dtype, add one, and write it into the table of
    instance_a_2_4.md: 2.4.
15. Open question for the user: xDiT sets the global `torch.backends.cuda.matmul.allow_tf32 = True` during a forward
    pass and restores it afterwards
    ([linear_branch.py:173-178](../../../xDiT/xfuser/model_executor/models/transformers/vdn_minimax_h3/linear_branch.py#L173-L178)).
    In B, this breaks the full fp32 matrix precision of IB10.1 for that component.
16. The checks of IB80 run in two stages (instance_a_3_4.md: 3.4; User's decision): pre-build via
    `pre_build_support_reasons(actual, pre_facts)` right after `parse_flags()` (preventing `_validate_config()` from
    crashing on blocked vendor packages such as `aiter` on MiniMax-H3 `AITER_FP8`), and post-build via
    `support_reasons(runner.config, facts)` after `build_runner()` for model-applied defaults. Both read `SupportFacts`
    built by `xdit_runner.py` from `xfuser.core.attention.registry`, so `instance_b.py` does not duplicate attention
    registry lookups. Note that a fallback can also be inside the implementation of a backend: `TRITON_VSA_H3` runs the
    FlexAttention path when its kernel cannot run
    ([kernel.py:36-45](../../../xDiT/xfuser/core/attention/backends/vsa_h3/kernel.py#L36-L45)), and its `Spec` has no
    `fallback` ([spec.py:29-36](../../../xDiT/xfuser/core/attention/backends/vsa_h3/spec.py#L29-L36)), though
    `Sparsity.H3` is already UNSUPPORTED in version 1 ([su_unsupported.md](su_unsupported.md): 9).
17. The audit of IB30 uses `model_execution_context()` around `runner.run(input_args)` and RL100.4's
    `target(*args, **kwargs)`, and `pause_audit()` (re-entrant counter inside the `TorchDispatchMode`) inside `Capture`
    (instance_a_2_4.md: 2.4, [instance_a_5_1.md](_specification/instance_a_5_1.md): 5.1.4, [instance_a_5_2.md](_specification/instance_a_5_2.md): 5.2, instance_a_7_2.md: 7.2.4; User's decision). Thus harness saves, clones, reads, casts,
    comparisons, `all_gather_object()`, and barriers never trigger false-positive IB30 warnings.
18. (Empty.)
19. The cast of RL100.2 (IB18) keeps the sizes, the strides, the storage offsets and the storage sharing of the
    inputs, counted in elements (FD30.1). Write it in instance_b.md: 4.9.2.
    1. `Tensor.to()` for each tensor does not keep them. A probe with torch 2.13 on the CPU showed that
       `.to(torch.float32)` of a slice with the strides (8, 1) at the storage offset 10 gives the strides (4, 1) at the
       offset 0, and of an expanded tensor with the strides (0, 1) gives the strides (8, 1). Each call also makes its
       own storage, so the sharing is lost.
    2. Recommendation: for each storage of the restored inputs whose dtype the mantissa rule casts, cast the whole
       storage once (a 1-D view of `nbytes // element_size` elements, then `.to(reference_dtype)`), and rebuild each
       view of that storage on the result with `Tensor.set_()`, with the same storage offset, sizes and strides. A
       probe with torch 2.13 on the CPU kept the offset 10 and the strides (8, 1) of the slice, the strides (0, 1) of
       the expanded tensor, and the shared storage. After the read, each storage has one dtype, because the save puts
       the views of other dtypes on clones ([instance_a_5_3.md](_specification/instance_a_5_3.md): 5.3.5).
    3. The walk keeps one object for an object that the inputs contain several times (FD30.1), for example with a memo
       keyed by `id()`.
    4. The cast of a storage that has only a small view uses the device memory of the whole storage and of its cast
       copy. An out-of-memory error gives REPLAY_CAST_FAILED (RL100).
    5. The tensors that the cast makes have no alignment check (FD30.4; instance_a_7_5.md: 7.5). The contract of
       `cast_inputs_of_a()` (item: 13.8) makes this possible: each tensor that the cast does not make stays the object of
       the read.
    6. Complex and neg-bit inputs (User's decision): `torch.complex32` is excluded from the permitted input dtypes
       (instance_a_5_3.md: 5.3.3), and `t.is_neg()` makes any input tensor UNSUPPORTED (instance_a_5_3.md: 5.3.2.4). Thus `cast_inputs_of_a()` never receives `torch.complex32` or a `neg` view; for views rebuilt with
       `Tensor.set_()`, preserve `t.is_conj()` with `.conj()` and `torch.nn.Parameter` with `requires_grad` (plain
       `torch.Tensor.requires_grad` and `t.__dict__` are ignored; User's decision).
