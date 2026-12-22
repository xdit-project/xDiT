# Handover for the specification update

See [spec_update.md](spec_update.md)

## unsupported.md

Coverage: [requirements_TD.md](_specification/requirements_TD.md): TD200, [requirements_IB.md](_specification/requirements_IB.md): IB80 (the backends of B), [requirements_RL.md](_specification/requirements_RL.md): RL40, RL60 (UNSUPPORTED calls), [requirements_FD.md](_specification/requirements_FD.md): FD30.3 (the types of the inputs), FD40
(data file names longer than 255 bytes), [requirements_TM.md](_specification/requirements_TM.md): TM40 (mappings with keys that are not strings).

1. [unsupported.md](_specification/unsupported.md): 1: TD200 lists step caching, per-step stateful schedules or permutations (hybrid schedules,
   `solattn_beta_schedule`, `use_sparseattn_head_balance` and its deprecated alias `use_spargeattn_head_balance`), and
   the profiler (`profile`) (User's decision). VSA (`Sparsity.VSA`), H3 (`Sparsity.H3`, including `TRITON_VSA_H3` and
   `FLEX_VSA_H3`), PipeFusion, FSDP, `--enable_group_cpu_offload`, and `--enable_sequential_cpu_offload` stay
   UNSUPPORTED in version 1, only in the specification (User's decision). Do not add version-1-only items to the
   requirements: the requirements are not the place for information that is specific to an implementation version.
2. unsupported.md: 1: the rank detects unsupported configurations in phase=initialization in two stages (RL40, TD200, IB80;
   [instance_a_3_3.md](_specification/instance_a_3_3.md): 3.3, [instance_a_3_4.md](_specification/instance_a_3_4.md): 3.4; User's decision): pre-build directly after `parse_flags()` (expected settings,
   explicit IB80 backends, and explicit unsupported flags) and post-build after `build_runner()` (for model-applied
   defaults and `gemm_config`-derived schedules). It writes the instance-level UNSUPPORTED and exits, and the launcher
   appends the case statuses (TD120.1). In version 1, these cases get the outcome error ([requirements_PM.md](_specification/requirements_PM.md): PM20), not skipped. B does not
   start, because A has no DUMPED call (TD115).
3. unsupported.md: 2: UNSUPPORTED applies to one call, not to one case (RL60).
   [instance_a_5_5.md](_specification/instance_a_5_5.md): 5.5.1 lists all conditions: a
   data file name longer than 255 bytes (FD40), an unsupported input type / cyclic container / uninitialized dataclass
   field (FD30.3; item: 4), an input dtype outside [instance_a_5_3.md](_specification/instance_a_5_3.md): 5.3.3 (`torch.complex32` excluded), any input with
   `t.is_neg()`, any input with `nbytes % element_size != 0`, a failed clone or failed write, a TM40 output rejection
   (non-`str` mapping key, unsupported value, cyclic container, or uninitialized dataclass field), an output tensor
   failing `is_supported_tensor()` (not exact `torch.Tensor`/`torch.nn.Parameter`, nested, non-strided, not `cpu`/`cuda`,
   quantized, or `int1`-`int7`/`uint1`-`uint7`), or an output tensor with dtype `torch.float4_e2m1fn_x2` or `bits*`
   (User's decision). Refer to instance_a_5_5.md: 5.5.1 instead of a second copy.
4. unsupported.md: 2.2: a call is UNSUPPORTED when its inputs contain a value that FD30.3 does not permit ([su_files.md](su_files.md): 13), for example an `nn.Module` (a diffusers attention processor gets one, [component_paths_1.md](_specification/component_paths_1.md): 1.1), a tensor subclass other than `nn.Parameter`, a sparse or a nested tensor, or a tensor on a device other than
   `cpu` and `cuda`. The item has no future-work entry yet
   ([bugs.md](bugs.md): 2); a later item adds it ([su_future_work_index.md](su_future_work_index.md): 7).
5. Verify every code link again at xDiT commit `cfaab4d`.
6. unsupported.md: 1: an instance is also UNSUPPORTED when a forced setting of TD90, or in B a setting of B (IB10, IB80), does
   not take effect after the parse, for example because of an `args` key with `-` in place of `_` ([test_definition_3_2.md](_specification/test_definition_3_2.md): 3.2.4; RL40). This runs in the pre-build check directly after `parse_flags()` (instance_a_3_4.md: 3.4.1).
7. unsupported.md: 1: the post-build detection reads `runner.config` after the build of the runner (instance_a_3_3.md: 3.3, instance_a_3_4.md: 3.4.2) in addition to the pre-build check on parsed flags (instance_a_3_4.md: 3.4.1), because three steps of xDiT change
   settings after the parse:
   1. `xFuserArgs.__post_init__()` ([args.py:411](../../../xDiT/xfuser/config/args.py#L411-L411)) sets `cache_method`
      from `use_fbcache` and `use_teacache` ([args.py:468-482](../../../xDiT/xfuser/config/args.py#L468-L482)).
   2. Through `_resolve_gemm_quantization()` ([args.py:466](../../../xDiT/xfuser/config/args.py#L466-L466)), it also
      sets `use_hybrid_gemm_schedule` from the `hybrid_gemm_schedule` of a `gemm_config` file
      ([args.py:651-662](../../../xDiT/xfuser/config/args.py#L651-L662)).
   3. The constructor of the runner model applies the defaults of the model, for example the default attention backend
      ([base_model.py:792-803](../../../xDiT/xfuser/model_executor/models/runner_models/base_model.py#L792-L803)).

   The link to args.py:552-561 in unsupported.md: 1 is outdated.
8. unsupported.md: 1: the condition `profile` is `profile` set to true (TD200).
9. unsupported.md: 1: `TRITON_VSA_H3`, the default attention backend of FastH3
   ([minimax_h3.py:1102](../../../xDiT/xfuser/model_executor/models/runner_models/minimax_h3.py#L1102-L1102)), declares
   `Sparsity.H3` ([spec.py:29-36](../../../xDiT/xfuser/core/attention/backends/vsa_h3/spec.py#L29-L36)). Both
   `Sparsity.VSA` and `Sparsity.H3` (`TRITON_VSA_H3`, `FLEX_VSA_H3`) are UNSUPPORTED in version 1 (User's decision).
10. The conditions for VSA/H3 and IB80 need the `Spec` of each selected attention backend, and the attention registry
    imports torch. `pre_build_unsupported_reasons()` and `unsupported_reasons()` of `support.py` are pure functions
    without xDiT ([instance_a_2_3.md](_specification/instance_a_2_3.md): 2.3), so `xdit_runner.py` builds `SupportFacts` (instance_a_3_4.md: 3.4.2.2)
    for both `support.py` and `instance_b.py`. For each condition, list the field of `actual`/`runner.config` or the
    `SupportFacts` field that shows it.
11. Because explicit CLI unsupported flags (including `--cache_method`, `--use_teacache`, `--use_fbcache`) and expected
    settings are now checked in the pre-build stage before `build_runner()` (instance_a_3_4.md: 3.4.1; User's
    decision), `build_runner()` can reject a configuration before the post-build check only when the unsupported
    setting is derived from inside a `gemm_config` file or when the configuration is invalid in xDiT itself. Such a
    configuration ends as a crash ([requirements_IA.md](_specification/requirements_IA.md): IA80), not as UNSUPPORTED; the user is responsible for it (TD200; instance_a_3_3.md: 3.3.4.3).
