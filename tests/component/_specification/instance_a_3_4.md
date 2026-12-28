# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 3. phase=initialization

See [instance_a_3.md](instance_a_3.md)

### 3.4 Support check

1. **Pre-build check** (after `parse_flags()`, before `build_runner()`). The rank calls
   `pre_build_support_facts(actual)` of `xdit_runner.py`, then
   `pre_build_unsupported_reasons(actual, pre_facts, expected, expected_fields)` of `support.py`, and appends the
   reasons returned by `points.pre_build_support_reasons(actual, pre_facts)` ([instance_a_2_4.md](instance_a_2_4.md): 2.4). `actual` is `vars()` of the
   parse of the runner flags ([instance_a_3_2.md](instance_a_3_2.md): 3.2), `expected` is `vars()` of the parse of `expected_flags` (item: 3.4.3), and
   `expected_fields` comes from the rank input ([instance_a_2_2.md](instance_a_2_2.md): 2.2). This stage checks:
   1. expected settings (item: 3.4.3);
   2. every explicit flag condition in [unsupported.md](unsupported.md) detectable directly from `actual` and
      `pre_facts`: `profile`, step caching (`cache_method`, `use_teacache`, `use_fbcache`), per-step stateful
      schedules/permutations (`use_hybrid_attn_schedule`, `use_hybrid_gemm_schedule`, `solattn_beta_schedule`,
      `use_sparseattn_head_balance`, `use_spargeattn_head_balance`), CPU offload modes unsupported in version 1
      (`enable_group_cpu_offload`, `enable_sequential_cpu_offload`), `pipefusion_parallel_degree > 1`,
      `fully_shard_degree > 1`, and sparsity (`Sparsity.VSA` or `Sparsity.H3`) of any explicitly named attention
      backend;
   3. in B, `pre_build_support_reasons(actual, pre_facts)` for [requirements_IB.md](requirements_IB.md): IB80 on any explicitly named attention backend.
2. **Post-build check** (after `build_runner()`). The rank calls `support_facts(runner.config)` of `xdit_runner.py`,
   then `unsupported_reasons(runner.config, facts)` of `support.py`, and appends `points.support_reasons(runner.config,
   facts)` (instance_a_2_4.md: 2.4).
   1. The post-build check reads `runner.config`: the `xFuserArgs` object after `__post_init__()`, `create_config()`,
      and the constructor of the model ([instance_a_3_3.md](instance_a_3_3.md): 3.3.2), including `_customize_settings()`
      ([base_model.py:454](../../../xfuser/model_executor/models/runner_models/base_model.py#L454-L454)).
   2. **`SupportFacts` contract.** `SupportFacts` holds the xDiT metadata of the selected attention backends that
      `support.py` and `instance_b.py` need, so that neither module imports `xfuser`. It is in `support.py`:

      ```python
      @dataclass(frozen=True)
      class BackendFacts:
          """What xDiT declares about one selected attention backend."""

          name: str                # the member name of AttentionBackendType, for example "SDPA_EFFICIENT"
          sparsity: str | None     # the member name of Sparsity, for example "H3"; None: the Spec declares none
          fallback: str | None     # the member name of the backend that Spec.fallback names; None: no fallback
          unavailable: str | None  # the result of Spec.unavailable(); None: its requirements are met in this process


      @dataclass(frozen=True)
      class SupportFacts:
          self_attention_backend: BackendFacts | None
          cross_attention_backend: BackendFacts | None
      ```

      1. `support_facts(config)` and `pre_build_support_facts(actual)` of `xdit_runner.py` make the object. They read only
         `config` (or `actual`) and `xfuser.core.attention.registry` — they read no private attribute of
         `xFuserModelRunner`, matching the fake-runner contract of instance_a_2_2.md: 2.2.6.1.
      2. A field of `SupportFacts` is `None` if its setting is `None`, or if the setting is not the name of a member of
         `AttentionBackendType`, without regard to case. No check gives a reason for `None`. If no check stops the instance, then for a name that xDiT does
         not know, the build of the xDiT runner raises `ValueError`
         ([base_model.py:118-124](../../../xfuser/model_executor/models/runner_models/base_model.py#L118-L124)), so the
         instance ends as a crash. A fake runner without such a check accepts the name.
      3. Both functions call `Spec.unavailable()` for each backend that they hold, in A and in B. A does not use the
         result. Reason: the functions do not know the instance, and a value for "not called" would be one more state
         for each reader.
      4. The object does not say if the backend that `fallback` names can run. Reason: a declared fallback already makes B
         UNSUPPORTED (IB80), and no check of A reads this information.
   3. **The checks of IB80.** In B, `pre_build_support_reasons()` and `support_reasons()` give a reason for each backend
      whose `sparsity`, `fallback` or `unavailable` is not `None`.
      1. They do not compare the cause of `unavailable` with the list of the blocked vendor packages. Reason: xDiT raises
         `RuntimeError` for a selected backend that is unavailable, for any cause
         ([runtime_state.py:287-290](../../../xfuser/core/distributed/runtime_state.py#L287-L290)), so B would crash later.
      2. Reason for `sparsity`: a sparse backend makes the results of B approximate, and nothing else shows it. For
         `Sparsity.VSA` and `Sparsity.H3`, the check of item: 3.4.1.2 also gives a reason, in A and in B.
      3. xDiT also rejects backends for other causes, for example `SDPA_MATH` with ring parallelism
         ([runtime_state.py:306-324](../../../xfuser/core/distributed/runtime_state.py#L306-L324), [spec.py:22-29](../../../xfuser/core/attention/backends/sdpa/spec.py#L22-L29)). These checks do not
         cover such a cause, and B ends as a crash ([requirements_IA.md](requirements_IA.md): IA80).
3. **Expected settings** ([test_definition_3_2.md](test_definition_3_2.md): 3.2.4). `parse_flags()` of
   `xdit_runner.py` parses `expected_flags` (instance_a_2_2.md: 2.2) with the parser of instance_a_3_2.md: 3.2. For each name in
   `expected_fields`, the field with that name in `actual` must be equal (`==`) to the field with that name in
   `expected`. A field that is missing in one of the two parses does not match. The reason names the field and both
   values. Example: the `args` key `use-torch-compile: true` turns on `use_torch_compile` in `actual`, which layer 2
   turns off, so `actual` has `True` and `expected` has `False`.
   1. Reasons for the comparison of two parses:
      1. Both values come from the same parser, so they have the same type. The parser converts some values: for
         example, `--gemm_quantization none` gives a `GemmQuantizationSpec`
         ([args.py:174-175](../../../xfuser/config/args.py#L174-L175), [gemm.py:187-190](../../../xfuser/config/gemm.py#L187-L190)),
         which no value of JSON can be equal to.
      2. A setting that a layer removes gives the default of the parser in both parses.
      3. The check reads the parses, not `runner.config`. Thus a default that the constructor of a model applies
         gives no false mismatch. For example, Prism sets `cross_attention_backend` when `attention_backend` is
         `TRITON_BSA` and the cross-attention backend is not set
         ([prism.py:115-118](../../../xfuser/model_executor/models/runner_models/prism.py#L115-L118)).
      4. The code that makes a layer also makes `expected_flags` and `expected_fields`, so the rank needs no
         constants of [requirements_TD.md](requirements_TD.md): TD90 and no code of B for this check.
4. **Record.** If either stage finds at least one reason, the rank writes one instance-level record
   `status=UNSUPPORTED reason=<reasons>`, with all reasons joined by `; `, and `main()` returns 1 ([requirements_RL.md](requirements_RL.md): RL40, [instance_a_2_7.md](instance_a_2_7.md): 2.7).
   Reasons for one record with all reasons: the user can fix all of them at once, and TD120.1 copies the reason of one
   record to the cases. On homogeneous multi-GPU nodes all ranks have the same settings, so each rank that reaches the check writes the same record. torchrun can stop a rank before it writes the record (instance_a_2_7.md: 2.7.4). If
   ranks ever differ (for example heterogeneous per-rank devices or asymmetric fake-runner tests), the launcher selects
   the reason deterministically by lowest rank number ([processes.md](processes.md)).
