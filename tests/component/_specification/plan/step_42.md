# Step 42: Specification gate: support checks

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `gate`. The step contains no coding. It makes sure that the specification defines the entities
   of the support checks and of the dtype audit that Steps 43, 45, 48, 49 and 84 share, and it gets the answers to
   the single-step questions of Steps 43-45.
2. **Prerequisites.** Step 23 (E23.2: E42.1 builds on it). Step 32 (E32.4: E42.6 builds
   on it). Step 17 (Q18.1: Q44.1 refers to it). Step 04 (the facts of the spike of B: if B builds and runs with the
   vendor packages blocked). The step needs no code step, so it can run ahead of the code
   ([plan_step_gate.md](../plan_step_gate.md): 3.3.6). The session of Step 23 also shows the user Q43.1, Q43.2, E42.1 and E42.5
   together with E23.2 ([step_23.md](step_23.md): 5.5), because their answers can need a field of the class `SupportFacts`. This
   step stays the owner of these questions and entities.
3. **Shared entities.**
   1. **E42.1: `SupportFacts`: what E23.2 leaves open, and the functions that build the object.**
      1. Undefined:
         1. Not a point of this entity: the name and the type of each field of the class `SupportFacts`, and its
            structure. E23.2 (Step 23) owns the complete definition of the class (E23.2.2.1), Step 24 creates
            the class from it, and Step 43 does not change the class (plan.md: 3.4.1).
         2. Not a point of this entity: the form of the resolved backend name, and how the class holds a backend
            that is not set and a backend name that xDiT does not know (E23.2.2.1).
         3. Not a point of this entity: the form of the `Sparsity` name (E23.2.2.1).
         4. Answered by item: 3.1.5: when `xdit_runner.py` calls `Spec.unavailable()`, and if it calls it in A. Evidence: the call has
            effects in the process. The requirements `SYMBOL`, `PARAM` and `FIRST_OF` import the vendor module with
            `importlib.import_module()` and keep the result in a cache of the process
            ([requirements.py:38-59](../../../../xfuser/core/attention/requirements.py#L38-L59),
            [requirements.py:203-271](../../../../xfuser/core/attention/requirements.py#L203-L271)). The
            requirements `ARCH` and `CUDA_CAPABILITY` call `torch.cuda.is_available()` and
            `torch.cuda.current_device()`
            ([requirements.py:76-97](../../../../xfuser/core/attention/requirements.py#L76-L97),
            [requirements.py:274-289](../../../../xfuser/core/attention/requirements.py#L274-L289),
            [requirements.py:326-341](../../../../xfuser/core/attention/requirements.py#L326-L341)), and `PLATFORM`
            calls `torch.cuda.is_available()`
            ([requirements.py:292-323](../../../../xfuser/core/attention/requirements.py#L292-L323)). The pre-build
            check runs before `build_runner()` ([instance_a_3_2.md](../instance_a_3_2.md): 3.2.4). The runner sets
            the current CUDA device only by the end of `initialize()`, and `device.configure_mode()` runs after
            `load_model()` ([instance_a_2_2.md](../instance_a_2_2.md): 2.2.6.1.3, [instance_a_4.md](../instance_a_4.md): 4.3, [instance_a_6_1.md](../instance_a_6_1.md): 6.1.3.3). A rank in
            CPU mode "makes no CUDA call" ([instance_a_2_8.md](../instance_a_2_8.md): 2.8.1, 2.8.2.4). In A, no
            check of [instance_a_3_4.md](../instance_a_3_4.md): 3.4.1.2 reads the result;
         5. Answered by item: 3.1.5: if the post-build facts use the result of the pre-build call or call `Spec.unavailable()` again (the
            result of `ARCH` and of `CUDA_CAPABILITY` depends on the current device).
         6. Not a point of this entity: if the class also holds the result of `Spec.unavailable()` of the backend
            that `Spec.fallback` names (E23.2.2.1). E42.5 says which checks of B read the class.
         7. two sources of CUDA calls in a rank that runs in CPU mode: the import of `xfuser.core.attention.registry`, and the calls of
            `Spec.unavailable()` for a backend that requires `PLATFORM`, `ARCH` or `CUDA_CAPABILITY` (item: 3.1.1.4). For each source: what do
            the facts functions do about it, and which assertion about CUDA calls do the tests keep that start a
            rank with the fake runner (Steps 43, 48 and 49, and the tests of Steps 28 and 30 that Step 43 runs
            again)? Evidence from the code: `xfuser/envs.py` makes `PACKAGES_CHECKER = PackagesEnvChecker()` when
            it is imported ([envs.py:404](../../../../xfuser/envs.py#L404-L404)). When
            `torch.cuda.is_available()` is true, `check_aiter()` calls `torch.cuda.current_device()` and can
            import `aiter` ([envs.py:223-232](../../../../xfuser/envs.py#L223-L232),
            [envs.py:388-389](../../../../xfuser/envs.py#L388-L389)).
            [parallel_state.py:11](../../../../xfuser/core/distributed/parallel_state.py#L11-L11) imports
            `xfuser.envs`. Local observation (one run in a CPU process on a machine with a GPU and with `aiter`; a
            machine without a GPU was not run): `import xfuser.core.attention.registry` reaches these lines
            through `xfuser/core/__init__.py`. After it, `torch.cuda.is_initialized()` is true, `sys.modules` has
            `aiter`, and `os.environ` has four more variables. `import xfuser` alone leaves CUDA not initialized.
            The facts functions read the registry (item: 3.1.2.5), and each rank calls
            `pre_build_support_facts(actual)` before `build_runner()`, also a rank with a fake runner, at a time
            when the rank does not know its mode (item: 3.1.1.4). A rank in CPU mode "makes no CUDA call"
            (instance_a_2_8.md: 2.8.1, 2.8.2.4). The two texts are in conflict on such
            a machine. The calls of `Spec.unavailable()` are a separate source: they
            stay also if the import makes no CUDA call. Item: 3.1.5 decides only that the calls run in A and in B, not how they agree with CPU mode.
      2. Fixed by the sources:
         1. E23.2 holds the definition of the class: the name and the type of each field, how the class holds the
            `self` backend and the `cross` backend, the form of the resolved backend name and of the `Sparsity`
            name, and the type of the value that holds the result of `Spec.unavailable()`. A point of the class
            that the location of E23.2 does not answer is a change of an earlier decision: the agent reports it
            to the user (plan.md: 3.4.2).
         2. `SupportFacts` is a frozen dataclass of `harness/support.py`. It holds the xDiT metadata that `support.py`
            and `instance_b.py` need, so that these modules import no `xfuser`. It has one field for the self-attention backend
            and one for the cross-attention backend. A field is a `BackendFacts` or `None` (instance_a_3_4.md: 3.4.2.2).
         3. `BackendFacts` holds the member name of the backend, the names of its `Sparsity` and of its fallback backend or `None`, and
            the result of `Spec.unavailable()` (instance_a_3_4.md: 3.4.2.2;
            [spec.py:248](../../../../xfuser/core/attention/spec.py#L248-L248),
            [spec.py:286](../../../../xfuser/core/attention/spec.py#L286-L286)).
         4. `Spec.unavailable()` returns a text that says why the backend cannot run in this process, or `None`
            ([spec.py:358-361](../../../../xfuser/core/attention/spec.py#L358-L361)).
         5. `pre_build_support_facts(actual)` and `support_facts(config)` of `harness/xdit_runner.py` build the
            object. They read only `actual` or `config` and `xfuser.core.attention.registry`, and no private
            attribute of `xFuserModelRunner` (instance_a_3_4.md: 3.4.2.2;
            [su_unsupported.md](../../su_unsupported.md): 10).
         6. xDiT reads a backend name as the member name of `AttentionBackendType`, without regard to case
            ([test_definition_4.md](../test_definition_4.md): 4).
      3. Candidate owning file: instance_a_3_4.md: 3.4.2.2 (candidate; the user decides).
      4. Used by: Step 43, and Steps 48 and 49 (item: 3.1.1.7: the assertion about CUDA calls of their tests). Step 24
         uses only the class, which E23.2 covers. Step 47 uses the facts functions only through the code of Step
         43.
      5. User decisions: for each backend, `SupportFacts` holds the result of `Spec.unavailable()`, not
         vendor package names, and both facts functions call `Spec.unavailable()`, in A and in B (instance_a_3_4.md: 3.4.2.2).
   2. **E42.2: the conditions of the post-build check.**
      1. Undefined:
         1. the exact list of the conditions that `unsupported_reasons(config, facts)` checks: all conditions of
            instance_a_3_4.md: 3.4.1.2, read from `runner.config` and `facts`, or only the
            conditions that can change after the parse;
         2. for each condition, the field of `runner.config` or of `SupportFacts` that shows it
            (su_unsupported.md: 10 asks for this list).
      2. Fixed by the sources:
         1. The post-build check reads `runner.config`: the `xFuserArgs` object after `__post_init__()`,
            `create_config()` and the constructor of the model (instance_a_3_4.md: 3.4.2.1).
         2. Three steps of xDiT change settings after the parse: `__post_init__()` sets `cache_method` from
            `use_fbcache` and `use_teacache`; it sets `use_hybrid_gemm_schedule` from the `hybrid_gemm_schedule` of a
            `gemm_config` file; the constructor of the model applies the defaults of the model, for example the
            default attention backend (su_unsupported.md: 7). The text gives
            these only as examples of what the post-build check finds ([instance_a_3_3.md](../instance_a_3_3.md): 3.3.4.2; su_unsupported.md: 2).
         3. The pre-build check reads these fields of `actual` and `pre_facts`: `profile`; `cache_method`,
            `use_teacache`, `use_fbcache`; `use_hybrid_attn_schedule`, `use_hybrid_gemm_schedule`,
            `solattn_beta_schedule`, `use_sparseattn_head_balance`, `use_spargeattn_head_balance`;
            `enable_group_cpu_offload`, `enable_sequential_cpu_offload`; `pipefusion_parallel_degree > 1`;
            `fully_shard_degree > 1`; and the sparsity `Sparsity.VSA` or `Sparsity.H3` of each attention backend
            that the flags name (instance_a_3_4.md: 3.4.1.2;
            su_unsupported.md: 1, 9).
         4. [requirements_TD.md](../requirements_TD.md): TD200: the ranks check "after xDiT arguments parser completes and applies all its defaults".
      3. Candidate owning file: instance_a_3_4.md: 3.4.2 (candidate; the user decides).
         su_unsupported.md: 10 names [unsupported.md](../unsupported.md) as the
         place of the list.
      4. Used by: Steps 43 and 48 (the test of the post-build stage). The fault of Step 47 that changes `config` in
         the constructor of the runner gets its field and its value from the test that uses it (E46.1). Step 60
         uses the check only through the code of Step 43.
      5. User decisions: the two-stage check (su_unsupported.md: 2); the conditions that are UNSUPPORTED only in version 1 are in the specification, not in the
         requirements (su_unsupported.md: 1).
   3. **E42.3: the predicate of each flag condition.**
      1. Undefined:
         1. `cache_method` and `solattn_beta_schedule` have the type `Optional[str]` with the default `None`
            ([args.py:299](../../../../xfuser/config/args.py#L299-L299),
            [args.py:384](../../../../xfuser/config/args.py#L384-L384)). Is the condition `is not None`, or a value
            that is true, or a comparison with specific values?
         2. For the `bool` fields of instance_a_3_4.md: 3.4.1.2, is the condition "the field
            is true"? The sources say it only for `profile`.
      2. Fixed by the sources:
         1. The names of the fields, and the thresholds `> 1` for `pipefusion_parallel_degree` and
            `fully_shard_degree` (instance_a_3_4.md: 3.4.1.2).
         2. The condition `profile` is `profile` set to true (su_unsupported.md: 8).
      3. Candidate owning file: instance_a_3_4.md: 3.4.1.2 (candidate; the user decides).
      4. Used by: Step 43. Steps 48 and 60 use the predicates only through the code of Step 43.
      5. User decisions: none.
   4. **E42.4: the reason texts of the instance-level UNSUPPORTED.**
      1. Undefined:
         1. the text of the reason of each condition of E42.2 and E42.5, and which field, flag or backend it names;
         2. how the reason of an expected setting shows the two values, for example for a value object of the
            parser such as `GemmQuantizationSpec`;
         3. if the reason of [requirements_IB.md](../requirements_IB.md): IB80 contains the text of `Spec.unavailable()`. Evidence: that text can contain `; `
            ([requirements.py:159-166](../../../../xfuser/core/attention/requirements.py#L159-L166),
            [requirements.py:260-264](../../../../xfuser/core/attention/requirements.py#L260-L264)), which is also
            the separator of the reasons in the record, and it can differ between machines;
         4. the order of the reasons in the record. The text says only that the reasons of the extension point come
            after the reasons of `support.py` (instance_a_3_4.md: 3.4.1-3.4.2).
      2. Fixed by the sources:
         1. The record is `status=UNSUPPORTED reason=<reasons>`, with all reasons of the stage joined by `; ` ([requirements_RL.md](../requirements_RL.md): RL40,
            TD200; instance_a_3_4.md: 3.4.4).
         2. The reason of an expected setting names the field and both values
            (instance_a_3_4.md: 3.4.3).
         3. The launcher copies the reason of the record of the lowest rank to the cases (TD120.1;
            instance_a_3_4.md: 3.4.4; [su_processes.md](../../su_processes.md): 13).
      3. Candidate owning file: instance_a_3_4.md: 3.4.4 (candidate; the user decides).
      4. Used by: Steps 43, 48, 49. Step 60 compares the reason of the launcher records with the reason of the rank
         records, and Step 67 copies the reason into its messages: they do not depend on the text.
      5. User decisions: one record with all reasons (instance_a_3_4.md: 3.4.4).
   5. **E42.5: the IB80 checks of B.**
      1. Undefined:
         1. Answered by item: 3.5.5: the predicate for a backend that cannot run in B on the result of `Spec.unavailable()`: each result
            that is not `None`, or only a result that a blocked package causes. Evidence: the result is also not
            `None` for causes that are not packages. For example, `CUDNN` requires `PLATFORM("cuda")`
            ([spec.py:40-52](../../../../xfuser/core/attention/backends/sdpa/spec.py#L40-L52)), and `AITER_FLYDSL`
            requires `ARCH("gfx1201")`
            ([spec.py:16](../../../../xfuser/core/attention/backends/aiter_flydsl/spec.py#L16-L16)). It is also not
            `None` for a package that is not installed. Without a reason of IB80, xDiT raises `RuntimeError` for
            such a backend
            ([runtime_state.py:287-290](../../../../xfuser/core/distributed/runtime_state.py#L287-L290)), and B
            ends as a crash ([requirements_IA.md](../requirements_IA.md): IA80);
         2. Answered by item: 3.5.5: if the check reads the list of the blocked vendor packages from the one place of E32.2, or uses only
            the result of `Spec.unavailable()`;
         3. which backends each stage checks: in the pre-build stage, `attention_backend` and
            `cross_attention_backend` of `actual` when they are set; in the post-build stage, the two fields of
            `runner.config`. Confirm, and say if the post-build stage reports again a backend that the pre-build
            stage accepted.
      2. Fixed by the sources:
         1. An attention backend that declares a fallback or a sparsity, or that xDiT reports as unavailable in B for any cause, makes B
            UNSUPPORTED (IB80, RL40; test_definition_4.md: 4).
         2. The checks run in two stages: `pre_build_support_reasons(actual, pre_facts)` for the backends that the
            flags name, before `_validate_config()` runs, and `support_reasons(config, facts)` after
            `build_runner()`, which also covers the defaults that the model applies
            ([instance_a_2_4.md](../instance_a_2_4.md): 2.4.1, instance_a_3_4.md: 3.4.1.3; [su_instance_b.md](../../su_instance_b.md): 13.2, 16).
         3. Both methods read `SupportFacts`. `instance_b.py` makes no lookup in the attention registry
            (su_instance_b.md: 16).
         4. A fallback inside the implementation of a backend is not a declared fallback: `TRITON_VSA_H3` has no
            `fallback` in its `Spec`. The condition `Sparsity.H3` covers it
            (su_instance_b.md: 16; su_unsupported.md: 9).
         5. A is not UNSUPPORTED for a backend that cannot run: no condition of TD200 or of
            instance_a_3_4.md: 3.4.1.2 names it.
         6. E32.2 (Step 32) owns the list of the blocked vendor packages and its one place in the code. This
            entity does not ask the list again.
      3. Candidate owning file: [instance_b.md](../instance_b.md) (candidate; the user decides).
      4. Used by: Steps 43, 49. Step 60 uses the checks only through the code of Step 43. A fault of Step 47 that a test
         of IB80 needs gets its values from that test (E46.1, Q49.1). Q49.1 (Step 46) builds on this entity.
      5. User decisions: the two stages (su_instance_b.md: 16); each result of `Spec.unavailable()` that is not `None`
         makes B UNSUPPORTED, without a use of the list of the blocked vendor packages; each sparsity makes B UNSUPPORTED; other causes for which xDiT rejects a backend stay a crash (instance_a_3_4.md: 3.4.2.3).
   6. **E42.6: the rule of the dtype audit (IB30).**
      1. Undefined:
         1. which dtypes of an operation the audit checks: the dtypes of the tensor arguments, of the results, or of
            both. IB30 says "all dtypes used to run the model";
         2. Answered by the sources: "less precision than the reference dtype" (IB30) is "less mantissa bits" than
            the reference dtype (IB18), so the audit decides it with the mantissa helper of E32.4 (Step 32; item: E42.6.2.3). Open is only what the audit does for a boolean dtype, an integer dtype, a complex dtype and `float4_e2m1fn_x2`:
            IB18 excludes boolean and integer dtypes from the cast and does not say if the audit warns about
            them. The helper gives `None` for these dtypes and for complex dtypes, which means only that B does not cast them. It has a result for the
            floating-point dtypes outside the permitted input dtypes, except for `float4_e2m1fn_x2`, for which it raises an exception ([instance_b_new.md](../instance_b_new.md): 4.1-4.4);
         3. what a "custom call" is: which operations or operator namespaces. Evidence: with `gloo`,
            `torch.distributed.barrier()` and `all_gather_object()` dispatch `c10d` operations that are not `aten`
            operations ([_facts/dispatch-mode-harness-ops.md](../_facts/dispatch-mode-harness-ops.md): fact 2; the fact has
            no observation for NCCL). The configurations of [index.md](../index.md): 2.2.3 use
            `ulysses_degree` 8, so the model run has communication between the ranks. No source says if these
            operations are custom calls;
         4. the output: the stream (stdout or stderr), the text of a warning, which ranks print, and if a warning
            that repeats (the same operation and the same dtype) prints one time or each time.
      2. Fixed by the sources:
         1. A `TorchDispatchMode` audit checks all dtypes that the model run and the replays use. It warns about
            dtypes with less precision than the reference dtype, and about custom calls. It does not fail. It only
            prints a warning, and the warnings are not recorded (IB30; su_instance_b.md: 6).
         2. `model_execution_context()` enables the audit. The rank enters it only around `runner.run(input_args)`
            and around `target(*args, **kwargs)` of RL100.4. `pause_audit()` is a re-entrant counter inside the
            `TorchDispatchMode`, and the capture enters it around its own work. Thus the saves, clones, reads,
            casts, comparisons, the gather and the barriers of the harness give no warning
            (instance_a_2_4.md: 2.4.1, [instance_a_5_1.md](../instance_a_5_1.md): 5.1.4, [instance_a_5_2.md](../instance_a_5_2.md): 5.2.3-5.2.4, [instance_a_7_2.md](../instance_a_7_2.md): 7.2.4;
            su_instance_b.md: 13.4, 17).
         3. A data dtype "offers less precision (less mantissa bits) than the reference dtype" (IB18), and IB30
            uses the same words for the dtypes of the audit. E32.4 (Step 32) owns the helper that holds this rule
            one time in the code.
         4. An `Exception` of the code of the audit itself is an audit issue, not a warning of IB30. IB35 and
            instance_a_2_4.md: 2.4.1, 2.4.4 say what the rank does with it and what it prints to stderr. This entity asks only about
            the warnings of IB30.
      3. Candidate owning file: instance_b.md (candidate; the user decides).
      4. Used by: Steps 45, 49; Step 84 documents the limitation that the warnings are not recorded.
      5. User decisions: the places of the audit and of its pause
         (su_instance_b.md: 17).
4. **Single-step questions.**
   1. Step 43:
      1. **Q43.1.** Answered in Step 23: instance_a_3_4.md: 3.4.2.2.2. What do `pre_build_support_facts(actual)` and `support_facts(config)` do for a backend name that
         is not a member of `AttentionBackendType`: do they raise, or do they hold no data for that backend, so
         that the build of xDiT rejects the name? Evidence: xDiT raises `ValueError` for such a name in the build
         ([base_model.py:118-124](../../../../xfuser/model_executor/models/runner_models/base_model.py#L118-L124)).
         The harness does not check the backend names during collection, and "A wrong name thus shows only in B,
         after A ran" (test_definition_4.md: 4).
         With the xDiT runner, both answers end
         the instance as a crash (IA80) if no other check of the pre-build stage stops it; they differ in the exception that the rank log shows. E23.2.2.1
         owns how the class holds such a backend. An answer that needs a value that the class does not permit is
         a change of an earlier decision (plan.md: 3.4.2).
      2. **Q43.2.** Answered in Step 23: instance_a_3_4.md: 3.4.2.2.2. What does `support_facts(config)` hold for `self` when `config.attention_backend` is `None`?
         Evidence: a fake
         runner can make `config` with `xFuserArgs.from_runner_args(args)`
         (instance_a_2_2.md: 2.2.6.1.1), without the defaults of a model, and the default of
         the field is `None` ([args.py:304](../../../../xfuser/config/args.py#L304-L304)). The limit of Q43.1 on
         the answer applies here too.
   2. Step 44:
      1. **Q44.1.** What are the texts of the warnings of [requirements_FD.md](../requirements_FD.md): FD30.5 and of FD30.4, and can a text contain a value that
         differs between the ranks, for example an address or a remainder? Evidence: the sources give the content
         of the two warnings of FD30.5 ("names the inputs on these storages"; "names both the inputs of the kept
         dtype and the inputs of each dtype that got a clone"; [instance_a_5_3.md](../instance_a_5_3.md): 5.3.4.3, 5.3.5.4) and one example text for FD30.4 ([instance_a_7_5.md](../instance_a_7_5.md): 7.5.3), not the
         texts. [requirements_PM.md](../requirements_PM.md): PM90 gives one pytest warning for each call, instance and warning text, and names the ranks whose
         records have the text, so the text decides how many warnings the user sees. Q18.1 (Step 17) asks the same
         for the reason texts of `UnsupportedData`; the two answers must agree.
   3. Step 45: none. E42.6 holds the open points of IB30.
5. **Procedure** (plan_step_gate.md: 3.3.4).
   1. The agent that runs this step compares each entity of item: 3 with the sources. It does not ask again what the
      sub-items "Fixed by the sources" cite.
   2. It shows the user the exact list of what is not defined, and the questions of item: 4. Then it stops. It
      writes no code and no provisional answer.
   3. The user has the specification updated in a specification session, and answers the questions of item: 4.
   4. The agent checks each entity again. It writes the file and the section of each definition into the table of
      item: 6. That location is authoritative for the later steps, also when its file is in the list of
      plan.md: 1.3 (plan.md: 1.1.4). It writes each answer into item 5
      of the step that uses it (Steps 43 and 44).
   5. Each of these edits is a protected document modification that the user approves
      (plan.md: 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E42.1 | |
   | E42.2 | |
   | E42.3 | |
   | E42.4 | |
   | E42.5 | |
   | E42.6 | |

7. **Pass criteria** (plan_step_gate.md: 3.3.4.5, 3.3.5). Each row of the table of item: 6 has a
   location, and the specification text at that location answers every question of the entity. [step_43.md](step_43.md): 5 and [step_44.md](step_44.md): 5 holds an answer for each question of item: 4. Blocking by entity: Step 43 needs E42.1-E42.5, Q43.1
   and Q43.2; Step 44 needs only the answer to Q44.1; Step 45 needs only E42.6; Steps 48, 49 and 84 need the
   entities of this step that their item 2 names.
