# Stage 3: hardening of the rank program

Master index: [plan.md](../plan.md). This file holds Steps 42-51. Stages 1 and 2 give the best-case path of the rank
program of A and B. Stage 3 adds the parts that this path leaves out: the support checks with the instance-level
UNSUPPORTED (RL40, TD200, IB80), the memory sharing that the data files cannot keep and the alignment warnings (FD30.5,
FD30.4), and the dtype audit of B (IB30). Then it tests the failure paths of the rank program on several ranks with the
fake runner (HL140), tests the data files on a GPU, and makes the xDiT changes that a spike, a milestone or a step
showed to be necessary (HL90). Step 42 is the specification gate of the support checks, and Step 46 is the specification
gate of the tests of the harness: its shared entities also serve the tests of Stage 4
([stage_4_launcher.md](stage_4_launcher.md)), Stage 6
([stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md)), Stage 7
([stage_7_pytest_integration.md](stage_7_pytest_integration.md)) and Stage 8
([stage_8_wan22_and_closure.md](stage_8_wan22_and_closure.md)). The launcher is not a part of this stage: each test that
needs ranks starts torchrun directly, as the tests of Steps 30 and 40 do.

## Step 42: Specification gate: support checks

1. **Type and goal.** `gate`. The step contains no coding. It makes sure that the specification defines the entities
   of the support checks and of the dtype audit that Steps 43, 45, 48, 49 and 84 share, and it gets the answers to
   the single-step questions of Steps 43-45.
2. **Prerequisites.** Step 23 (E23.2: E42.1 builds on it). Step 32 (E32.2: E42.5 builds on it; E32.4: E42.6 builds
   on it). Step 17 (Q18.1: Q44.1 refers to it). Step 04 (the facts of the spike of B: if B builds and runs with the
   vendor packages blocked). The step needs no code step, so it can run ahead of the code
   ([plan.md](../plan.md) section 3.3.6). The session of Step 23 also shows the user Q43.1, Q43.2, E42.1 and E42.5
   together with E23.2 (Step 23.5.5), because their answers can need a field of the class `SupportFacts`. This
   step stays the owner of these questions and entities.
3. **Shared entities.**
   1. **E42.1: `SupportFacts`: what E23.2 leaves open, and the functions that build the object.**
      1. Undefined:
         1. Not a point of this entity: the name and the type of each field of the class `SupportFacts`, and its
            structure. E23.2 (Step 23) owns the complete definition of the class (E23.2.2.1), Step 24 creates
            the class from it, and Step 43 does not change the class ([plan.md](../plan.md) section 3.4.1).
         2. Not a point of this entity: the form of the resolved backend name, and how the class holds a backend
            that is not set and a backend name that xDiT does not know (E23.2.2.1).
         3. Not a point of this entity: the form of the `Sparsity` name (E23.2.2.1).
         4. when `xdit_runner.py` calls `Spec.unavailable()`, and if it calls it in A. Evidence: the call has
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
            check runs before `build_runner()` ([instance_a.md](../instance_a.md) section 3.2.4). The runner sets
            the current CUDA device only by the end of `initialize()`, and `device.configure_mode()` runs after
            `load_model()` ([instance_a.md](../instance_a.md) sections 2.2.6.1.3, 4.3 and 6.1.3.3). A rank in
            CPU mode "makes no CUDA call" ([instance_a.md](../instance_a.md) sections 2.8.1 and 2.8.2.4). In A, no
            check of [instance_a.md](../instance_a.md) section 3.4.1.2 reads the result;
         5. if the post-build facts use the result of the pre-build call or call `Spec.unavailable()` again (the
            result of `ARCH` and of `CUDA_CAPABILITY` depends on the current device).
         6. Not a point of this entity: if the class also holds the result of `Spec.unavailable()` of the backend
            that `Spec.fallback` names (E23.2.2.1). E42.5 says which checks of B read the class.
         7. the effects of the import of `xfuser.core.attention.registry` in a rank that runs in CPU mode: what do
            the facts functions do about them, and which assertion about CUDA calls do the tests keep that start a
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
            The facts functions read the registry (item 2.5), and each rank calls
            `pre_build_support_facts(actual)` before `build_runner()`, also a rank with a fake runner, at a time
            when the rank does not know its mode (item 1.4). A rank in CPU mode "makes no CUDA call"
            ([instance_a.md](../instance_a.md) sections 2.8.1 and 2.8.2.4). The two texts are in conflict on such
            a machine. No answer to item 1.4 removes the effect, because it comes from the import and not from
            `Spec.unavailable()`.
      2. Fixed by the sources:
         1. E23.2 holds the definition of the class: the name and the type of each field, how the class holds the
            `self` backend and the `cross` backend, the form of the resolved backend name and of the `Sparsity`
            name, and the type of the value that holds the result of `Spec.unavailable()`. A point of the class
            that the location of E23.2 does not answer is a change of an earlier decision: the agent reports it
            to the user ([plan.md](../plan.md) section 3.4.2).
         2. `SupportFacts` is a frozen dataclass of `harness/support.py`. It holds the xDiT metadata that `support.py`
            and `instance_b.py` need, so that these modules import no `xfuser`. It has data for each selected
            attention backend: `self` and, if set, `cross` ([instance_a.md](../instance_a.md) section 3.4.2.2).
         3. For each backend, it holds the resolved backend name, the declared `Sparsity` name or `None`, and if its
            `Spec` declares a fallback ([instance_a.md](../instance_a.md) section 3.4.2.2;
            [spec.py:248](../../../../xfuser/core/attention/spec.py#L248-L248),
            [spec.py:286](../../../../xfuser/core/attention/spec.py#L286-L286)).
         4. `Spec.unavailable()` returns a text that says why the backend cannot run in this process, or `None`
            ([spec.py:358-361](../../../../xfuser/core/attention/spec.py#L358-L361)).
         5. `pre_build_support_facts(actual)` and `support_facts(config)` of `harness/xdit_runner.py` build the
            object. They read only `actual` or `config` and `xfuser.core.attention.registry`, and no private
            attribute of `xFuserModelRunner` ([instance_a.md](../instance_a.md) section 3.4.2.2;
            [spec_update.md](../../spec_update.md) `unsupported.md`: 10).
         6. xDiT reads a backend name as the member name of `AttentionBackendType`, without regard to case
            ([test_definition.md](../test_definition.md) section 4).
      3. Candidate owning file: [instance_a.md](../instance_a.md) section 3.4.2.2 (candidate; the user decides).
      4. Used by: Step 43, and Steps 48 and 49 (item 1.7: the assertion about CUDA calls of their tests). Step 24
         uses only the class, which E23.2 covers. Step 47 uses the facts functions only through the code of Step
         43.
      5. User decisions: for each backend, `SupportFacts` holds the result of `Spec.unavailable()`, not
         vendor package names. [instance_a.md](../instance_a.md) section 3.4.2.2 says "the tuple of vendor package
         names its `Spec` requires", and [spec_update.md](../../spec_update.md) (`xdit_changes.md`: 7) says "vendor
         packages". E23.2 owns the change of this text.
   2. **E42.2: the conditions of the post-build check.**
      1. Undefined:
         1. the exact list of the conditions that `unsupported_reasons(config, facts)` checks: all conditions of
            [instance_a.md](../instance_a.md) section 3.4.1.2, read from `runner.config` and `facts`, or only the
            conditions that can change after the parse;
         2. for each condition, the field of `runner.config` or of `SupportFacts` that shows it
            ([spec_update.md](../../spec_update.md) `unsupported.md`: 10 asks for this list).
      2. Fixed by the sources:
         1. The post-build check reads `runner.config`: the `xFuserArgs` object after `__post_init__()`,
            `create_config()` and the constructor of the model ([instance_a.md](../instance_a.md) section 3.4.2.1).
         2. Three steps of xDiT change settings after the parse: `__post_init__()` sets `cache_method` from
            `use_fbcache` and `use_teacache`; it sets `use_hybrid_gemm_schedule` from the `hybrid_gemm_schedule` of a
            `gemm_config` file; the constructor of the model applies the defaults of the model, for example the
            default attention backend ([spec_update.md](../../spec_update.md) `unsupported.md`: 7). The text gives
            these only as examples of what the post-build check finds ([instance_a.md](../instance_a.md) section
            3.3.4.2; [spec_update.md](../../spec_update.md) `unsupported.md`: 2).
         3. The pre-build check reads these fields of `actual` and `pre_facts`: `profile`; `cache_method`,
            `use_teacache`, `use_fbcache`; `use_hybrid_attn_schedule`, `use_hybrid_gemm_schedule`,
            `solattn_beta_schedule`, `use_sparseattn_head_balance`, `use_spargeattn_head_balance`;
            `enable_group_cpu_offload`, `enable_sequential_cpu_offload`; `pipefusion_parallel_degree > 1`;
            `fully_shard_degree > 1`; and the sparsity `Sparsity.VSA` or `Sparsity.H3` of each attention backend
            that the flags name ([instance_a.md](../instance_a.md) section 3.4.1.2;
            [spec_update.md](../../spec_update.md) `unsupported.md`: 1, 9).
         4. TD200: the ranks check "after xDiT arguments parser completes and applies all its defaults".
      3. Candidate owning file: [instance_a.md](../instance_a.md) section 3.4.2 (candidate; the user decides).
         [spec_update.md](../../spec_update.md) (`unsupported.md`: 10) names [unsupported.md](../unsupported.md) as the
         place of the list.
      4. Used by: Steps 43 and 48 (the test of the post-build stage). The fault of Step 47 that changes `config` in
         the constructor of the runner gets its field and its value from the test that uses it (E46.1). Step 60
         uses the check only through the code of Step 43.
      5. User decisions: the two-stage check ([spec_update.md](../../spec_update.md) `unsupported.md`:
         2); the conditions that are UNSUPPORTED only in version 1 are in the specification, not in the
         requirements ([spec_update.md](../../spec_update.md) `unsupported.md`: 1).
   3. **E42.3: the predicate of each flag condition.**
      1. Undefined:
         1. `cache_method` and `solattn_beta_schedule` have the type `Optional[str]` with the default `None`
            ([args.py:299](../../../../xfuser/config/args.py#L299-L299),
            [args.py:384](../../../../xfuser/config/args.py#L384-L384)). Is the condition `is not None`, or a value
            that is true, or a comparison with specific values?
         2. For the `bool` fields of [instance_a.md](../instance_a.md) section 3.4.1.2, is the condition "the field
            is true"? The sources say it only for `profile`.
      2. Fixed by the sources:
         1. The names of the fields, and the thresholds `> 1` for `pipefusion_parallel_degree` and
            `fully_shard_degree` ([instance_a.md](../instance_a.md) section 3.4.1.2).
         2. The condition `profile` is `profile` set to true ([spec_update.md](../../spec_update.md)
            `unsupported.md`: 8).
      3. Candidate owning file: [instance_a.md](../instance_a.md) section 3.4.1.2 (candidate; the user decides).
      4. Used by: Step 43. Steps 48 and 60 use the predicates only through the code of Step 43.
      5. User decisions: none.
   4. **E42.4: the reason texts of the instance-level UNSUPPORTED.**
      1. Undefined:
         1. the text of the reason of each condition of E42.2 and E42.5, and which field, flag or backend it names;
         2. how the reason of an expected setting shows the two values, for example for a value object of the
            parser such as `GemmQuantizationSpec`;
         3. if the reason of IB80 contains the text of `Spec.unavailable()`. Evidence: that text can contain `; `
            ([requirements.py:159-166](../../../../xfuser/core/attention/requirements.py#L159-L166),
            [requirements.py:260-264](../../../../xfuser/core/attention/requirements.py#L260-L264)), which is also
            the separator of the reasons in the record, and it can differ between machines;
         4. the order of the reasons in the record. The text says only that the reasons of the extension point come
            after the reasons of `support.py` ([instance_a.md](../instance_a.md) sections 3.4.1 and 3.4.2).
      2. Fixed by the sources:
         1. The record is `status=UNSUPPORTED reason=<reasons>`, with all reasons of the stage joined by `; ` (RL40,
            TD200; [instance_a.md](../instance_a.md) section 3.4.4).
         2. The reason of an expected setting names the field and both values
            ([instance_a.md](../instance_a.md) section 3.4.3).
         3. The launcher copies the reason of the record of the lowest rank to the cases (TD120.1;
            [instance_a.md](../instance_a.md) section 3.4.4; [spec_update.md](../../spec_update.md) `processes.md`:
            13).
      3. Candidate owning file: [instance_a.md](../instance_a.md) section 3.4.4 (candidate; the user decides).
      4. Used by: Steps 43, 48, 49. Step 60 compares the reason of the launcher records with the reason of the rank
         records, and Step 67 copies the reason into its messages: they do not depend on the text.
      5. User decisions: one record with all reasons ([instance_a.md](../instance_a.md) section 3.4.4).
   5. **E42.5: the IB80 checks of B.**
      1. Undefined:
         1. the predicate for "needs a blocked vendor package" on the result of `Spec.unavailable()`: each result
            that is not `None`, or only a result that a blocked package causes. Evidence: the result is also not
            `None` for causes that are not packages. For example, `CUDNN` requires `PLATFORM("cuda")`
            ([spec.py:40-52](../../../../xfuser/core/attention/backends/sdpa/spec.py#L40-L52)), and `AITER_FLYDSL`
            requires `ARCH("gfx1201")`
            ([spec.py:16](../../../../xfuser/core/attention/backends/aiter_flydsl/spec.py#L16-L16)). It is also not
            `None` for a package that is not installed. Without a reason of IB80, xDiT raises `RuntimeError` for
            such a backend
            ([runtime_state.py:287-290](../../../../xfuser/core/distributed/runtime_state.py#L287-L290)), and B
            ends as a crash (IA80);
         2. if the check reads the list of the blocked vendor packages from the one place of E32.2, or uses only
            the result of `Spec.unavailable()`;
         3. which backends each stage checks: in the pre-build stage, `attention_backend` and
            `cross_attention_backend` of `actual` when they are set; in the post-build stage, the two fields of
            `runner.config`. Confirm, and say if the post-build stage reports again a backend that the pre-build
            stage accepted.
      2. Fixed by the sources:
         1. An attention backend that declares a fallback, or that needs a blocked vendor package, makes B
            UNSUPPORTED (IB80, RL40; [test_definition.md](../test_definition.md) section 4).
         2. The checks run in two stages: `pre_build_support_reasons(actual, pre_facts)` for the backends that the
            flags name, before `_validate_config()` runs, and `support_reasons(config, facts)` after
            `build_runner()`, which also covers the defaults that the model applies
            ([instance_a.md](../instance_a.md) sections 2.4.1 and 3.4.1.3; [spec_update.md](../../spec_update.md)
            `instance_b.md`: 13.2, 16).
         3. Both methods read `SupportFacts`. `instance_b.py` makes no lookup in the attention registry
            ([spec_update.md](../../spec_update.md) `instance_b.md`: 16).
         4. A fallback inside the implementation of a backend is not a declared fallback: `TRITON_VSA_H3` has no
            `fallback` in its `Spec`. The condition `Sparsity.H3` covers it
            ([spec_update.md](../../spec_update.md) `instance_b.md`: 16; `unsupported.md`: 9).
         5. A is not UNSUPPORTED for a backend that cannot run: no condition of TD200 or of
            [instance_a.md](../instance_a.md) section 3.4.1.2 names it.
         6. E32.2 (Step 32) owns the list of the blocked vendor packages and its one place in the code. This
            entity does not ask the list again.
      3. Candidate owning file: [instance_b.md](../instance_b.md) (candidate; the user decides).
      4. Used by: Steps 43, 49. Step 60 uses the checks only through the code of Step 43. A fault of Step 47 that a test
         of IB80 needs gets its values from that test (E46.1, Q49.1). Q49.1 (Step 46) builds on this entity.
      5. User decisions: the two stages ([spec_update.md](../../spec_update.md) `instance_b.md`: 16).
   6. **E42.6: the rule of the dtype audit (IB30).**
      1. Undefined:
         1. which dtypes of an operation the audit checks: the dtypes of the tensor arguments, of the results, or of
            both. IB30 says "all dtypes used to run the model";
         2. Answered by the sources: "less precision than the reference dtype" (IB30) is "less mantissa bits" than
            the reference dtype (IB18), so the audit decides it with the mantissa helper of E32.4 (Step 32; item
            2.3). Open is only what the audit does for a boolean dtype, an integer dtype and a complex dtype:
            IB18 excludes boolean and integer dtypes from the cast and does not say if the audit warns about
            them, and E32.4 holds the open result of the helper for complex dtypes and for floating-point dtypes
            outside the permitted input dtypes;
         3. what a "custom call" is: which operations or operator namespaces. Evidence: with `gloo`,
            `torch.distributed.barrier()` and `all_gather_object()` dispatch `c10d` operations that are not `aten`
            operations ([dispatch-mode-harness-ops.md](../_facts/dispatch-mode-harness-ops.md) fact 2; the fact has
            no observation for NCCL). The configurations of [index.md](../index.md) section 2.2.3 use
            `ulysses_degree` 8, so the model run has communication between the ranks. No source says if these
            operations are custom calls;
         4. the output: the stream (stdout or stderr), the text of a warning, which ranks print, and if a warning
            that repeats (the same operation and the same dtype) prints one time or each time.
      2. Fixed by the sources:
         1. A `TorchDispatchMode` audit checks all dtypes that the model run and the replays use. It warns about
            dtypes with less precision than the reference dtype, and about custom calls. It does not fail. It only
            prints a warning, and the warnings are not recorded (IB30; [spec_update.md](../../spec_update.md)
            `instance_b.md`: 6).
         2. `model_execution_context()` enables the audit. The rank enters it only around `runner.run(input_args)`
            and around `target(*args, **kwargs)` of RL100.4. `pause_audit()` is a re-entrant counter inside the
            `TorchDispatchMode`, and the capture enters it around its own work. Thus the saves, clones, reads,
            casts, comparisons, the gather and the barriers of the harness give no warning
            ([instance_a.md](../instance_a.md) sections 2.4.1, 5.1.4, 5.2.3, 5.2.4 and 7.2.4;
            [spec_update.md](../../spec_update.md) `instance_b.md`: 13.4, 17).
         3. A data dtype "offers less precision (less mantissa bits) than the reference dtype" (IB18), and IB30
            uses the same words for the dtypes of the audit. E32.4 (Step 32) owns the helper that holds this rule
            one time in the code.
      3. Candidate owning file: [instance_b.md](../instance_b.md) (candidate; the user decides).
      4. Used by: Steps 45, 49; Step 84 documents the limitation that the warnings are not recorded.
      5. User decisions: the places of the audit and of its pause
         ([spec_update.md](../../spec_update.md) `instance_b.md`: 17).
4. **Single-step questions.**
   1. Step 43:
      1. **Q43.1.** What do `pre_build_support_facts(actual)` and `support_facts(config)` do for a backend name that
         is not a member of `AttentionBackendType`: do they raise, or do they hold no data for that backend, so
         that the build of xDiT rejects the name? Evidence: xDiT raises `ValueError` for such a name in the build
         ([base_model.py:118-124](../../../../xfuser/model_executor/models/runner_models/base_model.py#L118-L124)).
         The harness does not check the backend names during collection, and "A wrong name thus shows only in B,
         after A ran" ([test_definition.md](../test_definition.md) section 4).
         [instance_a.md](../instance_a.md) section 3.4.2.2 does not say what the two functions do. Both answers end
         the instance as a crash (IA80); they differ in the exception that the rank log shows. E23.2.2.1
         owns how the class holds such a backend. An answer that needs a value that the class does not permit is
         a change of an earlier decision ([plan.md](../plan.md) section 3.4.2).
      2. **Q43.2.** What does `support_facts(config)` hold for `self` when `config.attention_backend` is `None`?
         Evidence: [instance_a.md](../instance_a.md) section 3.4.2.2 names `self` without the words "if set". A fake
         runner can make `config` with `xFuserArgs.from_runner_args(args)`
         ([instance_a.md](../instance_a.md) section 2.2.6.1.1), without the defaults of a model, and the default of
         the field is `None` ([args.py:304](../../../../xfuser/config/args.py#L304-L304)). The limit of Q43.1 on
         the answer applies here too.
   2. Step 44:
      1. **Q44.1.** What are the texts of the warnings of FD30.5 and of FD30.4, and can a text contain a value that
         differs between the ranks, for example an address or a remainder? Evidence: the sources give the content
         of the two warnings of FD30.5 ("names the inputs on these storages"; "names both the inputs of the kept
         dtype and the inputs of each dtype that got a clone"; [instance_a.md](../instance_a.md) sections 5.3.4.3
         and 5.3.5.4) and one example text for FD30.4 ([instance_a.md](../instance_a.md) section 7.5.3), not the
         texts. PM90 gives one pytest warning for each call, instance and warning text, and names the ranks whose
         records have the text, so the text decides how many warnings the user sees. Q18.1 (Step 17) asks the same
         for the reason texts of `UnsupportedData`; the two answers must agree.
   3. Step 45: none. E42.6 holds the open points of IB30.
5. **Procedure** ([plan.md](../plan.md) section 3.3.4).
   1. The agent that runs this step compares each entity of item 3 with the sources. It does not ask again what the
      sub-items "Fixed by the sources" cite.
   2. It shows the user the exact list of what is not defined, and the questions of item 4. Then it stops. It
      writes no code and no provisional answer.
   3. The user has the specification updated in a specification session, and answers the questions of item 4.
   4. The agent checks each entity again. It writes the file and the section of each definition into the table of
      item 6. That location is authoritative for the later steps, also when its file is in the list of
      [plan.md](../plan.md) section 1.3 ([plan.md](../plan.md) section 1.1.4). It writes each answer into item 5
      of the step that uses it (Steps 43 and 44).
   5. Each of these edits is a protected document modification that the user approves
      ([plan.md](../plan.md) section 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E42.1 | |
   | E42.2 | |
   | E42.3 | |
   | E42.4 | |
   | E42.5 | |
   | E42.6 | |

7. **Pass criteria** ([plan.md](../plan.md) sections 3.3.4.5 and 3.3.5). Each row of the table of item 6 has a
   location, and the specification text at that location answers every question of the entity. Item 5 of Step 43
   and of Step 44 holds an answer for each question of item 4. Blocking by entity: Step 43 needs E42.1-E42.5, Q43.1
   and Q43.2; Step 44 needs only the answer to Q44.1; Step 45 needs only E42.6; Steps 48, 49 and 84 need the
   entities of this step that their item 2 names.

## Step 43: Support checks, their calls in the rank program, and IB80

1. **Type and goal.** `code`. Add the pre-build and the post-build support check to `harness/support.py`, which
   Step 24 created with the class `SupportFacts`. Add the two functions of `harness/xdit_runner.py` that build
   `SupportFacts`, the calls of both checks at the two places that Step 28 holds in `harness/instance_rank.py`,
   and the two IB80 methods of `InstanceB`. After this step, a rank of A or B that cannot run its configuration
   ends with the instance-level record `status=UNSUPPORTED` and the exit code 1 (RL40, TD200, IB80).
2. **Prerequisites.** Step 21 (`xdit_runner.py` with `parse_flags()` and `build_runner()`). Step 22 (the fake runner
   for the tests). Step 24 (`ExtensionPoints` with `pre_build_support_reasons()` and `support_reasons()`, and
   `support.py` with `SupportFacts`). Step 28 (`instance_rank.py` with the two places of the support check). Step 34
   (`InstanceB`, with the list of the blocked vendor packages). Step 05 (the shared flag builder, for the test of
   item 8.2). Step 30 (its test runs again in item 8.7). Step 01 (gate: E01.1 and E01.2, for the tests of item 8.5
   that start a rank with a factory of the test module). Step 17 (gate: E17.8, for the same tests). Step 23 (gate:
   E23.2). Step 32 (gate: E32.2). Step 42 (gate: E42.1-E42.5; Q43.1 and Q43.2 answered).
3. **Target files.**
   1. `xDiT/tests/component/harness/support.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness/xdit_runner.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   3. `xDiT/tests/component/harness/instance_rank.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   4. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   5. `<harness tests>/test_support.py` (suggested; location from Step 01).
   6. `<harness tests>/test_support_facts.py` (suggested; location from Step 01).
   7. `<harness tests>/test_support_rank.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) RL40, TD90, TD200, IB80, IA80, HL100, HL140.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.2.3, 2.3, 2.4.1, 2.6.2, 2.7.1, 2.7.3,
      3.2.4, 3.3.4 and 3.4; [test_definition.md](../test_definition.md) sections 3.2.4 and 4; the definitions that
      the location tables name for E42.1-E42.5 (Step 42), E23.2 (Step 23) and E32.2 (Step 32).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`unsupported.md`: 1, 2, 6-11; `instance_b.md`: 2, 13.2,
      16; `xdit_changes.md`: 7; `harness_tests.md (new file)`: 12, 17, 19).
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q43.1: not answered (asked in Step 42).
   2. Q43.2: not answered (asked in Step 42).
6. **Scope and key invariants.**
   1. `support.py` holds `SupportFacts`, `pre_build_unsupported_reasons()` and `unsupported_reasons()`. The two
      functions are pure functions of the parsed flags, `runner.config`, `SupportFacts` and `expected_fields`. The
      module has no dependency: no torch, no xfuser, no rank log and no pytest
      ([instance_a.md](../instance_a.md) section 2.3). The rank imports it before `process_setup()`
      ([instance_a.md](../instance_a.md) section 2.3.3).
   2. Step 24 created `support.py` with the class `SupportFacts`, from the definition of E23.2. This step adds the
      two functions to the file. If the location of E23.2 puts the class into another module, this step creates
      `support.py` with the two functions and uses the class from that module. It does not change the class, and
      it does not change the signatures of the extension points ([plan.md](../plan.md) section 3.4.1). If a check of
      this step needs a field that the class does not have, the agent stops and reports it to the user
      ([plan.md](../plan.md) section 3.4.2).
   3. `pre_build_unsupported_reasons(actual, pre_facts, expected, expected_fields)` checks
      ([instance_a.md](../instance_a.md) sections 3.4.1 and 3.4.3):
      1. the expected settings: for each name in `expected_fields`, the field with that name in `actual` must be
         equal (`==`) to the field with that name in `expected`. A field that is missing in one of the two parses
         does not match. The reason names the field and both values;
      2. each flag condition of [instance_a.md](../instance_a.md) section 3.4.1.2, with the predicates of E42.3;
      3. the sparsity `Sparsity.VSA` or `Sparsity.H3` of each attention backend that the flags name, from
         `pre_facts`.
   4. `unsupported_reasons(config, facts)` checks the conditions of E42.2 on `runner.config` and `facts`
      ([instance_a.md](../instance_a.md) section 3.4.2).
   5. Each function returns all reasons that it finds, not only the first one
      ([instance_a.md](../instance_a.md) section 3.4.4: one record with all reasons). The texts follow E42.4.
   6. `pre_build_support_facts(actual)` and `support_facts(config)` of `xdit_runner.py` build `SupportFacts`. They
      read only `actual` or `config` and `xfuser.core.attention.registry`, and no private attribute of
      `xFuserModelRunner`, so they work with a fake runner ([instance_a.md](../instance_a.md) sections 2.2.6.1.1
      and 3.4.2.2). `xdit_runner.py` uses neither the rank log nor pytest (HL100;
      [instance_a.md](../instance_a.md) section 2.3.4). Q43.1 and Q43.2 give the results for a name that xDiT does
      not know and for a backend that is not set. The import of the registry can have effects in the process, also
      a CUDA call: what the two functions do about them in a rank that runs in CPU mode follows the location of
      E42.1.1.7.
   7. `main()` of `instance_rank.py` holds the two places of the support check from Step 28. Each place has a
      list of reasons that is empty there, the record of item 9 and the return code 1. This step fills the two
      lists and changes no other line of `main()`. The pre-build stage, directly after the parse of the runner
      flags and before `build_runner()` ([instance_a.md](../instance_a.md) sections 3.2.4 and 3.4.1):
      1. `actual` is `vars()` of the parse of the runner flags. `expected` is `vars()` of the parse of
         `expected_flags` with `parse_flags()`. `expected_fields` comes from the rank input;
      2. the rank calls `pre_build_support_facts(actual)`, then `pre_build_unsupported_reasons(actual, pre_facts,
         expected, expected_fields)`, and appends the result of `points.pre_build_support_reasons(actual,
         pre_facts)`.
   8. The post-build stage, directly after `build_runner()` ([instance_a.md](../instance_a.md) section 3.4.2): the
      rank calls `support_facts(runner.config)`, then `unsupported_reasons(runner.config, facts)`, and appends the
      result of `points.support_reasons(runner.config, facts)`.
   9. If a stage finds at least one reason, the rank writes one instance-level record
      `status=UNSUPPORTED reason=<reasons>`, with all reasons joined by `; `, and `main()` returns 1. After a reason
      of the pre-build stage, the rank does not call `build_runner()` ([instance_a.md](../instance_a.md) sections
      3.2.4 and 3.4.4). This end is an intended end: the rank writes no record `exception=`
      ([instance_a.md](../instance_a.md) sections 2.7.1 and 2.7.3.1).
   10. `InstanceB.pre_build_support_reasons(actual, pre_facts)` and `InstanceB.support_reasons(config, facts)`
       return the reasons of IB80 as E42.5 defines them: for a backend that declares a fallback, and for a backend
       that needs a blocked vendor package. If the definition of E42.5 uses the list of the blocked vendor
       packages, the methods read it from the one place of E32.2 (Step 34), with no second copy. For the xDiT
       metadata, they read `SupportFacts` only
       ([instance_a.md](../instance_a.md) section 2.4.1; [spec_update.md](../../spec_update.md) `instance_b.md`:
       13.2, 16). `instance_b.py` still imports no torch and no xfuser at module level
       ([instance_a.md](../instance_a.md) section 2.3.3). In A, both extension points return `[]` (Step 24).
   11. An exception of a step of this check ends the rank through the top level, with the record `exception=`
       ([instance_a.md](../instance_a.md) sections 2.4.2 and 2.7.2). Example: the parse of `expected_flags` raises
       `SystemExit(2)` for a flag that the parser does not know ([instance_a.md](../instance_a.md) section 3.2.3).
   12. Limitation that Step 84 documents: a configuration whose unsupported setting comes only from the inside of a
       `gemm_config` file, or that xDiT itself rejects, can fail in `build_runner()`. The instance then ends as a
       crash (IA80), not as UNSUPPORTED, and the user is responsible (TD200;
       [instance_a.md](../instance_a.md) section 3.3.4.3; [spec_update.md](../../spec_update.md) `unsupported.md`:
       11).
   13. Not in this step: the block of the vendor packages (Step 34); the layer-3 settings of B with
       `expected_flags` and `expected_fields` (Step 33); the case statuses that the launcher appends for an
       UNSUPPORTED instance (TD120.1; Step 57); the pytest outcome (Step 67); the tests on several ranks (Steps 48
       and 49).
7. **Estimated production code lines.** About 165: the two functions of `support.py` about 95, the two functions of
   `xdit_runner.py` about 30, the calls in `instance_rank.py` about 20, the two methods of `InstanceB` about 20.
   The step is above the target of about 150 lines ([plan.md](../plan.md) section 2.7), because the check, its
   facts and its two call sites are one procedure of [instance_a.md](../instance_a.md) section 3.4.
8. **Required tests.**
   1. `support.py` without xDiT: expected settings with equal values, with one different value (the reason names the
      field and both values), with a field that is missing in `actual` and with a field that is missing in
      `expected`; each flag condition alone; the sparsity condition of item 6.3.3 with `Sparsity.VSA` and with
      `Sparsity.H3`, for the `self` backend and for the `cross` backend, from `SupportFacts` objects that the test
      makes; several conditions together (all reasons come back); a supported configuration (`[]`); the post-build
      conditions of E42.2.
   2. The expected settings with the parser of xDiT ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 19; [test_definition.md](../test_definition.md) section 3.2.4). The test makes
      `flags` and `expected_flags` with the shared flag builder (Step 05) from `args` mappings, parses both with
      `parse_flags()`, and gives the results to `pre_build_unsupported_reasons()`:
      1. an `args` key with `-` in place of `_`, for example `use-torch-compile: true`: a reason;
      2. an abbreviation of the flag of a forced setting: a reason;
      3. for B: `gemm_quantization` `none` in both lists: no reason, although the parser converts the value to an
         object ([instance_a.md](../instance_a.md) section 3.4.3.1.1); `cross_attention_backend` in
         `expected_fields` and in no flag list: no reason; an `args` key `cross-attention-backend`: a reason.
   3. `pre_build_support_facts()` and `support_facts()` with the registry of xDiT: a dense backend without a
      fallback (`sdpa_efficient`,
      [spec.py:30-37](../../../../xfuser/core/attention/backends/sdpa/spec.py#L30-L37)); a backend that declares a
      fallback (`cudnn`, [spec.py:40-52](../../../../xfuser/core/attention/backends/sdpa/spec.py#L40-L52)); a
      backend with `Sparsity.H3`; a name in lower case and in upper case; `cross` set and not set; the cases of
      Q43.1 and Q43.2. A result of `Spec.unavailable()` that is not `None` is tested with a registry that the test
      installs with `registry.using()`
      ([registry.py:125-146](../../../../xfuser/core/attention/registry.py#L125-L146)). Reason: the result for a
      backend of xDiT depends on the installed packages and on the device, and the tests run on CPU (HL140).
   4. `InstanceB.pre_build_support_reasons()` and `InstanceB.support_reasons()` with `SupportFacts` objects that the
      test makes: a fallback, a backend that E42.5 rejects, both together, and a backend without a reason.
   5. The rank program with one rank and the fake runner, started as the tests of Step 28 start it, with the
      master address, the master port and the environment of E17.8. What a test asserts about CUDA calls in the
      rank follows the location of E42.1.1.7:
      1. a reason of the pre-build stage, for a forced setting with `-` in place of `_` in an `args` key, for
         `profile: true`, and for both together: one record `status=UNSUPPORTED` with all reasons joined by `; `,
         the exit code 1, no record `exception=`, no record `phase=loading`, and no call of the factory of the
         runner ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12);
      2. a reason of the post-build stage only: the same, and the factory ran. The test uses a factory of its own
         test module: a subclass of the fake runner of Step 22 whose constructor changes a field of `config` to a
         value that a condition of E42.2 rejects. `XDITTEST_RUNNER_FACTORY` names this factory, and the rank
         imports its module as the location of E01.1 says. The test does not change the fake runner. Reason: the
         control of the faults of the fake runner is E46.1, and Step 47 implements it after Step 46;
      3. a supported configuration: no UNSUPPORTED record, and `finished=true`.
   6. Imports: the tests of Steps 24, 28 and 34 that import `harness.support` (no `torch`, no `xfuser`, no `pytest`),
      `harness.instance_rank` and `harness.instance_b` (no `torch`, no `xfuser`) in a separate interpreter pass with the
      code of this step ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 17;
      [instance_a.md](../instance_a.md) sections 2.3.3 and 2.3.4). If one of these tests does not exist, this step adds
      it.
   7. The test files of Steps 21, 24, 28, 30 and 34 pass with the code of this step. Reason: this step changes
      `xdit_runner.py`, `support.py`, `instance_rank.py` and `instance_b.py`. A test of these steps that fails
      shows a change of the behavior of an earlier step: the agent stops and reports it to the user
      ([plan.md](../plan.md) section 3.4.2).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_support.py <harness tests>/test_support_facts.py
      <harness tests>/test_support_rank.py`, with the packaging of Step 01. Then the test files of Steps 21, 24,
      28, 30 and 34 (item 8.7).
   2. Checklist:
      1. the class `SupportFacts` is unchanged; the conditions, the predicates and the texts are those of the
         locations of the table of Step 42, and the answers to Q43.1 and Q43.2 are in the code;
      2. `support.py` imports nothing outside the standard library; `instance_b.py` has no lookup in the attention
         registry;
      3. each function returns all reasons; the rank writes one record for a stage, and no record `exception=`;
      4. the pre-build stage ends the rank before `build_runner()`;
      5. the facts functions read no private attribute of the runner;
      6. no test asserts a result that depends on the installed vendor packages or on a GPU, and the assertions
         about CUDA calls are those of the location of E42.1.1.7;
      7. the tests of item 8.5 do not change the fake runner.

## Step 44: Overlapping and multi-dtype storages (FD30.5) and alignment warnings (FD30.4)

1. **Type and goal.** `code`. Complete `save_inputs()` of `harness/data_files.py` with the memory sharing that the
   data files cannot keep (FD30.5): the detection of storages that overlap, and the clones for views of one storage
   with different dtypes, with the rebuild of the input structure for the save. Implement `alignment_warnings()`
   (FD30.4). After this step, such inputs give a DUMPED call with warnings in place of an UNSUPPORTED call.
2. **Prerequisites.** Step 16 (`device.alignment()`). Step 18 (the walk over the inputs, with the names and the
   memo). Step 19 (`save_inputs()`, which writes the data pointers). Step 20 (`read_inputs()`, `ReadInputs`, and
   `alignment_warnings()` in the form of the answer to Q20.1). Step 27 (the replay, with both options of Q20.1:
   with option 1 it calls `alignment_warnings()`; with option 2 this step adds the call to `replay.py` and two
   tests to the test file of Step 27). Step 39 (`InstanceB.cast_inputs_of_a()`, for the test of item 8.9, and the
   rebuild at the location of E17.6). Step 13 (gate: E13.4, the form of `warnings=` that carries the texts of this
   step). Step 17 (gate: E17.2, E17.3, E17.4, E17.5, E17.6; the answer to Q20.1 in Step 20). Step 42 (gate: only
   the answer to Q44.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness/replay.py` (mandated: [instance_a.md](../instance_a.md) section 2.3), only if
      Q20.1 has option 2 (item 6.7.2).
   3. `<harness tests>/test_data_files_sharing.py` (suggested; location from Step 01).
   4. `<harness tests>/test_data_files_alignment.py` (suggested; location from Step 01).
   5. `<harness tests>/test_data_files_save.py` (the test file of Step 19): this step removes the test of Step 19.8.4,
      which the test of item 8.2 replaces.
   6. `<harness tests>/test_replay.py` (the test file of Step 27), only if Q20.1 has option 2: this step adds the
      tests of item 8.11.
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) FD30.1, FD30.4, FD30.5, FD30.6, RL60, HL100, HL140.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.8.3.7, 5.3 (the text before item 1, and
      items 4-7), 5.5.1, 7.2.2.3 and 7.5; the definitions that the location table of Step 17 names for E17.2, E17.4,
      E17.5 and E17.6.
   3. Facts: [save-nondivisible-storage.md](../_facts/save-nondivisible-storage.md).
   4. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 13.3, 18; `instance_b.md`: 19.6;
      `harness_tests.md (new file)`: 21.2, 21.3, 21.5, 21.6, 22.11, and 24.6 only with option 2 of Q20.1).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q44.1: not answered (asked in Step 42).
6. **Scope and key invariants.**
   1. **Storages that overlap** ([instance_a.md](../instance_a.md) section 5.3.4):
      1. the check uses the distinct storages of the input tensors of the run, counted by the storage behind the
         Python object (`storage._cdata`), not by the Python object;
      2. for each device, it sorts the byte ranges `[data_ptr, data_ptr + nbytes)` by their start addresses and
         skips the storages of 0 bytes. It keeps the largest end so far: a range that starts below that end joins
         the current group, and another range starts the next group. A comparison of neighbors only is not enough;
      3. for each group of two or more storages, `save_inputs()` adds one warning that names the inputs on these
         storages. The save keeps these storages as separate storages;
      4. the check runs before the clones of item 2, on the storages of the run.
   2. **Views of one storage with different dtypes** ([instance_a.md](../instance_a.md) section 5.3.5):
      1. `save_inputs()` groups the input tensors as `torch.save()` does: by the data pointer of the storage, without
         the data pointer 0. Thus different storages that start at the same address are in one group;
      2. in a group with several dtypes, the dtype with the largest total `nbytes` of its distinct storages keeps
         its storages. The first dtype in the order of the walk wins a tie;
      3. for each other dtype, `save_inputs()` clones each distinct storage one time, keyed by `(dtype,
         storage._cdata)`, with `UntypedStorage.clone()`, and makes each tensor again on the clone with
         `torch.empty(0, dtype=t.dtype, device=t.device).set_(clone, t.storage_offset(), t.size(), t.stride())`.
         The tensors of one dtype keep their storage sharing and their storage sizes (FD30.1);
      4. if `t.is_conj()`, the tensor of the save is `.conj()` of the tensor that `set_()` makes. If `type(t)` is
         `torch.nn.Parameter`, it is `torch.nn.Parameter(tensor, requires_grad=t.requires_grad)`. `requires_grad`
         of a plain `torch.Tensor` and `t.__dict__` are ignored ([spec_update.md](../../spec_update.md)
         `instance_b.md`: 19.6);
      5. `save_inputs()` adds a warning that names the inputs of the kept dtype and the inputs of each dtype with a
         clone;
      6. an exception of a clone leaves `save_inputs()`, so the capture makes the call UNSUPPORTED
         ([instance_a.md](../instance_a.md) sections 5.3.5.5 and 5.5.1). A save that raises returns no warnings
         ([instance_a.md](../instance_a.md) section 5.3).
   3. **Rebuild** ([instance_a.md](../instance_a.md) section 5.3.5.3). The tensors of item 2 replace the tensors of
      the run in a copy of the input structure that only the save uses. The inputs of the call stay unchanged,
      because the component runs on them in RL60.3. The rebuild keeps one object for each container and each tensor
      that the inputs contain several times, with a memo keyed by `id()` (FD30.1). It uses the rule of each
      container of the closed set: `tuple`, `list`, `NamedTuple` with `type(obj)(*items)`, `dict`, `OrderedDict`,
      `defaultdict` with its `default_factory`, and a dataclass that is not a mapping. The rule for such a
      dataclass, also for a field with `field(init=False)` and for `__post_init__()`, is the definition of E17.5.
      The matching of the container types is the definition of E17.4.
   4. The harness has one copy of the container rules of the rebuild ([index.md](../index.md) section 2.1.6).
      `cast_inputs_of_a()` (Step 39) needs the same rebuild before this step. The location of E17.6 names the
      module of the rebuild and the step that implements it first. This step uses that code and adds no second
      copy. If the code needs a change for the clones, this step keeps its interface for Step 39
      ([plan.md](../plan.md) section 3.4.1).
   5. **Data pointers** ([instance_a.md](../instance_a.md) section 5.3.6). The inputs file holds the data pointer of
      each input tensor of the run, taken before the clones of item 2. This step keeps that order.
   6. **`alignment_warnings(read, args, kwargs) -> list[str]`** ([instance_a.md](../instance_a.md) section 7.5):
      1. it walks `args` and `kwargs` with the walk of the inputs, so the tensors get the names of the save. It
         checks each tensor object one time, with the name of its first place in the walk;
      2. it checks only a tensor that has at least one element and that is an object of the read: the walk of
         `read.args` and `read.kwargs` reaches the same object. Thus it skips a tensor with 0 elements and a tensor
         that the cast of B makes (FD30.4);
      3. for a checked tensor `t`, `a` is `device.alignment(t.device)`, `r_run` is `read.data_ptrs[name] % a`, and
         `r_replay` is `t.data_ptr() % a`. If they differ, the function adds a warning that names the input, both
         remainders and `a`;
      4. a name that is missing in `read.data_ptrs` raises. `read_inputs()` validated the names of the read, so
         this shows a defect of the contract of `cast_inputs_of_a()`, and the exception ends the rank
         ([instance_a.md](../instance_a.md) sections 7.3.5 and 7.5.4).
   7. The signature `save_inputs(path, args, kwargs, rng_states) -> list[str]` and the payload of the inputs file
      (E17.2) do not change in this step: the data pointers are in the file from Step 19 on
      ([spec_update.md](../../spec_update.md) `files.md`: 18). The capture (Step 25) already puts the warnings that
      `save_inputs()` returns into the record of the call (FD30.6). For `alignment_warnings()`, the answer to
      Q20.1 (Step 17; Step 20.5) decides which step holds three things: the call of the function in
      `replay.py`; the test of the warnings in the record that ends the procedure
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.6); and the defect test for an
      exception of the function ([instance_a.md](../instance_a.md) section 7.3.5):
      1. option 1 (Step 20 holds the function with the signature of [instance_a.md](../instance_a.md) section 7.5
         and an empty result): Step 27 holds the call and the two tests (Step 27.6.3.3, Step 27.8.7 and Step 27.8.9).
         This step replaces only the body of the function and changes no line of `replay.py`;
      2. option 2 (no function before this step): this step adds the function. It adds the call to RL100 step 2
         of the procedure in `replay.py`, after the read and the cast and outside their `try`
         ([instance_a.md](../instance_a.md) section 7.2.2.3; Step 27.6.3.3 and Step 27.6.6), and the rank appends
         the warnings to the list of the warnings of the call. It adds the two tests of item 8.11 to the test file
         of Step 27. It changes no other line of `replay.py` ([plan.md](../plan.md) section 3.4.1).
   8. The texts of the warnings follow the answer to Q44.1. A text names the inputs with the names of
      [instance_a.md](../instance_a.md) section 5.3.7.
   9. `data_files.py` uses no rank log, no pytest and no xfuser (HL100; [instance_a.md](../instance_a.md) section
      2.3).
   10. Limitation that Step 84 documents: in the replay, tensors of different dtypes or of different storages do not
       share memory (FD30.5).
   11. Not in this step: the check of the 512-byte alignment on a GPU (Step 82); the tests of the data files that
       need a GPU (Step 50); the cast of the inputs of A (Step 39).
7. **Estimated production code lines.** About 110-150: the overlap check about 30, the groups, the clones and the
   tensors on the clones about 50, `alignment_warnings()` about 30, and up to about 40 for a change of the rebuild
   code of E17.6 for the clones. With option 2 of Q20.1, the call in `replay.py` adds about 3 lines.
8. **Required tests.** All tests run on the CPU, also inside `torch.inference_mode()`, because the rank runs the
   saves and the replays inside it ([instance_a.md](../instance_a.md) section 2.6.1.4).
   1. Overlap: three storages with the ranges of the form [0, 100), [10, 20) and [30, 40) are one group with one
      warning; storages of 0 bytes are not in a group; storages that do not overlap give no warning; two storages
      that overlap (a slice of an `UntypedStorage`) give a warning and are separate storages after the read
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.2, 21.3).
   2. Views of one storage with two dtypes ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.2):
      no exception of `torch.save()`; one warning; after the read, the tensors of each dtype are on their own shared
      storage, with the sizes, the strides, the storage offsets and the values of the run; the dtype with the largest
      total `nbytes` keeps its storages; the tie rule; one clone for each `(dtype, storage)` pair. This test takes the
      place of the test of Step 19.8.4 for the state before this step (the `RuntimeError` of `torch.save()`
      leaves `save_inputs()`): this step removes that test from the test file of Step 19 (item 3.5).
   3. Two storages that start at the same address with different dtypes: the warnings of items 1 and 2, and separate
      storages after the read ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.2).
   4. A cloned input with the conj bit: the read gives the conj bit and the values of the input. A cloned input of
      the type `torch.nn.Parameter`: the read gives this type and `requires_grad` of the input
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.11).
   5. After `save_inputs()`, the inputs of the call are the same objects on the same storages. The rebuild keeps
      one object for an object that the inputs contain two times, for each container of the closed set, with the
      dataclass cases of E17.5.
   6. The data pointers in the file are those of the run, also for a tensor that the save clones.
   7. An exception of a clone (the test replaces `UntypedStorage.clone`) leaves `save_inputs()`, and no file
      exists after it.
   8. `alignment_warnings()`: remainders that differ give one warning with the input name, both remainders and the
      alignment; equal remainders give none; a tensor with 0 elements has no check; a tensor that is not an object
      of the read has no check; a tensor object in two places has one check, with the name of its first place; a
      name that is missing in `read.data_ptrs` raises. The test makes the difference of the remainders with a
      `ReadInputs` object whose `data_ptrs` it changes.
   9. No alignment check for the tensors that the cast makes ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 21.5; [instance_a.md](../instance_a.md) section 7.5.2.2): the test reads an inputs
      file, calls `InstanceB.cast_inputs_of_a()` (Step 39) on the arguments of the read, and changes `data_ptrs` of the
      read so that each remainder differs. `alignment_warnings()` gives a warning for each tensor that the cast did not
      make, and none for a tensor that the cast made.
   10. Inputs with views of one storage with two dtypes and with two storages that overlap: one call of `save_inputs()`
       returns both warnings ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.6). The test of
       the records is in Step 48.
   11. Only with option 2 of Q20.1 (item 6.7.2), in the test file of Step 27 and with the stand-ins of the tests of
       Step 27:
       1. with a stand-in for `alignment_warnings()` that returns two warnings, both are in the record that ends
          the procedure, PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE have none, and the next record of the
          call has none ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.6 and 24.6;
          [instance_a.md](../instance_a.md) section 7.2.8);
       2. an exception of `alignment_warnings()` leaves `replay_phase()`, and the call has no failure status
          ([instance_a.md](../instance_a.md) section 7.3.5).

       With option 1 of Q20.1, Step 27 holds these two tests (Step 27.8.7 and Step 27.8.9).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_data_files_sharing.py
      <harness tests>/test_data_files_alignment.py`, with the packaging of Step 01. Then the test files of Steps
      19, 20 and 27, to show that the best-case path did not change and, with option 2 of Q20.1, to run the tests
      of item 8.11.
   2. Checklist:
      1. the overlap check runs before the clones and finds overlaps that are not between neighbors;
      2. the inputs of the call are not mutated;
      3. the harness has one copy of the container rules of the rebuild, at the location of E17.6;
      4. the data pointers come from before the clones;
      5. the texts of the warnings are those of the answer to Q44.1;
      6. `alignment_warnings()` finds the tensors of the cast by identity only, without a copy of the mantissa rule
         ([instance_a.md](../instance_a.md) section 7.5.2.2);
      7. no rank log, no pytest and no xfuser in `data_files.py`;
      8. the work on `alignment_warnings()` follows the answer to Q20.1 (item 6.7): with option 1, `replay.py` and
         the test file of Step 27 are unchanged; with option 2, `replay.py` has only the call as its change, and
         the test file of Step 27 has the two tests of item 8.11;
      9. the test file of Step 19 has no test of the state before this step (item 8.2).

## Step 45: Dtype audit of B (IB30)

1. **Type and goal.** `code`. Implement `InstanceB.model_execution_context()` and `InstanceB.pause_audit()` in
   `harness/instance_b.py`: the `TorchDispatchMode` audit of IB30, which prints warnings while B runs the model and
   the replays, and which the capture pauses around its own work.
2. **Prerequisites.** Step 24 (`ExtensionPoints`). Step 34 (`InstanceB`, with the reference dtype from
   `RankInput.reference`). Step 35 (the weight cast; the mantissa helper of E32.4 exists). Step 32 (gate: E32.4).
   Step 42 (gate: E42.6).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `<harness tests>/test_instance_b_audit.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) IB18, IB30, HL140.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.3.3, 2.4, 5.1.4, 5.2.3, 5.2.4, 6 (the
      text before section 6.1), 7 (the text before section 7.1), 7.2.4 and 8.1.3; the definitions that the location
      tables name for E42.6 (Step 42) and E32.4 (Step 32).
   3. Facts: [dispatch-mode-harness-ops.md](../_facts/dispatch-mode-harness-ops.md).
   4. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 6, 13.4, 17).
   5. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `model_execution_context()` returns a context manager that enables the audit. The rank enters it only around
      `runner.run(input_args)` and around `target(*args, **kwargs)` of RL100.4, in the fidelity checks and in the
      replays of the inputs of A ([instance_a.md](../instance_a.md) sections 2.4.1, 5.1.4 and 7.2.4). Thus the
      rank enters it many times, and each entry must work.
   2. `pause_audit()` returns a re-entrant context manager. `Capture.call_started()` and `Capture.call_ended()`
      enter it around the work of the harness inside `runner.run()` ([instance_a.md](../instance_a.md) sections
      2.4.1, 5.2.3 and 5.2.4). It is a counter inside the `TorchDispatchMode`: the audit gives no warning while the
      counter is above 0 ([spec_update.md](../../spec_update.md) `instance_b.md`: 17).
   3. The audit checks the dtypes and the custom calls as E42.6 defines them, with the mantissa helper of E32.4. It
      does not fail: it only prints a warning (IB30). An exception of an extension point ends the rank
      ([instance_a.md](../instance_a.md) section 2.4.2), so a finding of the audit must not raise.
   4. The audit does not change the result of an operation: it calls the operation and returns its result.
      Reason: the audit only prints (IB30).
   5. `instance_b.py` imports no torch at module level ([instance_a.md](../instance_a.md) section 2.3.3). A subclass
      of `TorchDispatchMode` needs torch, so the module makes the class inside a function that runs after
      `process_setup()`.
   6. The call sites exist: Step 25 (`run_phase()` and the capture) and Step 27 (RL100.4) call the two extension
      points. This step changes no other module.
   7. Limitation that Step 84 documents: the warnings are not recorded, and only B produces them (IB30;
      [spec_update.md](../../spec_update.md) `instance_b.md`: 6).
   8. Not in this step: the weight cast of IB20 (Step 35); the cast of the inputs of A (Step 39); the test of the
      audit in a rank process with collectives (Step 49).
7. **Estimated production code lines.** About 60.
8. **Required tests.** All tests run in one process on the CPU, with an `InstanceB` object that the test makes.
   1. Inside `model_execution_context()`: an operation that E42.6 defines as a use of a dtype with less precision
      than the reference dtype prints a warning; an operation in the reference dtype prints none; a custom call as
      E42.6 defines it prints a warning; no case raises, and each operation returns its normal result.
   2. Inside `pause_audit()` in the context: no warning. Two nested `pause_audit()` blocks: no warning after the end
      of the inner block, and warnings again after the end of the outer block.
   3. Outside `model_execution_context()`: no warning, for example for `torch.load()` of a saved `torch.bfloat16`
      tensor, which dispatches operations with `torch.bfloat16` results through an active `TorchDispatchMode`
      ([dispatch-mode-harness-ops.md](../_facts/dispatch-mode-harness-ops.md) fact 1).
   4. Two entries of `model_execution_context()` one after the other: both audit.
   5. The tests of items 1-4 also pass inside `torch.inference_mode()`
      ([instance_a.md](../instance_a.md) section 2.6.1.4).
   6. For each reference dtype of [test_definition.md](../test_definition.md) section 4.1 (`float32`, `bfloat16`,
      `float16`): one dtype that gives a warning and one that gives none, as E42.6 and E32.4 define.
   7. In a separate interpreter, `import harness.instance_b` loads no `torch` and no `xfuser` module.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_instance_b_audit.py`, with the packaging of Step 01.
   2. Checklist:
      1. the rule of the audit and its output are those of the location of E42.6;
      2. the pause is re-entrant;
      3. a finding never raises and never changes a result;
      4. no torch import at module level;
      5. the methods of `ExtensionPoints` for A stay `contextlib.nullcontext()`.

## Step 46: Specification gate: harness test contract

1. **Type and goal.** `gate`. The step contains no coding. It makes sure that the specification defines what the
   tests of the harness share: the control of the faults of the fake runner, the list of the tests, the oracle of
   the status-permutation tests, the content of the fake runner, and the selection of the tests that need a GPU. It
   gets the answers to the single-step questions of Steps 47-51.
2. **Prerequisites.** Step 01 (E01.1 and E01.2, with E01.2.1.6: E46.2 and E46.5 build on them). Step 17 (E17.3: Q48.1
   builds on it; E17.8 and Q22.1: E46.1 and E46.4 refer to them). Step 32 (E32.7 and Q34.1: E46.4 and Q51.1 refer to
   them). Step 36 (Q40.1: E46.4 refers to it). Step 42 (E42.5: Q49.1 builds on it). The facts that Steps 03 and 04
   recorded, and the facts of Steps 31 and 41 when they exist (Q51.1). The step needs no code step, so it can run ahead
   of the code ([plan.md](../plan.md) section 3.3.6).
3. **Shared entities.**
   1. **E46.1: the control of the faults of the fake runner.**
      1. Undefined:
         1. the channel: one or more environment variables, a file, or both; the names; the format;
         2. the address of a fault: the instance (A or B), the rank, the phase, and the call (a call identifier, or
            the n-th execution of a component in the process), and how a fault applies only to the pipeline run,
            only to the fidelity check, or only to the replay of the inputs of A;
         3. the list of the faults. The tests of Steps 48, 49, 59 and 79 need at least: a component whose replay
            gives another result; a component that raises in the run, in a pipeline that does not handle the
            exception; a component that raises or hangs in a replay; a rank that ends early and a rank that waits,
            each in phase=initialization, in phase=loading, in phase=run inside a call and inside nested calls, in
            phase=after_run, in phase=replay inside a fidelity check and, in B, inside a replay of the inputs of
            A, and in phase=cleanup; a rank that does not exit after `finished=true`; a rank that ends
            `runner.run()` later than the other ranks; a rank that ends phase=after_run before the other ranks; a
            call that one rank does not make; a call that one rank of A does not dump; an output or an input that
            makes a call UNSUPPORTED on one rank; an exception in each phase; a runner that does not initialize
            `torch.distributed`, or initializes it with other rank numbers or another world size; a crash and a
            hang in `cleanup()`, also in the order in which one rank passes the barrier at the end of
            phase=replay first while another rank logs its last status of phase=replay last; code of the
            pipeline that catches an exception that is not an `Exception` and leaves a call open; a constructor
            of the runner that changes `config`
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 2, 12, 14, 15, 22, 23, 24;
            [instance_a.md](../instance_a.md) sections 3.3.4.2, 4.3 and 8.4.2);
         4. which functions the module of the fake runner factory can replace in the rank process, besides the
            synchronization of `device.py`. Evidence: no code of the runner runs in phase=after_run and in
            phase=replay outside the component calls, so an exception or a delay in these phases, and an exception
            of `cast_inputs_of_a()`, need a replacement or another mechanism. The sources permit the replacement
            only for the synchronization of `device.py`
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.6);
         5. "random rank" (HL140): how a test selects the rank with the fault (for example each rank as a
            parameter of the test, or a random rank with a seed that the test logs), and how a failed test can run
            again with the same rank;
         6. how the control reaches the ranks through the launcher and through pytest in the tests of Steps 59 and
            79.
      2. Fixed by the sources:
         1. The tests of the harness can build components themselves (HL20). `XDITTEST_RUNNER_FACTORY` names the
            factory, and it reaches the ranks through pytest, the launcher and torchrun without a change
            ([instance_a.md](../instance_a.md) sections 2.2.6 and 2.2.6.3; [spec_update.md](../../spec_update.md)
            `processes.md`: 16).
         2. The flags of a configuration with a fake runner are flags of the xDiT runner, because the launcher
            parses them with the parser of `xdit` ([instance_a.md](../instance_a.md) section 2.2.6.1.4). Thus a
            flag that the parser of xDiT does not know cannot carry the control.
         3. The tests replace the synchronization of `device.py`, because in CPU mode it does nothing. The replacement
            happens in the rank process, for example in the module of the fake runner factory, which the rank imports in
            phase=initialization. `capture.py` and `replay.py` call the functions of `device.py` through the module, so
            the replacement works for RL65.1-RL65.4 ([spec_update.md](../../spec_update.md)
            `harness_tests.md (new file)`: 22.6; [instance_a.md](../instance_a.md) section 2.8.3).
         4. JSON that the harness owns is strict JSON (HL160).
         5. E17.8 (Step 17) owns the master address, the master port and the environment of the ranks that a test
            starts. This entity does not ask them again.
      3. Candidate owning file: `harness_tests.md`, which does not exist ([spec_update.md](../../spec_update.md)
         `harness_tests.md (new file)`: 1 says that it describes the fake runner) (candidate; the user decides).
      4. Used by: Steps 47, 48, 49, 59, 79. The entity E62.7 (Step 62) names this entity and asks nothing about it.
      5. User decisions: none.
   2. **E46.2: the list of the tests of the harness.**
      1. Undefined:
         1. the file `harness_tests.md` does not exist. [spec_update.md](../../spec_update.md)
            (`harness_tests.md (new file)`: 1) says: "Create the file (user decision, 2026-12-01). It lists the tests of
            the harness itself, the fake runner that they need, and the location of the tests";
         2. the step of this plan that holds the test of each item 2-24 of that section. The table below is the
            assignment that this plan uses. A row names a step only if the text of that step holds a test of the
            item, or the part of it that the parentheses give. The gate session checks each row against the text
            of the named steps and shows the user each item that no step tests;
         3. the "explicit list of tests for the behavior across ranks"
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 3);
         4. the names of the tests that need a GPU, and the reason for each
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 16; see E46.5);
         5. if a test in the test process, with stand-ins, is enough for the items 22.3, 24.3 and 24.6. The table
            gives them only to Step 25, to Step 27, and to Step 27 or Step 44, and these tests start no rank.
            Evidence: item 22.3 says "The test replaces the synchronization as item 22.6 says", and item 22.6
            says "The replacement must happen in the rank process"; item 24 is headed "Tests of phase=replay with
            a fake runner, `gloo` and 2 ranks". If the answer asks for a rank process for item 22.3, Step 48 holds
            that test (Step 48.8.3.4), and Step 47 builds the fault of RL65.1 for it (Step 47.6.4). For
            the items 24.3 and 24.6, no step of this plan holds a test in a rank process.

         | Item of `harness_tests.md (new file)` | Steps of this file | Steps of other stage files |
         |---|---|---|
         | 2 | 48, 49 (the records of the ranks) | 59 (the launcher), 68 (the permutations), 79 (the pytest outcomes) |
         | 3 (no test of its own; item 1.3) | 48, 49 (2 ranks) | 30, 40 (best case, 2 ranks), 59, 78, 79 |
         | 4, 5 | 47 (the content that Step 22 does not hold) | 22, 40 (the content of the fake runner) |
         | 11 | 47 (the tests of Step 22 run again) | 21 (the factory), 22 (the contract) |
         | 8 | - | 64, 78 |
         | 9.1 | - | 06 |
         | 9.2 | - | 10, 11 |
         | 9.3 | - | 09, 10 (the undo), 12 (counting off) |
         | 9.4 | - | 12 |
         | 9.5 | - | 02 (round trips, limit of 255 bytes), 78 (`-k`) |
         | 10 | - | 07 |
         | 12 | 43 (UNSUPPORTED end on one rank), 48, 49 (IB30) | 28, 30, 55, 60 (existing rank log, `$` round trip) |
         | 13 | - | 55, 60 |
         | 14 | 49 (the records of a rank) | 07, 57 (the rule, without ranks), 59 |
         | 15 | 47 (the faults; no test of the item) | 57 (the rules, without ranks), 59, 67 (PM85), 79 |
         | 16 | 50, and each test step (CPU) | 82 |
         | 17 | 43 | 14 (`rank_input`), 24 (`support`), 28 (`instance_rank`), 34 (`instance_b`) |
         | 18 | - | 55, 60 |
         | 19 | 43, 48, 49 | 33 (the builder side), 60 |
         | 20 | - | 67, 68, 79 |
         | 21.1 | - | 20 |
         | 21.2 | 44 | - |
         | 21.3 | 44 (CPU) | 82 (512 bytes, GPU) |
         | 21.4 | 48 (one value in a rank) | 18 (each kind, in the walk), 19 (`save_inputs()`), 25 (the call status) |
         | 21.5 | 44 (the alignment check) | 39 (the cast) |
         | 21.6 | 44 (the function), 48 (the records) | 25, 27, 66, 67, 79 (PM90) |
         | 22.1-22.4, 22.7-22.10 | - (22.3: see item 1.5) | 25 |
         | 22.5 | 48 (the end of the rank) | 25 (without a rank process) |
         | 22.6 | 47 (the replacement in a rank process), 48 (the end of the rank) | 25 (without a rank process) |
         | 22.11 | 44 | - |
         | 23 | 48 (A), 49 (B) | 26 (without ranks), 59 (the deadlines) |
         | 24.1 | 48, 49 (the lock step) | 59, 79 |
         | 24.2 | 48, 49 (ranks) | 27 |
         | 24.3 | - (see item 1.5) | 27 |
         | 24.4 | 49 (the order of the records and the deletions) | 27 |
         | 24.5 | 50 (a device tensor) | 20 |
         | 24.6 | 44 (only with option 2 of Q20.1; see item 1.5) | 27 (only with option 1 of Q20.1) |
         | 24.7 | 48 (a rank that the test starts) | 20, 27 |
         | 24.8 | 48 (ranks) | 27 |
         | 24.9 | 48 | 27, 30 |

      2. Fixed by the sources:
         1. The items 2-24 of [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`) are the pending
            content of the file.
         2. The harness has a test set (HL140). HL140 names the two most important tests: a random rank fails a
            fidelity check, crashes or hangs, and the pytest outcomes of all cases of the configuration are
            correct; each permutation of logged statuses gives the correct pytest outcomes.
         3. The location of the tests is E01.2.
         4. The file ignores the CI layout check of [AGENTS.md](../../AGENTS.md)
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 6).
         5. How a test selects the rank with the fault is E46.1.1.5, not a point of this entity.
      3. Candidate owning file: `harness_tests.md`; then [index.md](../index.md) sections 2.2.9 and 6 get the link
         ([spec_update.md](../../spec_update.md) `index.md`: 1; `harness_tests.md (new file)`: 7) (candidate; the user
         decides).
      4. Used by: Steps 47-50, 59, 60, 68, 78, 79, 82, 85.
      5. User decisions: the file is created ([spec_update.md](../../spec_update.md)
         `harness_tests.md (new file)`: 1).
   3. **E46.3: the oracle of the status-permutation tests.**
      1. Undefined:
         1. the space of the permutations and its limits: the statuses for each call and rank, the number of ranks,
            calls and cases, the fidelity check override flags, and the result of the launcher;
         2. how a test makes the rank logs of a permutation;
         3. the form of the expected outcomes. Evidence: an oracle that computes the outcome with the rules of
            PM10-PM50 repeats the logic of the implementation, which the testing skill of xDiT forbids
            ([SKILL.md](../../../../.github/skills/testing/SKILL.md): "Do not add tests that ... repeat
            implementation logic");
         4. the level of the tests: do the status permutations run only at the level of the outcome resolver
            (Step 68), or does a part run through a pytest session, and which step (78 or 79) holds that part.
      2. Fixed by the sources:
         1. "whichever permutation of logged statues for cases and calls could appear in rank log files, they are
            correctly reflected by pytest outcomes" (HL140).
         2. HLS17 is the normative list of the statuses and of the permitted transitions.
         3. Q68.1 (Step 65) refers to item 1.4 of this entity and asks nothing else.
      3. Candidate owning file: `harness_tests.md` (candidate; the user decides).
      4. Used by: Step 68. Steps 78 and 79 use it only if its location gives them a part of the permutations (item
         1.4).
      5. User decisions: none.
   4. **E46.4: the content of the fake runner beyond the contract of the runner.**
      1. Undefined: three questions of other gate steps hold a part of the content, and this entity does not ask
         them again: Q22.1 (Step 17: the components of the minimal fake runner, and if Step 22 or Step 47 holds
         the topology of item 2.2), Q40.1 (Step 36: the floating-point parameter and the floating-point input that
         the test of B needs), and E32.7 (Step 32: what a fake runner holds so that the weight cast of IB20 finds
         its components). This entity asks only:
         1. which kinds of elements the runner model object of the fake runner has, so that each interception
            mechanism of CP85.1-CP85.3 runs in a rank process;
         2. how B in the reference dtype gives outputs that differ from the outputs of A by a known amount (the
            metric checks of Steps 71 and 78 need a difference), and which operation of a component gives a
            warning of IB30 in B (Step 49);
         3. which components use a collective of `torch.distributed`. The rule "a failure on one rank in a call without
            collectives keeps the lock step" ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`:
            24.1) needs a component without one;
         4. how many cases and calls the test configurations have, so that "all cases of the configuration" (HL140)
            has more than one case.
      2. Fixed by the sources:
         1. The contract of the runner ([instance_a.md](../instance_a.md) section 2.2.6.1), which the fake runner
            follows ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 11).
         2. The fake runner has two pipelines with a shared module, one pipeline that the runner calls two times,
            and a direct call by the runner ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 4;
            [future_work/index.md](../future_work/index.md) section 2.15.3.5).
         3. It initializes the default process group with `gloo` in `initialize()` and sets no device, so the rank
            program runs in CPU mode ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 16;
            [instance_a.md](../instance_a.md) sections 2.2.6.1.3 and 2.8).
         4. Step 22 holds the content that the answer to Q22.1 gives it, and Step 40 adds the content of the
            answer to Q40.1. Step 47 adds the rest.
      3. Candidate owning file: `harness_tests.md` (candidate; the user decides).
      4. Used by: Steps 47, 48, 49, 59, 78, 79.
      5. User decisions: none.
   5. **E46.5: the selection of the tests of the harness that need a GPU or that start ranks.**
      1. Undefined:
         1. how a CPU run of the tests of the harness leaves out the tests that need a GPU: a pytest marker, a skip
            when no device is available, a file name, or a directory;
         2. E01.2.1.6 (Step 01) owns the marker of the tests that start `gloo` ranks, also for Steps 48
            and 49. This entity asks only if that answer also applies to the tests that start ranks through the
            launcher (Steps 59 and 60) and through `pytester` (Steps 76-79);
         3. the command that runs all CPU tests of the harness (Step 85 uses it).
      2. Fixed by the sources:
         1. The tests of the harness run on CPU only, unless the tested behavior needs a GPU (HL140).
         2. "pytest markers and CI integration" are not in version 1 ([index.md](../index.md) section 2.3.11).
         3. [pytest.ini](../../../../pytest.ini) registers the markers `accelerator`, `nvidia`, `rocm`, `multi_gpu`,
            `gloo`, `network`, `slow` and `e2e`, and uses `--strict-markers`. The testing skill of xDiT requires the
            marker `accelerator` for a test that allocates a tensor on an accelerator, and it says that a skipped test
            is not a validation ([SKILL.md](../../../../.github/skills/testing/SKILL.md)).
         4. The tests that need a GPU in this plan are those of Step 50 and of Step 82.
      3. Candidate owning file: `harness_tests.md` (candidate; the user decides).
      4. Used by: Steps 47-50, 59, 60, 76-79, 82, 83, 85. Steps 74 and 75 start no rank in their tests. The entity E62.7
         (Step 62) names this entity and asks nothing about it.
      5. User decisions: none.
4. **Single-step questions.**
   1. Step 47: none. E46.1 and E46.4 hold the open points.
   2. Step 48:
      1. **Q48.1.** Which type does the inputs file of the test of `TORCH_FORCE_WEIGHTS_ONLY_LOAD` hold? Evidence:
         the file must hold a type that the weights-only unpickler rejects, "for example a `torch.Generator`"
         ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.7;
         [weights-only-env-override.md](../_facts/weights-only-env-override.md)). The set of the permitted input
         types is E17.3. If that set has no such type, the capture cannot write such a file, and the test must
         make the file in another way.
      2. **Q48.2.** Does this step test the barrier before `phase=after_run` and the barrier at the end of
         phase=after_run by the order of the timestamps of the records, or does only Step 59 test them? Evidence: the
         test item uses "the deadlines of the configuration made short" ([spec_update.md](../../spec_update.md)
         `harness_tests.md (new file)`: 23), which needs the launcher. Without the launcher, a test can only compare
         timestamps, which have a resolution of 1 second ([instance_a.md](../instance_a.md) section 2.5.2.1), so the
         delay of the slow rank must be several seconds for each test.
   3. Step 49:
      1. **Q49.1.** Which backends do the IB80 tests in a rank process use, so that the result does not depend on
         the machine? Evidence: `cudnn` declares a fallback on every machine
         ([spec.py:40-52](../../../../xfuser/core/attention/backends/sdpa/spec.py#L40-L52)). The result of
         `Spec.unavailable()` depends on the installed packages and on the device. The alternatives are a backend
         whose package the block list of E32.2 holds, or a registry that the module of the fake runner factory
         installs with `registry.using()`
         ([registry.py:125-146](../../../../xfuser/core/attention/registry.py#L125-L146)), which is a replacement
         in the rank process (E46.1).
   4. Step 50:
      1. **Q50.1.** Does this step also test, on the GPU, the overlap check and the clones of FD30.5 and the CUDA
         random-number state in the inputs file? Evidence: the overlap check runs "for each device", and
         `UntypedStorage.clone()` "keeps the device" ([instance_a.md](../instance_a.md) sections 5.3.4.2 and
         5.3.5.2); `read_inputs()` validates a CUDA state in GPU mode ([instance_a.md](../instance_a.md) section
         7.4.1.2). No test item names these behaviors as tests that need a GPU.
   5. Step 51:
      1. **Q51.1.** For each candidate of Step 51.6.2 that is known when this gate runs: does version 1 change
         xDiT, or does it accept a limitation? Evidence: HL90 permits a change "only where a few first tested
         configurations needs a change", and [index.md](../index.md) section 2.2.4 limits this to the
         configurations of section 2.2.3. No source decides a candidate. Q34.1 (Step 32) asks the user about the
         candidate of Step 51.6.2.1; this question does not ask it again.
5. **Procedure** ([plan.md](../plan.md) section 3.3.4).
   1. The agent that runs this step compares each entity of item 3 with the sources. It does not ask again what the
      sub-items "Fixed by the sources" cite.
   2. It shows the user the exact list of what is not defined, and the questions of item 4. Then it stops. It
      writes no code and no provisional answer.
   3. The user has the specification updated in a specification session, and answers the questions of item 4.
   4. The agent checks each entity again. It writes the file and the section of each definition into the table of
      item 6. That location is authoritative for the later steps, also when its file is in the list of
      [plan.md](../plan.md) section 1.3 ([plan.md](../plan.md) section 1.1.4). It writes each answer into item 5
      of the step that uses it (Steps 48-51).
   5. Each of these edits is a protected document modification that the user approves
      ([plan.md](../plan.md) section 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E46.1 | |
   | E46.2 | |
   | E46.3 | |
   | E46.4 | |
   | E46.5 | |

7. **Pass criteria** ([plan.md](../plan.md) sections 3.3.4.5 and 3.3.5). Each row of the table of item 6 has a location,
   and the specification text at that location answers every question of the entity. For E46.2, each item 2-24 of
   [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`) has a step that tests it, or a recorded
   decision of the user. Item 5 of Steps 48-51 holds an answer for each question of item 4. Blocking by entity: Steps
   47-49 need E46.1, E46.2, E46.4 and E46.5; Step 50 needs E46.2 and E46.5; Step 51 needs only the answer to Q51.1;
   E46.3 blocks Step 68, and Step 78 or Step 79 only if its location gives that step a part of the permutations.

## Step 47: Fake runner: fault injection

1. **Type and goal.** `test`. Extend the fake runner of Step 22 with the control of the faults of E46.1 and with the
   content of E46.4 that Step 22 does not hold, so that the tests of Steps 48, 49, 59 and 79 can make each failure
   path on a selected rank and call, on CPU, without a model (HL20, HL140).
2. **Prerequisites.** Step 22 (the fake runner with the contract of the runner). Step 16 (`device.py`, whose
   synchronization the fake runner replaces). Step 30 (the helper of the tests that starts torchrun with the fake
   runner). Step 40 (the content of the fake runner for B). Step 01 (gate: E01.1, E01.2). Step 17 (gate: E17.8; the
   answer to Q22.1 in Step 22). Step 32 (gate: E32.7). Step 46 (gate: E46.1, E46.2, E46.4, E46.5).
3. **Target files.**
   1. `<harness tests>/fake_runner.py` (suggested; location from Step 01; the same module as in Step 22).
   2. `<harness tests>/test_fake_runner_faults.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) HL20, HL140, HL160, RL65, IA80.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.2.6, 2.8, 3.3.4.2, 4.3, 5.5.5, 5.6,
      7.3 and 8.4; [component_paths.md](../component_paths.md) section 5.5.6; the definitions that the location
      tables name for E46.1 and E46.4 (Step 46), E17.8 (Step 17) and E32.7 (Step 32).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 4, 5, 11, 15, 16, 22.6;
      `processes.md`: 16).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. The fake runner keeps the contract of the runner: `config`, `model`, `print_args()`, `preprocess_args()`,
      `initialize()`, `run()` and `cleanup()`; `config` has the fields of `xFuserArgs` that the support check reads;
      when `initialize()` returns, the default process group is initialized with `gloo`, and the runner sets no
      device ([instance_a.md](../instance_a.md) section 2.2.6.1).
   2. Without a setting of the control, the fake runner behaves as it does at the end of Step 40. Reason: the tests
      of Steps 30 and 40 use it for the best case.
   3. The step implements the channel, the addresses and the faults that the definition of E46.1 lists, and the content
      of E46.4. If the answer to Q22.1 (Step 22.5) gives Step 22 only the minimum, this step also adds the two
      pipelines with a shared module, the pipeline that the runner calls two times, and the direct call by the runner
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 4). Otherwise Step 22 holds them. The fake
      runner keeps what the weight cast of B needs to find its components (E32.7) and the content that Step 40 added for
      B. The step builds a fault only if a test of Step 48, 49, 59 or 79 uses it. If the definition of E46.1 lists
      a fault that no test of these steps uses, the agent tells the user before it writes that fault.
   4. The module of the fake runner factory replaces the synchronization of `device.py` when the control asks for a
      failure of RL65.2, RL65.3 or RL65.4 (the tests of Step 48.8.3.2, Step 48.8.3.3 and Step 48.8.5.4 use them). It has
      the failure of RL65.1 only if the location of E46.2.1.5 asks for a test of RL65.1 in a rank process
      (Step 48.8.3.4); otherwise only the tests of Steps 25 and 27, which start no rank, test RL65.1. The
      replacement happens in the rank process, when the rank imports the module in phase=initialization, and it
      replaces the attribute of the module `device`, because `capture.py` and `replay.py` call the function through
      the module ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.6;
      [instance_a.md](../instance_a.md) section 2.8.3). It replaces another function only if the definition of
      E46.1 permits it.
   5. A fault applies only at its address. A rank, a call or an instance that the control does not name runs
      without the fault.
   6. The fake runner makes no CUDA call (HL140; [spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 16). It imports no vendor package. Reason: the fake runner also runs in B,
      and B blocks the vendor packages (IB10.4).
   7. The fault "code of the pipeline catches an exception that is not an `Exception`" leaves a call open, with
      ABOUT_TO_START as its last status ([component_paths.md](../component_paths.md) section 5.5.6;
      [instance_a.md](../instance_a.md) section 8.4.2). The test that uses it is the cleanup scenario of Step 59
      (Step 59.6.7: the open call gets the call-level CRASHED or HANGED). The unit test of the rule is in
      Step 57.
   8. Not in this step: the tests that use the faults (Steps 48, 49, 59, 79).
7. **Estimated production code lines.** 0 (test code only; about 200 lines of the fake runner and 100 lines of
   tests).
8. **Required tests.**
   1. For each fault of E46.1: the fault acts at its address and not at another rank, call, phase or instance. A
      test runs at the lowest level that shows this: in one process where the fault needs no rank process, and with
      the torchrun helper of Step 30 otherwise. The ranks get the master address, the master port and the
      environment of E17.8.
   2. Without a setting of the control, the tests of Steps 22, 30 and 40 pass without a change.
   3. The replacement of the synchronization of `device.py` works in a rank process in CPU mode: a rank with the
      fault of RL65.3 ends with the exit code 1.
   4. The control rejects a setting that it does not know with an error that names the setting. Reason: a test
      with a wrong setting would pass without its fault.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_fake_runner_faults.py`, with the packaging of Step 01, and
      the test file of Step 22.
   2. Checklist:
      1. the channel, the addresses and the faults are those of the location of E46.1; the content is that of the
         location of E46.4;
      2. the contract of [instance_a.md](../instance_a.md) section 2.2.6.1 holds with and without a fault;
      3. the only replaced functions are those that E46.1 permits;
      4. no CUDA call; `gloo` only;
      5. no process stays alive after a test;
      6. each fault has a test that uses it in Step 48, 49, 59 or 79 (items 6.3, 6.4 and 6.7).

## Step 48: Rank program of A on several ranks: failure paths

1. **Type and goal.** `test`. Test the failure paths of the rank program of A with the fake runner, `gloo` and 2
   ranks that torchrun starts directly: the instance-level UNSUPPORTED, the ends of a rank with the record
   `exception=`, the records of phase=after_run when the replay lists differ, and the lock step of phase=replay
   after a failure on one rank (HL140).
2. **Prerequisites.** Step 30 (the best-case test of A on several ranks, with its helper that starts torchrun).
   Step 37 (the reader of the rank logs). Step 43 (the support checks). Step 44 (the warnings of FD30.5). Step 47
   (the faults). Step 01 (gate: E01.1, and E01.2 with E01.2.1.6). Step 17 (gate: E17.8). Step 42 (gate: E42.1.1.7,
   E42.2, E42.4). Step 46 (gate: E46.1, E46.2, E46.4, E46.5; Q48.1 and Q48.2 answered).
3. **Target files.**
   1. `<harness tests>/test_rank_a_failures.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) HL140, HL50, IA40, IA80, RL30-RL130, RL65, TD200, FD30.6,
      HLS17.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.2.6, 2.7, 3.4, 4.3, 5.5.5,
      5.6, 6, 6.3, 7.1, 7.3, 7.4.4 and 10; the definitions that the location tables name for E01.1 and E01.2
      (Step 01), E17.8 (Step 17), E42.1, E42.2 and E42.4 (Step 42), and E46.1, E46.2, E46.4 and E46.5 (Step 46).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 2, 3, 12, 19, 21.4, 21.6,
      22.5, 22.6, 23, 24.1, 24.2, 24.7, 24.8, 24.9, and 22.3 only for the test of item 8.3.4).
   4. Repository guidance: [SKILL.md](../../../../.github/skills/testing/SKILL.md).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q48.1: not answered (asked in Step 46).
   2. Q48.2: not answered (asked in Step 46).
6. **Scope and key invariants.**
   1. Each test starts torchrun with the command of Step 29 and the helper of Step 30, with `XDITTEST_RUNNER_FACTORY`
      set to the fake runner, 2 ranks and `gloo` ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`:
      16, 23, 24). The master address, the master port and the environment of the ranks follow E17.8. The ranks
      import `harness` and the module of the fake runner as the location of E01.1 says, and the marker of the tests
      follows the location of E01.2.1.6. No test uses the launcher (Stage 4) or pytest fixtures of the
      harness (Stage 7).
   2. No launcher enforces a deadline in these tests. Thus each torchrun call has the time limit of the helper of
      Step 30, and the helper kills the processes of torchrun when the limit ends (Step 30.6.3). The tests
      of a hang and of a crash with their statuses are in Step 59.
   3. When one rank exits with a nonzero code, torchrun stops the other ranks
      ([instance_a.md](../instance_a.md) section 2.7.4). Thus a test of an end of a rank asserts the rank log of
      the rank that ends, and requires no record in the logs of the other ranks.
   4. A test asserts the records of the rank logs, which it reads with the reader of Step 37, and the exit code of
      torchrun. It does not compute an expected value with the logic of the implementation
      ([SKILL.md](../../../../.github/skills/testing/SKILL.md)).
   5. A scenario that a test of Steps 25-28 proves in one process is not a part of this step. This step proves
      what needs rank processes: exit codes, the top level of `instance_rank.py`, the gather, and the barriers.
   6. The configurations of the tests have several cases, and a test of a fault asserts the records of each case
      on each rank (HL140). The rank with the fault follows the rule of E46.1.
   7. The tests run on CPU (HL140). What a test asserts about CUDA calls in a rank follows the location of E42.1.1.7.
   8. Not in this step: the statuses that the launcher appends (TD120; Step 59); the pytest outcomes (Steps 68, 78,
      79); the tests of B (Step 49).
7. **Estimated production code lines.** 0 (test code only; about 400 lines).
8. **Required tests.**
   1. **End of a rank with `exception=`** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12;
      [instance_a.md](../instance_a.md) sections 2.7.2 and 2.7.3). Step 28 holds the tests with one rank for
      `--help` in the flags, for `XDITTEST_RUNNER_FACTORY` set to `""`, for a rank log that exists before the rank
      starts, and for a run without a record `exception=` after `finished=true`. This step does not repeat them.
      It tests:
      1. an exception in each phase gives the record `exception=<type>: <message> traceback=<text>` and the exit
         code 1. The phases that run no code of the runner use a fault that E46.1 permits;
      2. a runner that does not initialize `torch.distributed`, or initializes it with other rank numbers or with
         another world size: the record `exception=` with `RuntimeError`, and the exit code 1
         ([instance_a.md](../instance_a.md) section 4.3).
   2. **Instance-level UNSUPPORTED on several ranks** ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 12, 19; [instance_a.md](../instance_a.md) section 3.4). Step 43 holds the tests of
      the UNSUPPORTED end on one rank. This step runs on 2 ranks: an abbreviation of the flag of a forced setting;
      `profile: true`; a setting that only the built runner shows (the post-build stage, with a condition of E42.2
      and the fault of Step 47 that changes `config` in the constructor of the runner). For each: the record
      `status=UNSUPPORTED` with the reason of E42.4 in the log of at least one rank, the same reason in each such
      record, a nonzero exit code of torchrun, no record `exception=`, and no record `phase=loading`.
   3. **Capture in a rank process** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.5, 22.6;
      [instance_a.md](../instance_a.md) sections 5.5.5 and 5.6):
      1. an exception that the pipeline does not handle: the record `exception=`, the exit code 1, and the call
         keeps CALL_EXCEPTION;
      2. an exception of the synchronization of RL65.2: the record `exception=` and the exit code 1;
      3. an exception of the synchronization of RL65.3: the same, no ABOUT_TO_START of the call, and the
         `traceback=` of the record `exception=` has the note `before the call <call_id> of the case <case_id>
         (RL65.3)`;
      4. only if the location of E46.2.1.5 asks for a test of RL65.1 in a rank process: an exception of the
         synchronization of RL65.1 after a return of a component gives CALL_EXCEPTION to the call, and the caller
         of the component gets the exception ([spec_update.md](../../spec_update.md)
         `harness_tests.md (new file)`: 22.3). Otherwise only the tests of Steps 25 and 27, which start no rank,
         test RL65.1.
   4. **phase=after_run** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 23;
      [instance_a.md](../instance_a.md) sections 6.1 and 6.3):
      1. replay lists that differ between the ranks, because one rank does not make a call: each rank writes the
         CASE_CALLS_MISMATCH records of its own calls, with `reason=` only on the mark of its current call, and
         the reason names the current call of each rank;
      2. the NOT_REACHED records of a rank come before its CASE_CALLS_MISMATCH records;
      3. a call with CASE_CALLS_MISMATCH gets no PRE_FIDELITY, and the other calls get their fidelity checks on all
         ranks;
      4. the two barriers of [instance_a.md](../instance_a.md) section 6, if the answer to Q48.2 puts them into
         this step.
   5. **phase=replay** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.1, 24.2, 24.8, 24.9;
      [instance_a.md](../instance_a.md) sections 7.1 and 7.3):
      1. a component without a collective whose replay gives another result on one rank: FIDELITY_FAILED on that
         rank, FIDELITY_PASSED on the other rank, and both ranks continue with the next call and write
         `finished=true`;
      2. a component that raises in the replay on one rank: FIDELITY_EXCEPTION with `reason=` and `traceback=` on
         that rank, and the lock step as in item 5.1;
      3. a failure of the read on one rank (a fault that E46.1 permits): FIDELITY_READ_FAILED on that rank, no call
         of the component for this replay on that rank, and the lock step as in item 5.1;
      4. an exception of the synchronization of step 3 and of step 5 (RL65.4): the record `exception=` with the
         note of [instance_a.md](../instance_a.md) section 7.3.4 in `traceback=`, and the exit code 1;
      5. no rank log of A has PRE_REPLAY or CALL_A_NOT_APPROPRIATE.
   6. **`TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`** in the environment of ranks that the test starts directly, with the
      inputs file of Q48.1: the `reason=` of FIDELITY_READ_FAILED names the variable and the error of
      `torch.load()` ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.7;
      [instance_a.md](../instance_a.md) section 7.4.4).
   7. **Warnings in the records** (FD30.6; [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.6):
      a call whose inputs have views of one storage with two dtypes and two storages that overlap has both warnings in
      its DUMPED record, and the next record of the call has no warning of the save.
   8. **An input that FD30.3 does not permit** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`:
      21.4): a call with an `nn.Module` argument gets the call-level UNSUPPORTED on each rank, the pipeline run
      continues, and the other cases get their statuses.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_a_failures.py`, with the packaging of Step 01 and the
      selection of E46.5.
   2. Checklist:
      1. each test item of the table of E46.2 that names this step has a test;
      2. each test starts torchrun directly, on CPU, with `gloo`;
      3. no test repeats a test of Steps 25-28 that needs no rank process;
      4. no test requires a record of a rank that torchrun stopped;
      5. each torchrun call has a time limit, and no process stays alive after the tests;
      6. the tests assert all cases of the configuration on all ranks.

## Step 49: Rank tests that are specific to B

1. **Type and goal.** `test`. Test the behavior that only B has in the rank program, with the fake runner, `gloo`
   and 2 ranks that torchrun starts directly, after a run of A in the same configuration directory: the IB80
   checks, the expected settings of layer 3, the dtype audit, CALL_A_NOT_FOUND, CALL_A_NOT_APPROPRIATE, the replays
   of the inputs of A with their failures, and the deletions of RL120 (HL140).
2. **Prerequisites.** Step 40 (the best-case test of A then B, with its helper). Step 33 (the layer-3 settings of
   B). Step 43 (IB80). Step 45 (the audit). Step 47 (the faults). Step 01 (gate: E01.1, and E01.2 with E01.2.1.6).
   Step 17 (gate: E17.8). Step 32 (gate: E32.1, E32.2, E32.3, E32.6, E32.7). Step 42 (gate: E42.1.1.7,
   E42.4, E42.5, E42.6). Step 46 (gate: E46.1, E46.2, E46.4, E46.5; Q49.1 answered).
3. **Target files.**
   1. `<harness tests>/test_rank_b.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) HL140, IB10, IB30, IB50, IB80, RL80, RL90, RL100, RL120,
      HLS17 rows 10-15, 26 and 27.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.4, 3.4, 6.1, 6.3, 6.4, 7.1, 7.2, 7.3,
      9 and 10; [test_definition.md](../test_definition.md) sections 3.2 and 4; the definitions that the location
      tables of Steps 32, 42 and 46 name for the entities of item 2, and the locations of E01.1 and E01.2 (Step
      01) and of E17.8 (Step 17).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 2, 12, 13, 16, 17;
      `harness_tests.md (new file)`: 2, 12, 14, 19, 23, 24.1, 24.2, 24.4).
   4. Repository guidance: [SKILL.md](../../../../.github/skills/testing/SKILL.md).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q49.1: not answered (asked in Step 46).
6. **Scope and key invariants.**
   1. Each test runs A and then B with the helper of Step 40, in one configuration directory, with 2 ranks and
      `gloo`. The rules of Step 48.6.2 to Step 48.6.7 apply, and the ranks get the master address, the master port and
      the environment of E17.8. The import of `harness` and of the module of the fake runner in the ranks follows
      the location of E01.1, and the marker of the tests follows the location of E01.2.1.6.
   2. B gets the same cases as A (IB10.6), and its rank input has the field `reference`
      ([instance_a.md](../instance_a.md) section 2.2.3). The test makes the rank input of B as the definitions of
      E32.1, E32.3 and E32.6 say.
   3. A test that needs a fault in one instance only uses the instance address of E46.1.
   4. Not in this step: the case statuses that the launcher appends after a crash of B, for example FAILED_TO_START for
      a call without CALL_A_NOT_APPROPRIATE ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 14;
      Step 59); the deletion of the files that stay after B ends (TD150; Step 57); the pytest outcomes (Steps 68, 78,
      79).
7. **Estimated production code lines.** 0 (test code only; about 350 lines).
8. **Required tests.**
   1. **IB80** ([instance_a.md](../instance_a.md) sections 2.4.1 and 3.4; E42.5), with the backends of Q49.1:
      1. a self-attention backend of B that declares a fallback: B ends in the pre-build stage with the
         instance-level UNSUPPORTED, the exit code 1 and no record `exception=`, after A ran;
      2. a backend that needs a blocked vendor package, as E42.5 defines it: the same;
      3. a backend with a reason of IB80 that only the constructor of the runner sets: UNSUPPORTED in the
         post-build stage;
      4. a configuration of B without a backend that E42.5 rejects: no UNSUPPORTED.
   2. **Expected settings of B** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 19;
      [test_definition.md](../test_definition.md) section 3.2.4): with the settings of layer 3 (Step 33),
      `gemm_quantization` `none` and a removed `cross_attention_backend` give no UNSUPPORTED; an `args` key
      `cross-attention-backend` gives the instance-level UNSUPPORTED.
   3. **Dtype audit** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12; `instance_b.md`: 17):
      in a full run of B, the output of the ranks has the warning of E42.6 for the operation of the fake component that
      E46.4 defines, and no warning for an operation of the harness: the saves, the reads, the casts, the comparisons,
      `all_gather_object()` and the barriers. In the run of A, the output has no warning of the audit.
   4. **CALL_A_NOT_FOUND** (HLS17 row 26; [instance_a.md](../instance_a.md) sections 6.1.7 and 6.4.2.2): for a call that
      rank r of A dumped and that rank r of B did not make, rank r of B writes the record, after all other records of
      phase=after_run ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 23). The record also comes
      for a call that has CASE_CALLS_MISMATCH in A ([spec_update.md](../../spec_update.md) `instance_b.md`: 12.4).
   5. **CALL_A_NOT_APPROPRIATE** (HLS17 row 27; [instance_a.md](../instance_a.md) section 7.1.1.1;
      [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 14): for a call of the final replay list of
      B that one rank of A did not dump, and for a call that has CASE_CALLS_MISMATCH on a rank of A: each rank of B
      writes the record directly after the record that ends the fidelity check of the call; `reason=` names the ranks of
      A without DUMPED and the ranks of A with CASE_CALLS_MISMATCH; the call has no PRE_REPLAY.
   6. **Order of the records and deletions** ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`:
      24.4; [instance_a.md](../instance_a.md) sections 7.1, 7.3.3 and 9.3; RL120): in each rank log of B, all records of
      the fidelity checks come before the first PRE_REPLAY. After B ends, the files of the `files=` field of each DUMPED
      record of B whose call settled do not exist: after REPLAYED, after CALL_A_NOT_APPROPRIATE, after
      CASE_CALLS_MISMATCH and after a failure status of the replay of the inputs of A. The file of the `file=` field of
      each REPLAYED record exists. The data files of A exist.
   7. **Failures of the replay of the inputs of A on one rank** ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 24.1, 24.2; [instance_a.md](../instance_a.md) section 7.3):
      1. the inputs file of one rank of A is missing when B starts (the test deletes it between A and B):
         REPLAY_READ_FAILED with `reason=` and `traceback=` on that rank, REPLAYED on the other rank, and both
         ranks continue with the next call;
      2. the outputs file of the replay exists before B starts: REPLAY_WRITE_FAILED on that rank, and the existing
         file is unchanged ([instance_a.md](../instance_a.md) sections 5.3.8 and 5.4.2);
      3. a component without a collective that raises in the replay of the inputs of A on one rank:
         REPLAY_EXCEPTION on that rank, and the lock step as in item 7.1;
      4. an exception of `cast_inputs_of_a()`: REPLAY_CAST_FAILED, if the definition of E46.1 permits a fault for
         it. Otherwise the test of Step 39 or of Step 27 is the only test of this status.
   8. **Read of the rank log of A** ([instance_a.md](../instance_a.md) section 6.4.1.2): the rank log of one rank
      of A is missing when B starts: that rank of B ends in phase=after_run with the record `exception=` and the
      exit code 1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_b.py`, with the packaging of Step 01 and the selection
      of E46.5.
   2. Checklist:
      1. each test item of the table of E46.2 that names this step has a test;
      2. each test runs A before B in one configuration directory, on CPU, with `gloo`;
      3. no IB80 test depends on the installed vendor packages or on a GPU;
      4. the audit test shows a warning for the component and none for the harness;
      5. the rules of the checklist of Step 48.9.2.3 to Step 48.9.2.6 hold.

## Step 50: Data-file tests that need a GPU

1. **Type and goal.** `test`. Test, on one GPU, the behavior of `harness/data_files.py` that a CPU test cannot
   show: a device tensor in `expected` of `compare_outputs()`, the device of the tensors that `read_inputs()` gives,
   and `save_outputs()` of device tensors.
2. **Prerequisites.** Step 19 (`save_inputs()`, `save_outputs()`). Step 20 (`read_inputs()`, `read_outputs()`,
   `compare_outputs()`). Step 44, if the answer to Q50.1 adds the tests of FD30.5. Step 01 (gate: E01.2.1.4:
   the place of the tests that need a GPU). Step 17 (gate: E17.2, the payload that the tests read back). Step 46
   (gate: E46.2, E46.5; Q50.1 answered).
3. **Target files.**
   1. `<harness tests>/test_data_files_gpu.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) HL140, HL100, FD30.1, FD30.2, RL100.6.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 5.4.2, 7.4.1, 7.4.2 and 7.7.2.3; the
      definition that the location table of Step 46 names for E46.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 16, 24.5; `files.md`: 18).
   4. Repository guidance: [SKILL.md](../../../../.github/skills/testing/SKILL.md).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q50.1: not answered (asked in Step 46).
6. **Scope and key invariants.**
   1. The tests call the functions of `data_files.py` in one process. They start no rank and need no fake runner.
      Reason: these functions use no rank log, so a script can call them (HL100;
      [instance_a.md](../instance_a.md) section 2.3.4).
   2. The reason that each test needs a GPU ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 16):
      1. `compare_outputs()` copies a device tensor of `expected` to the CPU for the byte view
         ([instance_a.md](../instance_a.md) section 7.7.2.3);
      2. `read_inputs()` gives no `map_location` to `torch.load()`, so each tensor gets the device that it had in
         the run (FD30.1; [instance_a.md](../instance_a.md) section 7.4.1);
      3. `save_outputs()` detaches each output tensor and copies it to a plain CPU `torch.Tensor`
         ([instance_a.md](../instance_a.md) section 5.4.2).
   3. The tests run on 1 GPU through the scheduler: `/opt/brr/brr run --gpus 1 -- <command>`. They write only into
      the temporary directory of pytest.
   4. A CPU run of the tests of the harness does not run these tests, by the selection of E46.5. A test that did
      not run is not a validation ([SKILL.md](../../../../.github/skills/testing/SKILL.md)): the report of the step
      gives the hardware, the command, and the numbers of passed, skipped and deselected tests.
   5. Not in this step: the alignment of 512 bytes on a GPU (Step 82); the real model (Steps 31, 41, 61, 83).
7. **Estimated production code lines.** 0 (test code only; about 100 lines).
8. **Required tests.**
   1. `compare_outputs()` with a `cuda` tensor in `expected` and a `cuda` tensor in `result`, and with a `cuda`
      tensor on one side only: equal values give no difference, a different value gives the difference of the
      bytes, and no case raises ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.5).
   2. `save_inputs()` of `cuda` input tensors (a slice at a storage offset, and two views of one storage), then
      `read_inputs()`: each tensor is on the same `cuda` device, with the dtype, the sizes, the strides, the storage
      offset and the values of the run, and the two views share one storage (FD30.1).
   3. `save_outputs()` of `cuda` output tensors, also a `torch.nn.Parameter`, then `read_outputs()`: each leaf is a
      plain CPU `torch.Tensor` with the dtype, the sizes and the values of the output (FD30.2).
   4. The tests that the answer to Q50.1 adds.
9. **Verification command and reviewer checklist.**
   1. Command: `/opt/brr/brr run --gpus 1 -- python -m pytest <harness tests>/test_data_files_gpu.py`, with the
      packaging of Step 01 and the selection of E46.5.
   2. Checklist:
      1. each test has the reason why it needs a GPU;
      2. the CPU run of the tests of the harness does not collect or does not run these tests, as E46.5 defines;
      3. the tests ran on a GPU, and the report shows no skipped test;
      4. the tests write no file outside the temporary directory of pytest.

## Step 51: xDiT changes (conditional, HL90)

1. **Type and goal.** `code`. Make the changes of the xDiT source code that a spike, a milestone or a step showed
   to be necessary for the configurations of [index.md](../index.md) section 2.2.3 (HL90). If no need exists, the
   step is closed with the result "not needed".
2. **Prerequisites.** Step 46 (gate: only the answer to Q51.1). Step 32 (gate: the answer to Q34.1 in Step 34).
   The records of Steps 03, 04, 31 and 41 in the facts database. For each change, the approval of the user (item
   6.3).
3. **Target files.**
   1. The files of `xDiT/xfuser/` that an approved change names. No file is known before the user decides.
   2. The tests of the change, in the test trees of xDiT that
      [SKILL.md](../../../../.github/skills/testing/SKILL.md) gives.
   3. The place that documents the change. [index.md](../index.md) section 2.2.4 points to
      [xdit_changes.md](../xdit_changes.md), which [plan.md](../plan.md) section 1.3 lists as outdated. The agent
      asks the user where the change is documented, and each edit of a document needs the approval of the user.
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) HL90, HL70, IB10.1.
   2. Up-to-date specification: [index.md](../index.md) sections 2.1, 2.2.3, 2.2.4 and 2.2.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 9, 15; `xdit_changes.md`: 6).
   4. Repository guidance: [AGENTS.md](../../../../AGENTS.md) of xDiT, with
      [SKILL.md](../../../../.github/skills/testing/SKILL.md) for a code change and
      `.github/skills/documentation/SKILL.md` for a change of documentation.
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q51.1: not answered (asked in Step 46).
6. **Scope and key invariants.**
   1. Version 1 changes xDiT only where the configurations of [index.md](../index.md) section 2.2.3 need a change
      (HL90; [index.md](../index.md) section 2.2.4). The harness runs other models as they are and does not fix
      them ([index.md](../index.md) section 2.2.5). Where possible, a change is a refactor that makes a component
      testable, not a hack around hidden coupling (HL90).
   2. Candidates. The list decides nothing; the user decides each candidate (Q51.1):
      1. xDiT sets the global `torch.backends.cuda.matmul.allow_tf32 = True` during a forward pass of one component
         and restores it afterwards. In B, this breaks the full fp32 matrix precision of IB10.1 for that component
         ([spec_update.md](../../spec_update.md) `instance_b.md`: 15, an open question for the user). Q34.1
         (Step 32) asks the user what B does. This step holds the change only if that answer needs a change of
         xDiT;
      2. B keeps `gemm_config` and the advanced precision targets while it sets `gemm_quantization` to `none`
         ([spec_update.md](../../spec_update.md) `instance_b.md`: 9);
      3. a fact of Step 03 or of Step 31: the interception, the dump or the replay of a component of the
         configurations needs a change of xDiT;
      4. a fact of Step 04 or of Step 41: B does not build or does not run with the vendor packages blocked and the
         default backends, or its casts or its memory need a change of xDiT;
      5. a need that a code step or a test step reported to the user.
   3. For each candidate, the agent reports to the user: the evidence, the smallest change that solves the problem,
      the alternative without a change of xDiT (a limitation that Step 84 documents, HL70), and all effects of the
      change on the requirements, the specification, the plan and the code that exists. The agent changes xDiT only
      after the user approves that change.
   4. Not a candidate: the steps of `main()` of `xfuser/cli.py` stay in `main()` in version 1, and the launcher
      copies their order ([spec_update.md](../../spec_update.md) `xdit_changes.md`: 6).
   5. If the user approves no change, the step is closed with "not needed", and the result names each candidate and
      the decision of the user for it.
   6. A need that shows after this step is closed, for example in Step 61 or in Step 83, follows
      [plan.md](../plan.md) section 3.5.4: the agent stops and asks the user.
   7. Not in this step: a change of the harness that takes the place of a change of xDiT; it belongs to the step
      that owns the code, after the decision of the user.
7. **Estimated production code lines.** 0 if the step is closed with "not needed". Otherwise the agent gives the
   estimate with each change that it proposes; a change above about 150 lines ([plan.md](../plan.md) section 2.7)
   is a reason to ask the user for a split.
8. **Required tests.**
   1. For each approved change: the tests that [SKILL.md](../../../../.github/skills/testing/SKILL.md) requires for
      the changed code, at the lowest stable API boundary that proves the behavior.
   2. The check that showed the need runs again and passes. If that check is a spike or a milestone on the real
      model, [plan.md](../plan.md) section 3.5.1 applies: the agent asks the user for the permission for
      `/opt/brr/brr run --gpus 8 -- ...` each time.
   3. The tests of the harness that the change can affect pass.
9. **Verification command and reviewer checklist.**
   1. Command: the selectors of [SKILL.md](../../../../.github/skills/testing/SKILL.md) for the changed code, for
      example `python -m pytest tests/unit -m "not accelerator"` in `xDiT/`, and the command of the check of item
      8.2.
   2. Checklist:
      1. each change has an approval of the user and serves a configuration of [index.md](../index.md) section
         2.2.3;
      2. no change is larger than the approved one;
      3. the documentation of the change is at the place that the user named;
      4. if the step is closed with "not needed", the result lists each candidate with the decision of the user.
