# Step 32: Specification gate: contract of B

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `gate`. The step makes the contract of B complete in the specification before Steps 33-35 and
   the later steps that use it. It contains no coding.
2. **Prerequisites.**
   1. Step 04. Its facts (B on Wan2.2 with blocked vendor packages and fp32 weights) feed E32.2 and E32.7.
   2. The step depends on no code step, so it can run before the code steps of Stage 1
      ([plan_step_gate.md](../plan_step_gate.md): 3.3.6).
   3. Other gate steps define these points, and this step does not ask them again: E13.6 (`RankInput` JSON form;
      [instance_a_2_2.md](../instance_a_2_2.md): 2.2.2-2.2.4), E17.5 and E17.6 (rebuild of containers;
      [instance_a_5_3.md](../instance_a_5_3.md): 5.3.5.3), E23.1 (load dtype of B; [instance_a_4.md](../instance_a_4.md): 4.2.2) and Q08.1 (key order of
      the layers; [test_definition_3_2.md](../test_definition_3_2.md): 3.2, introduction).
3. **Shared entities.**
   1. **E32.1: layer-3 settings of B.**
      1. Fixed by the sources:
         1. Layer 3 applies in B only, after the merged xDiT settings and the forced settings of layer 2
            (test_definition_3_2.md: 3.2.3).
         2. `attention_backend` is the self-attention backend of B. `cross_attention_backend` is the cross-attention
            backend of B if the user set it. Otherwise layer 3 removes the key `cross_attention_backend` from `args`,
            also when the entry sets it for A ([requirements_IB.md](../requirements_IB.md): IB80; test_definition_3_2.md: 3.2.3 and [test_definition_4.md](../test_definition_4.md): 4.2-4.3).
         3. Layer 3 resets `solattn_beta`, `solattn_beta_schedule`, `solattn_tilt_rank`, `sparseattn_block_size`,
            `mha_v4_kv_splits`, `use_sparseattn_head_balance`, `use_spargeattn_head_balance`, `attention_a2a`,
            `attention_a2a_hadamard`, `attention_a2a_output`, `ulysses_a2a` and `ulysses_sdma_*` (IB10.5;
            User's decision: [instance_b_new.md](../instance_b_new.md): 1.3).
         4. `gemm_quantization` is `none` in B (IB10.2; [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 19).
         5. "No compile" of IB10.5 comes from layer 2, which sets `use_torch_compile` to `False`
            (test_definition_3_2.md: 3.2.2).
         6. `expected_flags` holds the flags of only the settings that layers 2 and 3 set, made with the flag
            builder, so its first two items are `--model` and the model. `expected_fields` holds the names of the
            settings that layers 2 and 3 set or remove, as the parser of the xDiT runner names them (the `dest` of
            the option). A setting that a layer removes gives the default of the parser in both parses
            (instance_a_2_2.md: 2.2.3, [instance_a_3_4.md](../instance_a_3_4.md): 3.4.3; test_definition_3_2.md: 3.2.4).
      2. Undefined:
         1. For each option of item: 3.1.1.3: does layer 3 remove the key, or set a value, and which value?
         2. Which option names does `ulysses_sdma_*` stand for? A search of
            [args.py](../../../../xfuser/config/args.py) finds `ulysses_sdma_head_groups`,
            `ulysses_sdma_group_streams` and `ulysses_sdma_overlap_qkv`. The gate session reads the parser again
            and confirms the list.
         3. IB10.2 (quantization off): which keys does layer 3 set or remove besides `gemm_quantization`? The parser
            has, for example, `gemm_config`, `use_fp8_gemms`, `use_fp4_gemms`, `use_int8_gemms`,
            `use_fp8_text_encoder`, `fp8_precision_override_prefix_patterns` and
            `fp8_precision_override_suffix_patterns`. If `gemm_quantization` is `none` and B keeps a `gemm_config` file
            with precision targets, xDiT raises `ValueError` ([_facts/quant-off-breaks-ci-settings.md](../_facts/quant-off-breaks-ci-settings.md): fact 4).
         4. IB10.3 (dense attention): which keys does layer 3 set or remove besides the two backend keys?
         5. IB10.5: which keys give "no step cache" (the parser has `cache_method`, `cache_config`, `use_teacache`,
            `use_fbcache`), "no FP8 communication" (`use_fp8_comms`, `fp8_comms_scale`,
            `fp8_comms_safety_factor`) and "no hybrid schedules" (`use_hybrid_attn_schedule`,
            `use_hybrid_gemm_schedule` and their options)? Step caching and hybrid schedules already make an
            instance UNSUPPORTED in the pre-build check ([requirements_TD.md](../requirements_TD.md): TD200; instance_a_3_4.md: 3.4.1.2).
         6. Does layer 3 change `memory_efficient_replicated_load`
            ([index.md](../index.md): 2.2.3.6) or `memory_efficient_sharding` (IB10.2)? Layer 3 must not change a setting that selects a load dtype, for example `vae_dtype` (IB20; instance_a_4.md: 4.2.2).
         7. The `dest` name of each setting of layer 3 for `expected_fields`.
         8. The form in which the layer-3 builder gets the parameters of B. `harness.Reference` exists only from
            Step 63 on, and Steps 40 and 41 use the builder before that step. The interface of the builder must
            stay the same when `harness.Reference` exists (Step 63) and the configuration fixture uses the builder
            (Step 76). Step 08 keeps the interface of its layer code so that Step 33 adds layer 3 without a change
            for the callers that use A.
         9. Answered by the sources: the order of the keys of `args` after layer 3. A key that `args` already has
            keeps its position, and a new key goes to the end, as for layer 2 (test_definition_3_2.md: 3.2, introduction).
      3. Candidate owning file (candidate; the user decides): `instance_b.md` (document map,
         index.md: 6.3.1).
      4. Used by: Steps 33, 40, 49, 76. The entity E36.6 (Step 36) builds on this entity.
      5. User decisions: the reset list of item: 3.1.1.3.
   2. **E32.2: blocked vendor packages.**
      1. Fixed by the sources:
         1. B blocks the vendor packages (IB10.4) in `process_setup()`, the first step of phase=initialization
            ([instance_a_2_4.md](../instance_a_2_4.md): 2.4.1, [instance_a_3_1.md](../instance_a_3_1.md): 3.1).
         2. The rank program imports no torch and no xfuser before `process_setup()`. `process_setup()` of B
            imports torch itself, after it blocks the packages. Reason: `import torch` loads the entry points of
            the group `torch.backends`, so torch can import other packages
            ([instance_a_2_3.md](../instance_a_2_3.md): 2.3.3, 2.3.3.1).
         3. An attention backend that needs a blocked vendor package makes B UNSUPPORTED (IB80).
            [su_instance_b.md](../../su_instance_b.md): 16 names `aiter` as a blocked vendor
            package.
      2. Undefined:
         1. The complete list of the blocked package names. No source of plan.md: 1.1.1-1.1.3 gives it. The list in
            `instance_b.md` is a non-binding hint.
         2. The mechanism of the block and its required effect on `import <name>`, on `import <name>.<submodule>`
            and on `importlib.util.find_spec()`. No source of plan.md: 1.1.1-1.1.3 names a mechanism.
         3. Which packages must stay importable for xDiT.
         4. What `process_setup()` does when a package of the list is in `sys.modules` before the call.
         5. The one place of the list in the code. The IB80 checks do not use the list (instance_a_3_4.md: 3.4.2.3).
         6. What the facts of Step 04 show for the list and the mechanism on Wan2.2.
      3. Candidate owning file (candidate; the user decides): `instance_b.md`.
      4. Used by: Steps 34, 49.
      5. User decisions: none in the sources.
   3. **E32.3: `RankInput.reference`.**
      1. Fixed by the sources:
         1. The field is `dict[str, object] | None`. It exists in B only and holds only the parameters of B that
            the rank uses. They include the reference dtype. `InstanceB.__init__()` validates its inner fields
            (instance_a_2_2.md: 2.2.3).
         2. The configuration fixture makes the field (instance_a_2_2.md: 2.2.1;
            [su_pytest_integration.md](../../su_pytest_integration.md): 8).
         3. The reference dtype is one of the strings `"float32"`, `"bfloat16"` and `"float16"`
            (test_definition_4.md: 4.1).
         4. `RankInput` checks only that the field is a `dict` in B and `None` in A
            (instance_a_2_2.md: 2.2.4). The JSON form of the rank input is E13.6, and
            Step 14 needs only E13.6.
         5. The JSON transport does not keep a `tuple`: the encoder accepts it ([files_new_1.md](../files_new_1.md): 1.4), and `RankInput.from_json()` gives a `list`. Thus the value types of the inner fields and their validation in `InstanceB.__init__()` must not rely on a `tuple`, at any level.
      2. Undefined:
         1. The key names and the value types of the inner fields.
         2. The rules of the validation: required keys, unknown keys, values.
         3. Which function makes the `dict` from the parameters of B, and in which module. Steps 40 and 41 need
            it before the configuration fixture (Step 76) exists.
         4. Where the set of the permitted dtype names lives, so that the check during collection (Step 63) and
            `InstanceB.__init__()` (Step 34) do not keep two copies.
      3. Candidate owning file (candidate; the user decides): `instance_b.md`.
      4. Used by: Steps 33, 34, 35, 39, 40, 49, 63, 76. The entity E36.6 (Step 36) builds on this entity.
      5. User decisions: none in the sources.
   4. **E32.4: mantissa helper (IB18).**
      1. Fixed by the sources:
         1. B casts data to the reference dtype if the data dtype has fewer mantissa bits than the reference
            dtype. It never casts boolean and integer dtypes (IB18).
         2. Data with more precision than the reference dtype stays unchanged (IB20).
         3. The rule exists once in the code: the alignment check needs no second copy of it
            ([instance_a_7_5.md](../instance_a_7_5.md): 7.5.2.2).
         4. `torch.complex64` and `torch.complex128` are permitted input dtypes. `torch.complex32` is not, because
            IB18 defines no complex promotion target (instance_a_5_3.md: 5.3.3).
      2. Undefined:
         1. The module of the helper and its signature. Steps 35, 39 and 45 use it.
         2. The result for `torch.complex64` and `torch.complex128`. Note for the gate session: the parts of
            `torch.complex64` are `float32` values, and no reference dtype of
            test_definition_4.md: 4.1 has more mantissa bits than `float32`.
         3. The result for a floating-point dtype outside the permitted input dtypes, which a model weight can
            have (for example a `float8` dtype).
         4. With the reference dtype `float16`, the rule casts `bfloat16` data (7 mantissa bits, 8 exponent bits)
            to `float16` (10 mantissa bits, 5 exponent bits), so values outside the `float16` range become `inf`.
            Does IB18 apply as written in this case?
      3. Candidate owning file (candidate; the user decides): `instance_b.md`.
      4. Used by: Steps 35, 39, 45, 84. The audit of IB30 (Step 45) decides "less precision than the reference dtype"
         with this helper. E42.6 (Step 42) asks what the audit does with the boolean, integer and complex dtypes,
         and it does not ask the rule of the helper again.
      5. User decisions: `torch.complex32` is not a permitted input dtype
         (instance_a_5_3.md: 5.3.3).
   5. **E32.5: same N and parallel layout in A and B.**
      1. Fixed by the sources:
         1. B uses the same configuration, the same world size and the same parallel layout as A, with the
            changes of IB10.1-IB10.6 (IB10). N is the same for A and B ([requirements_HL.md](../requirements_HL.md): HL120).
         2. `InstanceB.after_run_shared()` relies on it: the rank log of rank r of A exists for each rank r of B
            ([instance_a_6_4.md](../instance_a_6_4.md): 6.4.1.2).
      2. Undefined:
         1. Answered by the sources: layer 3 changes no setting that changes N or the parallel layout
            (`num_gpus`, an `args` key `nproc_per_node`, the parallel degrees), because B has the configuration, the
            world size and the parallel layout of A with only the changes of IB10.1-IB10.6 (IB10). Step 33 holds
            this invariant and its test. An option inside the value of another setting is the exception (instance_b_new.md: 6.1).
         2. Where is the equality of N checked: in the launcher of B, in the configuration fixture, or nowhere?
         3. Who gives the equality in Steps 40 and 41, which run without a launcher?
      3. Candidate owning file (candidate; the user decides): `processes.md` for item: 3.5.2.2-3.5.2.3.
      4. Used by: Steps 40, 41, 55, 76. The entity E36.6 (Step 36) builds on this entity.
      5. User decisions: none.
   6. **E32.6: the cases of B are the cases of A.**
      1. Fixed by the sources: the fixture runs B for the same test cases that A used (TD115). B gets the same
         list of component paths as A (IB10.6). `cases` holds the case identifiers of the selected cases in the
         order of `components` (instance_a_2_2.md: 2.2.3).
      2. Undefined:
         1. Which code gives the same list to A and B, and does any code check that the two lists are equal?
         2. Who gives the equality in Steps 40 and 41, which run without the configuration fixture?
      3. Candidate owning file (candidate; the user decides): `pytest_integration.md`.
      4. Used by: Steps 40, 41, 49, 76. The entity E36.6 (Step 36) builds on this entity.
      5. User decisions: none in the sources.
   7. **E32.7: the components that the weight cast of IB20 converts.**
      1. Fixed by the sources:
         1. B converts all components at once (IB20). `after_load(runner)` does it at the end of phase=loading,
            after the check of the rank numbers and after `device.configure_mode()`
            (instance_a_2_4.md: 2.4.1, instance_a_4.md: 4.4).
         2. The contract of the runner gives `runner.model`, the runner model object
            (instance_a_2_2.md: 2.2.6.1.2; index.md: 3.1.1).
      2. Undefined:
         1. How does `after_load()` find all components from `runner`: which attributes of the runner model object,
            and which kinds of objects (`nn.Module` objects, pipelines, tensors that are not parameters or buffers)?
         2. How does it treat a module or a parameter that several components share?
         3. What must a fake runner hold so that the rule finds its components (Steps 40, 47, 49)?
            [harness_tests.md](../harness_tests.md): 6 gives the components of the fake runner of Step 22. This item asks only what the rule of IB20
            adds to them.
         4. What do the facts of Step 04 show about the places of the weights of the Wan2.2 runner model object?
      3. Candidate owning file (candidate; the user decides): `instance_b.md`.
      4. Used by: Steps 35, 40, 47, 49. The entity E46.4 (Step 46) refers to this entity.
      5. User decisions: none in the sources.
4. **Single-step questions.**
   1. Step 33: none. All open points of Step 33 are in E32.1 and E32.3.
   2. Step 34:
      1. **Q34.1.** xDiT sets the global `torch.backends.cuda.matmul.allow_tf32 = True` during a forward pass of one
         component and restores it afterwards, which breaks the full fp32 matrix precision of IB10.1 in B for
         that component. What does B do? Evidence: `frame_statistics()` of the model VDN-H3
         ([linear_branch.py:173-178](../../../../xfuser/model_executor/models/transformers/vdn_minimax_h3/linear_branch.py#L173-L178)). An answer that needs an xDiT change goes to Step 51
         (HL90). An answer that accepts the effect is a limitation for Step 84.
      2. **Q34.2.** Which exception type does `InstanceB.__init__()` raise for a `reference` that breaks the rules
         of E32.3? Evidence: instance_a_2_2.md: 2.2.3 says only that the method validates
         the inner fields. [instance_a_2_6.md](../instance_a_2_6.md): 2.6.1.3 and [instance_a_2_7.md](../instance_a_2_7.md): 2.7.2 define where the rank builds the object and how the rank reports the failure.
   3. Step 35:
      1. **Q35.1.** The mechanism of the cast of a parameter and of a buffer: does the cast keep the `Parameter`
         object and the module objects (a change in place), or can it replace them? Evidence: IB20 and
         instance_a_2_4.md: 2.4.1 give only the result ("Casts the model"). The only
         mechanism text is in the outdated `instance_b.md`, which is a non-binding hint.
5. **Procedure** (plan_step_gate.md: 3.3.4).
   1. The gate session checks each entity of item: 3 against the sources and against the facts of Step 04.
   2. It shows the user the exact list of what is missing for each entity, and stops.
   3. The user has the specification updated in a specification session. A step is blocked only by the entities
      and the questions that it uses: it waits until the table of item: 6 has the location of each such entity, and
      until the step has the answer to each such question (plan_step_gate.md: 3.3.5).
   4. When an entity is defined, the gate session records the file and the section of its definition in the
      table of item: 6. That location is authoritative for the later steps, also when the file is otherwise an
      outdated hint.
   5. The gate session asks the user each question of item: 4 and writes each answer into the step that uses it:
      into [step_34.md](step_34.md): 5 or [step_35.md](step_35.md): 5; both are `code` steps.
   6. Each edit of this plan and of a specification document goes through the modification gate of the user.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E32.1 Layer-3 settings of B | instance_b_new.md: 1, and test_definition_3_2.md: 3.2, introduction, for the order of the keys |
   | E32.2 Blocked vendor packages | instance_b_new.md: 2.1 |
   | E32.3 `RankInput.reference` | instance_b_new.md: 3 |
   | E32.4 Mantissa helper | instance_b_new.md: 4 |
   | E32.5 Same N and parallel layout in A and B | instance_b_new.md: 6.1-6.2 |
   | E32.6 The cases of B are the cases of A | instance_b_new.md: 6.3 |
   | E32.7 Components that the weight cast converts | instance_b_new.md: 5 |

7. **Pass criteria.**
   1. Each row of the table of item: 6 has a location, and the text at that location answers each question of the
      entity.
   2. Q34.1, Q34.2 and Q35.1 have their answers in step_34.md: 5 and step_35.md: 5.
   3. The step contains no code change.
