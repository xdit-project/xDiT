# Stage 2: path to milestone M2 (instance B)

Master index: [plan.md](../plan.md). This file holds Steps 32-41. The stage adds the work of B to the rank program:
the layer-3 settings of B, `InstanceB` with its process setup, its weight cast, its RL80 and RL120 hooks and its cast
of the inputs of A, and the shared reader of the rank logs. The stage ends with milestone M2: B runs on Wan2.2 after a
complete run of A, with torchrun started directly. The stage does not implement the IB80 support checks (Step 43),
the handling of FD30.5 and the warnings of FD30.4 (Step 44), the dtype audit of IB30 (Step 45), and the launcher
(Stage 4). A citation of the form "[spec_update.md](../../spec_update.md) (`instance_b.md`: 11)" names item 11 of the
section `instance_b.md` of that file. Inside parentheses, the citation has no parentheses of its own.

## Step 32: Specification gate: contract of B

1. **Type and goal.** `gate`. The step makes the contract of B complete in the specification before Steps 33-35 and
   the later steps that use it. It contains no coding.
2. **Prerequisites.**
   1. Step 04. Its facts (B on Wan2.2 with blocked vendor packages and fp32 weights) feed E32.2 and E32.7.
   2. The step depends on no code step, so it can run before the code steps of Stage 1
      ([plan.md](../plan.md) section 3.3.6).
   3. E13.6 (`RankInput` JSON form, Step 13), E17.5 and E17.6 (rebuild of containers, Step 17), E23.1 (load dtype
      of B, Step 23) and Q08.1 (key order of layer 2, Step 01) belong to their own gate steps. This step refers to
      them and does not ask them again.
3. **Shared entities.**
   1. **E32.1: layer-3 settings of B.**
      1. Fixed by the sources:
         1. Layer 3 applies in B only, after the merged xDiT settings and the forced settings of layer 2
            ([test_definition.md](../test_definition.md) section 3.2.3).
         2. `attention_backend` is the self-attention backend of B. `cross_attention_backend` is the cross-attention
            backend of B if the user set it. Otherwise layer 3 removes the key `cross_attention_backend` from `args`,
            also when the entry sets it for A (IB80; [test_definition.md](../test_definition.md) sections 3.2.3,
            4.2 and 4.3; [spec_update.md](../../spec_update.md) `instance_b.md`: 1).
         3. Layer 3 resets `solattn_beta`, `solattn_beta_schedule`, `solattn_tilt_rank`, `sparseattn_block_size`,
            `mha_v4_kv_splits`, `use_sparseattn_head_balance`, `use_spargeattn_head_balance`, `attention_a2a`,
            `attention_a2a_hadamard`, `attention_a2a_output`, `ulysses_a2a` and `ulysses_sdma_*` (IB10.5;
            [spec_update.md](../../spec_update.md) `instance_b.md`: 11, User's decision).
         4. `gemm_quantization` is `none` in B (IB10.2; [spec_update.md](../../spec_update.md) `instance_b.md`: 9,
            11; `harness_tests.md (new file)`: 19).
         5. "No compile" of IB10.5 comes from layer 2, which sets `use_torch_compile` to `False`
            ([test_definition.md](../test_definition.md) section 3.2.2).
         6. `expected_flags` holds the flags of only the settings that layers 2 and 3 set, made with the flag
            builder, so its first two items are `--model` and the model. `expected_fields` holds the names of the
            settings that layers 2 and 3 set or remove, as the parser of the xDiT runner names them (the `dest` of
            the option). A setting that a layer removes gives the default of the parser in both parses
            ([instance_a.md](../instance_a.md) sections 2.2.3 and 3.4.3; [test_definition.md](../test_definition.md)
            section 3.2.4).
      2. Undefined:
         1. For each option of item 1.3: does layer 3 remove the key, or set a value, and which value?
         2. Which option names does `ulysses_sdma_*` stand for? A search of
            [args.py](../../../../xfuser/config/args.py) finds `ulysses_sdma_head_groups`,
            `ulysses_sdma_group_streams` and `ulysses_sdma_overlap_qkv`. The gate session reads the parser again
            and confirms the list.
         3. IB10.2 (quantization off): which keys does layer 3 set or remove besides `gemm_quantization`? The parser
            has, for example, `gemm_config`, `use_fp8_gemms`, `use_fp4_gemms`, `use_int8_gemms`,
            `use_fp8_text_encoder`, `fp8_precision_override_prefix_patterns` and
            `fp8_precision_override_suffix_patterns`. [spec_update.md](../../spec_update.md) (`instance_b.md`: 9)
            says that B keeps `gemm_config` and the advanced precision targets while `gemm_quantization` is `none`.
            It does not say what layer 3 does with them.
         4. IB10.3 (dense attention): which keys does layer 3 set or remove besides the two backend keys?
         5. IB10.5: which keys give "no step cache" (the parser has `cache_method`, `cache_config`, `use_teacache`,
            `use_fbcache`), "no FP8 communication" (`use_fp8_comms`, `fp8_comms_scale`,
            `fp8_comms_safety_factor`) and "no hybrid schedules" (`use_hybrid_attn_schedule`,
            `use_hybrid_gemm_schedule` and their options)? Step caching and hybrid schedules already make an
            instance UNSUPPORTED in the pre-build check (TD200; [instance_a.md](../instance_a.md) section 3.4.1.2).
         6. Does layer 3 change `vae_dtype`, `memory_efficient_replicated_load`
            ([index.md](../index.md) section 2.2.3.6) or `memory_efficient_sharding` (IB10.2, IB20)?
         7. The `dest` name of each setting of layer 3 for `expected_fields`.
         8. The form in which the layer-3 builder gets the parameters of B. `harness.Reference` exists only from
            Step 63 on, and Steps 40 and 41 use the builder before that step. The interface of the builder must
            stay the same when `harness.Reference` exists (Step 63) and the configuration fixture uses the builder
            (Step 76). Step 08 keeps the interface of its layer code so that Step 33 adds layer 3 without a change
            for the callers that use A.
         9. The order of the keys of `args` after layer 3: does a key that layer 3 sets keep the position of a key
            that `args` already has, or does it go to the end? The order of `args` is the order of the flags, and
            argparse keeps the last of two spellings of one flag
            ([test_definition.md](../test_definition.md) section 3.1.3.4). Q08.1 (Step 01) asks the same for
            layer 2. The two answers must agree.
      3. Candidate owning file (candidate; the user decides): `instance_b.md` (document map,
         [index.md](../index.md) section 6.5).
      4. Used by: Steps 33, 40, 49, 76.
      5. User decisions: the reset list of item 1.3
         ([spec_update.md](../../spec_update.md) `instance_b.md`: 11).
   2. **E32.2: blocked vendor packages.**
      1. Fixed by the sources:
         1. B blocks the vendor packages (IB10.4) in `process_setup()`, the first step of phase=initialization
            ([instance_a.md](../instance_a.md) sections 2.4.1 and 3.1).
         2. The rank program imports no torch and no xfuser before `process_setup()`. `process_setup()` of B
            imports torch itself, after it blocks the packages. Reason: `import torch` loads the entry points of
            the group `torch.backends`, so torch can import other packages
            ([instance_a.md](../instance_a.md) sections 2.3.3 and 2.3.3.1).
         3. An attention backend that needs a blocked vendor package makes B UNSUPPORTED (IB80).
            [spec_update.md](../../spec_update.md) (`instance_b.md`: 16) names `aiter` as a blocked vendor
            package.
      2. Undefined:
         1. The complete list of the blocked package names. No source of classes 1-3 gives it. The list in
            `instance_b.md` is a non-binding hint.
         2. The mechanism of the block and its required effect on `import <name>`, on `import <name>.<submodule>`
            and on `importlib.util.find_spec()`. No source of classes 1-3 names a mechanism.
         3. Which packages must stay importable for xDiT.
         4. What `process_setup()` does when a package of the list is in `sys.modules` before the call.
         5. The one place of the list, so that the IB80 checks (Step 43, E42.5) use the same list.
         6. What the facts of Step 04 show for the list and the mechanism on Wan2.2.
      3. Candidate owning file (candidate; the user decides): `instance_b.md`.
      4. Used by: Steps 34, 43, 49. The entity E42.5 (Step 42) builds on this entity.
      5. User decisions: none in the sources.
   3. **E32.3: `RankInput.reference`.**
      1. Fixed by the sources:
         1. The field is `dict[str, object] | None`. It exists in B only and holds only the parameters of B that
            the rank uses. They include the reference dtype. `InstanceB.__init__()` validates its inner fields
            ([instance_a.md](../instance_a.md) section 2.2.3;
            [spec_update.md](../../spec_update.md) `instance_b.md`: 11).
         2. The configuration fixture makes the field ([instance_a.md](../instance_a.md) section 2.2.1;
            [spec_update.md](../../spec_update.md) `pytest_integration.md`: 8).
         3. The reference dtype is one of the strings `"float32"`, `"bfloat16"` and `"float16"`
            ([test_definition.md](../test_definition.md) section 4.1).
         4. `RankInput` checks only that the field is a `dict` in B and `None` in A
            ([instance_a.md](../instance_a.md) section 2.2.4). The JSON form of the rank input is E13.6, and
            Step 14 needs only E13.6.
      2. Undefined:
         1. The key names and the value types of the inner fields.
         2. The rules of the validation: required keys, unknown keys, values.
         3. Which function makes the `dict` from the parameters of B, and in which module. Steps 40 and 41 need
            it before the configuration fixture (Step 76) exists.
         4. Where the set of the permitted dtype names lives, so that the check during collection (Step 63) and
            `InstanceB.__init__()` (Step 34) do not keep two copies.
      3. Candidate owning file (candidate; the user decides): `instance_b.md`.
      4. Used by: Steps 33, 34, 35, 39, 40, 49, 63, 76.
      5. User decisions: none in the sources.
   4. **E32.4: mantissa helper (IB18).**
      1. Fixed by the sources:
         1. B casts data to the reference dtype if the data dtype has fewer mantissa bits than the reference
            dtype. It never casts boolean and integer dtypes (IB18).
         2. Data with more precision than the reference dtype stays unchanged (IB20).
         3. The rule exists once in the code: the alignment check needs no second copy of it
            ([instance_a.md](../instance_a.md) section 7.5.2.2).
         4. `torch.complex64` and `torch.complex128` are permitted input dtypes. `torch.complex32` is not, because
            IB18 defines no complex promotion target ([instance_a.md](../instance_a.md) section 5.3.3).
      2. Undefined:
         1. The module of the helper and its signature. Steps 35, 39 and 45 use it.
         2. The result for `torch.complex64` and `torch.complex128`. Note for the gate session: the parts of
            `torch.complex64` are `float32` values, and no reference dtype of
            [test_definition.md](../test_definition.md) section 4.1 has more mantissa bits than `float32`.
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
         ([spec_update.md](../../spec_update.md) `instance_b.md`: 19.6).
   5. **E32.5: same N and parallel layout in A and B.**
      1. Fixed by the sources:
         1. B uses the same configuration, the same world size and the same parallel layout as A, with the
            changes of IB10.1-IB10.6 (IB10). N is the same for A and B (HL120).
         2. `InstanceB.after_run_shared()` relies on it: the rank log of rank r of A exists for each rank r of B
            ([instance_a.md](../instance_a.md) section 6.4.1.2).
      2. Undefined:
         1. Answered by the sources: layer 3 changes no setting that changes N or the parallel layout
            (`num_gpus`, an `args` key `nproc_per_node`, the parallel degrees), because B has the configuration, the
            world size and the parallel layout of A with only the changes of IB10.1-IB10.6 (IB10). Step 33 holds
            this invariant and its test.
         2. Where is the equality of N checked: in the launcher of B, as
            [spec_update.md](../../spec_update.md) (`processes.md`: 19) recommends ("Ask the user"), in the
            configuration fixture, or nowhere?
         3. Who gives the equality in Steps 40 and 41, which run without a launcher?
      3. Candidate owning file (candidate; the user decides): `processes.md` for items 2.2 and 2.3.
      4. Used by: Steps 40, 41, 55, 76.
      5. User decisions: none. [spec_update.md](../../spec_update.md) (`processes.md`: 19) is a
         recommendation.
   6. **E32.6: the cases of B are the cases of A.**
      1. Fixed by the sources: the fixture runs B for the same test cases that A used (TD115). B gets the same
         list of component paths as A (IB10.6). `cases` holds the case identifiers of the selected cases in the
         order of `components` ([instance_a.md](../instance_a.md) section 2.2.3).
      2. Undefined:
         1. Which code gives the same list to A and B, and does any code check that the two lists are equal?
         2. Who gives the equality in Steps 40 and 41, which run without the configuration fixture?
      3. Candidate owning file (candidate; the user decides): `pytest_integration.md`.
      4. Used by: Steps 40, 41, 49, 76.
      5. User decisions: none in the sources.
   7. **E32.7: the components that the weight cast of IB20 converts.**
      1. Fixed by the sources:
         1. B converts all components at once (IB20). `after_load(runner)` does it at the end of phase=loading,
            after the check of the rank numbers and after `device.configure_mode()`
            ([instance_a.md](../instance_a.md) sections 2.4.1 and 4.4).
         2. The contract of the runner gives `runner.model`, the runner model object
            ([instance_a.md](../instance_a.md) section 2.2.6.1.2; [index.md](../index.md) section 3.1.1).
      2. Undefined:
         1. How does `after_load()` find all components from `runner`: which attributes of the runner model object,
            and which kinds of objects (`nn.Module` objects, pipelines, tensors that are not parameters or buffers)?
         2. How does it treat a module or a parameter that several components share?
         3. What must a fake runner hold so that the rule finds its components (Steps 40, 47, 49)? Q22.1
            (Step 17) gives the components of the fake runner of Step 22. This item asks only what the rule of IB20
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
         that component. What does B do? Evidence: [spec_update.md](../../spec_update.md) (`instance_b.md`: 15)
         states this as an open question for the user. An answer that needs an xDiT change goes to Step 51
         (HL90). An answer that accepts the effect is a limitation for Step 84.
      2. **Q34.2.** Which exception type does `InstanceB.__init__()` raise for a `reference` that breaks the rules
         of E32.3? Evidence: [instance_a.md](../instance_a.md) section 2.2.3 says only that the method validates
         the inner fields. E23.3 defines where the rank builds the object and how the rank reports the failure.
   3. Step 35:
      1. **Q35.1.** The mechanism of the cast of a parameter and of a buffer: does the cast keep the `Parameter`
         object and the module objects (a change in place), or can it replace them? Evidence: IB20 and
         [instance_a.md](../instance_a.md) section 2.4.1 give only the result ("Casts the model"). The only
         mechanism text is in the outdated `instance_b.md`, which is a non-binding hint.
5. **Procedure** ([plan.md](../plan.md) section 3.3.4).
   1. The gate session checks each entity of item 3 against the sources and against the facts of Step 04.
   2. It shows the user the exact list of what is missing for each entity, and stops.
   3. The user has the specification updated in a specification session. A step is blocked only by the entities
      and the questions that it uses: it waits until the table of item 6 has the location of each such entity, and
      until the step has the answer to each such question ([plan.md](../plan.md) section 3.3.5).
   4. When an entity is defined, the gate session records the file and the section of its definition in the
      table of item 6. That location is authoritative for the later steps, also when the file is otherwise an
      outdated hint.
   5. The gate session asks the user each question of item 4 and writes each answer into the step that uses it:
      into item 5 of Step 34 or of Step 35, which are `code` steps.
   6. Each edit of this plan and of a specification document goes through the modification gate of the user.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E32.1 | |
   | E32.2 | |
   | E32.3 | |
   | E32.4 | |
   | E32.5 | |
   | E32.6 | |
   | E32.7 | |

7. **Pass criteria.**
   1. Each row of the table of item 6 has a location, and the text at that location answers each question of the
      entity.
   2. Q34.1, Q34.2 and Q35.1 have their answers in item 5 of Steps 34 and 35.
   3. The step contains no code change.

## Step 33: Layer-3 forced settings of B (pytest side)

1. **Type and goal.** `code`. The settings module gets the builder of the xDiT settings of B (layer 3), the
   `expected_flags` and `expected_fields` of B, and the builder of the field `reference` of the rank input.
2. **Prerequisites.** Steps 05 and 08. Gate: Step 32 (E32.1, E32.3). Step 01 for E01.1 and E01.2 (the packaging
   and the location of the tests).
3. **Target files.**
   1. The settings module of Step 08, `xDiT/tests/component/harness/settings.py` (suggested).
   2. `<harness tests>/test_settings_b.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IB10, IB70, IB80, HL120, HL160).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 1.8, 3.1.6, 3.2 and 4;
      [instance_a.md](../instance_a.md) sections 2.2.1, 2.2.3 and 3.4.3; [index.md](../index.md) section 2.2.3.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 1, 9, 11; `pytest_integration.md`:
      8; `harness_tests.md (new file)`: 19).
   4. Gate locations: E32.1, E32.3 (Step 32.6); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. The builder applies layer 3 to the output of layer 2 (Step 08), in B only
      ([test_definition.md](../test_definition.md) section 3.2.3). It does not change its input. Reason: the caller
      uses the same result of layer 2 for A. The order of the
      keys of `args` in the result follows the location of E32.1 (E32.1.2.9).
   2. `attention_backend` is the self-attention backend of B. `cross_attention_backend` is the cross-attention
      backend of B if it is set. If it is `None`, the builder removes the key `cross_attention_backend` from
      `args`, also when the entry sets it (IB80; [test_definition.md](../test_definition.md) sections 3.2.3 and
      4.3.2).
   3. The builder resets the options of E32.1.1.3 (IB10.5;
      [spec_update.md](../../spec_update.md) `instance_b.md`: 11) and sets `gemm_quantization` to `none`
      (IB10.2; [spec_update.md](../../spec_update.md) `instance_b.md`: 9, 11). For each option, the location of
      E32.1 says whether the builder removes the key or sets a value.
   4. The builder applies each other setting that the location of E32.1 lists for IB10.2 (quantization off),
      IB10.3 (dense attention) and IB10.5 (no step cache, no FP8 communication, no hybrid schedules). It applies no
      setting that this location does not list.
   5. Invariant: layer 3 changes no key outside the list of E32.1. Thus `num_gpus`, an `args` key
      `nproc_per_node` and the parallel degrees stay as in A (IB10, HL120).
   6. The builder does not change the spelling of a key. An `args` key with `-` in place of `_`, for example
      `cross-attention-backend`, stays in the settings. The check of the rank after the parse finds it
      ([test_definition.md](../test_definition.md) section 3.2.4; Step 43).
   7. `expected_flags` of B holds the flags of only the settings that layers 2 and 3 set, made with the flag
      builder of Step 05, so its first two items are `--model` and the model. `expected_fields` of B holds the
      `dest` names of the settings that layers 2 and 3 set or remove
      ([instance_a.md](../instance_a.md) section 2.2.3). A setting that layer 3 removes has a name in
      `expected_fields` and no flag in `expected_flags` ([instance_a.md](../instance_a.md) section 3.4.3.1.2).
   8. The builder of `reference` makes the `dict` that the location of E32.3 defines, at the place that this
      location defines. The values are strict-JSON values, because the field goes into the rank input (HL160;
      [instance_a.md](../instance_a.md) section 2.2.2).
   9. The interface of both builders takes the parameters of B in the form that the location of E32.1 defines
      (E32.1.2.8). The step does not use `harness.Reference`, which Step 63 implements. The step adds
      layer 3 to the layer code of Step 08 without a change for the callers that use A.
   10. The module imports no torch and no xfuser at module level. Reason: the decorator uses the settings module
       during collection, and the collection does not import the xDiT runtime
       ([test_definition.md](../test_definition.md) section 1.8).
   11. The step does not implement: the check of the expected settings in the rank (Step 43), the checks of the
       parameters of B during collection (Step 63), and the use of the builders in the configuration fixture
       (Step 76).
7. **Estimated production code lines.** About 70 (the table of the settings of layer 3 and the builder: about 45;
   `expected_flags` and `expected_fields`: about 10; the builder of `reference`: about 15).
8. **Required tests.**
   1. Each setting of the location of E32.1: set to its value, or removed. The test data use the settings of the
      two entries of [index.md](../index.md) section 2.2.3 (`attention_backend`, `cross_attention_backend`,
      `gemm_quantization`, `memory_efficient_replicated_load`). The order of the keys of `args` is the order that
      the location of E32.1 defines.
   2. `cross_attention_backend`: removed for `None` when the entry sets it; set for a name.
   3. An `args` key `cross-attention-backend` stays in the settings, and `expected_fields` has
      `cross_attention_backend`.
   4. `expected_flags`: the first two items are `--model` and the model; it has the settings that layers 2 and 3
      set and no other flag; a removed setting has no flag. `expected_fields` has each setting that layers 2 and 3
      set or remove.
   5. Invariant of item 6.5: `num_gpus`, `nproc_per_node` and each key outside the list of E32.1 are equal before
      and after layer 3.
   6. The input of the builder is equal to a deep copy of it that the test makes before the call.
   7. `reference`: the content that the location of E32.3 defines, and `json.dumps(reference, allow_nan=False)`
      passes.
   8. In a separate interpreter, an import of the settings module puts no `torch` and no `xfuser` module into
      `sys.modules`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_settings_b.py`, with the packaging of Step 01.
   2. Checklist:
      1. Each setting of the code has a row in the location of E32.1, and each row has code and a test.
      2. No citation of an outdated file as the authority of a setting.
      3. The builders do not import `harness.Reference`.
      4. No module-level import of torch or xfuser.
      5. The tests of Step 08 pass without a change.

## Step 34: `InstanceB` process setup (rank side)

1. **Type and goal.** `code`. The step creates `harness/instance_b.py` with `InstanceB(ExtensionPoints)`, its
   `__init__()` and its `process_setup()`.
2. **Prerequisites.** Steps 14, 24 and 28. Gate: Step 32 (E32.2, E32.3; Q34.1, Q34.2). Step 23 for E23.3. Step
   17 for E17.8 (test 8.4 starts a rank as the tests of Step 28 do). Step 01 for E01.1 and E01.2 (the packaging and
   the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a.md](../instance_a.md) section 2.3;
      [test_definition.md](../test_definition.md) section 1.3).
   2. `xDiT/tests/component/harness/instance_rank.py` (mandated: [instance_a.md](../instance_a.md) section 2.3),
      only for the object of B of item 6.5.
   3. `<harness tests>/test_instance_b_setup.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IB10.1, IB10.4, HL40).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.2.3, 2.3, 2.3.3, 2.4.1, 2.4.2, 2.6.1.4
      and 3.1.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 11, 13, 13.1, 15;
      `harness_tests.md (new file)`: 17).
   4. Gate locations: E32.2, E32.3 (Step 32.6); E23.3 (Step 23); E17.8 (Step 17); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q34.1: not answered (asked in Step 32).
   2. Q34.2: not answered (asked in Step 32).
6. **Scope and key invariants.**
   1. `harness/instance_b.py` holds `InstanceB(ExtensionPoints)`. The module imports no torch and no xfuser at
      module level, and the modules that it imports at module level do not import them
      ([instance_a.md](../instance_a.md) sections 2.3 and 2.3.3;
      [spec_update.md](../../spec_update.md) `instance_b.md`: 13).
   2. `InstanceB.__init__(rank_input)` calls `ExtensionPoints.__init__()`, which stores `self._rank_input`
      ([instance_a.md](../instance_a.md) section 2.4.1). Then it validates the inner fields of
      `rank_input.reference` with the rules of the location of E32.3
      ([instance_a.md](../instance_a.md) section 2.2.3). Q34.2 gives the exception.
   3. `process_setup()` is the first step of phase=initialization
      ([instance_a.md](../instance_a.md) sections 2.4.1 and 3.1). It does these steps in this order:
      1. It blocks the vendor packages (IB10.4), with the list and the mechanism of the location of E32.2.
      2. It imports torch. No import of torch comes before step 1
         ([instance_a.md](../instance_a.md) section 2.3.3).
      3. If the reference dtype is fp32, it sets `torch.backends.cuda.matmul.allow_tf32 = False`,
         `torch.backends.cudnn.allow_tf32 = False` and `torch.set_float32_matmul_precision("highest")` (IB10.1).
         For another reference dtype, it sets none of the three (IB10.1 gives them for fp32 only).
      4. It does what the answer to Q34.1 requires.
   4. An exception of `process_setup()` ends the rank ([instance_a.md](../instance_a.md) section 2.4.2).
   5. `instance_rank.py` makes `InstanceB(rank_input)` in B
      ([instance_a.md](../instance_a.md) section 2.4.1). Step 28 makes only the object of A. This step adds the
      object of B to `instance_rank.py`, at the place, with the form of the import of `harness.instance_b` and with
      the handling of an exception of `InstanceB.__init__()` that the location of E23.3 gives.
   6. The step does not implement: `pre_build_support_reasons()` and `support_reasons()` (IB80, Step 43; until
      then they return `[]` as in the base class), `after_load()` (Step 35), `model_execution_context()` and
      `pause_audit()` (Step 45), `after_run_shared()`, `lists_of_a()` and `dumped_call_settled()` (Step 38), and
      `cast_inputs_of_a()` (Step 39).
7. **Estimated production code lines.** About 60 (`InstanceB.__init__()` with the validation: about 25;
   `process_setup()`: about 25; the object of B in `instance_rank.py`: about 10).
8. **Required tests.**
   1. In a separate interpreter: after `import harness.instance_b`, `sys.modules` has no `torch` and no `xfuser`
      module and none of their submodules ([instance_a.md](../instance_a.md) section 2.3.3). The same check for
      `import harness.instance_rank` still passes.
   2. `InstanceB.__init__()`: a valid `reference` for each reference dtype of
      [test_definition.md](../test_definition.md) section 4.1, and each invalid `reference` that the rules of the
      location of E32.3 name.
   3. `process_setup()`, each case in its own subprocess:
      1. `sys.modules` has no `torch` before the call and has it after the call.
      2. After the call, an import of each blocked package has the effect that the location of E32.2 defines,
         and a package outside the list is importable.
      3. For the reference dtype `"float32"`, the three settings of item 6.3.3 have their values after the call.
         For `"bfloat16"` and `"float16"`, the three settings have the values that torch has without the call.
   4. A rank input of B makes an `InstanceB` object in `instance_rank.py`, and a rank input of A makes an
      `ExtensionPoints` object. A rank input of B with an invalid `reference` ends the rank as the location of E23.3
      says.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_instance_b_setup.py`, with the packaging of Step 01.
   2. Checklist:
      1. The block comes before the first import of torch.
      2. The list of the blocked packages exists in one place.
      3. No module-level import of torch, xfuser or pytest in `instance_b.py`.
      4. Q34.1 and Q34.2 have answers in item 5, and the code follows them.
      5. No IB80 code in this step.

## Step 35: `InstanceB` weight cast (IB20)

1. **Type and goal.** `code`. The step implements the mantissa helper of IB18 and `InstanceB.after_load()`, the
   cast of the weights of the model to the reference dtype (IB20).
2. **Prerequisites.** Step 34. Gates: Step 32 (E32.3, E32.4, E32.7; Q35.1) and Step 23 (E23.1). Step 01 for E01.1
   and E01.2 (the packaging and the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. The module of the mantissa helper, if the location of E32.4 names another module (suggested).
   3. `<harness tests>/test_instance_b_weight_cast.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IB18, IB20, HL40).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.4.1, 2.4.2, 2.6.1.4, 4.3 and 4.4;
      [test_definition.md](../test_definition.md) section 4.1.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 5, 13.3, 14).
   4. Gate locations: E32.3, E32.4, E32.7 (Step 32.6); E23.1 (Step 23); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q35.1: not answered (asked in Step 32).
6. **Scope and key invariants.**
   1. The mantissa helper says if B casts data of a dtype to the reference dtype: yes, if the dtype has fewer
      mantissa bits than the reference dtype; never for boolean and integer dtypes (IB18). The location of E32.4
      gives its module, its signature and its results for the other dtypes. The rule exists once in the code;
      Steps 39 and 45 use this helper.
   2. `after_load(runner)` runs at the end of phase=loading, after the check of the rank numbers and after
      `device.configure_mode()` ([instance_a.md](../instance_a.md) sections 2.4.1 and 4.4). The rank is inside
      `torch.inference_mode()` at that time ([instance_a.md](../instance_a.md) section 2.6.1.4).
   3. `after_load()` converts all components in this one call (IB20). It finds them with the rule of the location
      of E32.7. The reference dtype comes from `reference` of the rank input (location of E32.3).
   4. For each tensor that the rule of E32.7 gives, `after_load()` casts the tensor to the reference dtype if the
      helper says yes. Each other tensor keeps its dtype. Example of IB20: with the reference dtype bf16, fp32 data
      stays unchanged. The answer to Q35.1 gives the mechanism.
   5. IB20 requires a load in bf16, or in the dtype of A if that dtype is more precise, and no load of a
      checkpoint in the reference dtype, unless this dtype is the one that A uses. B loads the model with the code
      of A, so the weights load in the dtypes that the runner model uses
      ([spec_update.md](../../spec_update.md) `instance_b.md`: 14). The location of E23.1 says if the load needs
      an extension point:
      1. if it adds a load extension point, this step implements the method of `InstanceB` for it, as the
         location says (Step 24 has the method of the base class, and Step 28 has the call);
      2. otherwise this step changes nothing in the load.
   6. An exception of `after_load()` ends the rank ([instance_a.md](../instance_a.md) section 2.4.2).
   7. `instance_b.py` still imports no torch at module level. `after_load()` imports torch inside the function.
   8. The step does not implement the dtype audit of IB30 (`model_execution_context()`, `pause_audit()`): Step 45.
7. **Estimated production code lines.** About 65 (helper: about 20; discovery and cast: about 45). The answers to
   E32.7 and Q35.1 can change the second number. The method of a load extension point (item 6.5.1) is not in
   this number.
8. **Required tests.**
   1. The helper: each reference dtype of [test_definition.md](../test_definition.md) section 4.1 with the data
      dtypes `float64`, `float32`, `float16`, `bfloat16`, `int64` and `bool`, and with the dtypes that the location
      of E32.4 names (complex dtypes, other floating-point dtypes). The expected values are literal values of a
      table in the test, taken from IB18 and from the location of E32.4.
   2. `after_load()` inside `torch.inference_mode()`, on a runner object that follows the rule of E32.7:
      1. reference dtype fp32: bf16 and fp16 parameters and buffers get fp32; fp32 and fp64 tensors, integer
         tensors and boolean tensors keep their dtypes and values;
      2. reference dtype bf16: fp32 parameters keep their dtype (IB20);
      3. the values after the cast are the values of `tensor.to(reference_dtype)` of the tensor before the cast;
      4. a module or a parameter that two components share: the result that the location of E32.7 defines;
      5. each component that the rule of E32.7 finds is converted after one call.
   3. The property that the answer to Q35.1 defines (object identity of the parameters and of the modules after
      the cast).
   4. Only if the location of E23.1 adds a load extension point: the method of `InstanceB` has the behavior that
      the location defines.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_instance_b_weight_cast.py`, with the packaging of Step 01.
   2. Checklist:
      1. One implementation of the mantissa rule, at the place of the location of E32.4.
      2. The discovery follows the location of E32.7 and no other rule.
      3. Q35.1 has an answer in item 5, and the code follows it.
      4. No audit code. No change of the load, unless the location of E23.1 adds a load extension point; then
         the method of `InstanceB` agrees with that location.
      5. No module-level import of torch or xfuser in `instance_b.py`.

## Step 36: Specification gate: contract of the rank-log reader

1. **Type and goal.** `gate`. The step makes the contract of the shared reader of the rank logs, of the append
   helper and of the record model complete in the specification before Step 37 and before the steps that use them.
   It contains no coding.
2. **Prerequisites.**
   1. Step 13 is passed. Its entities E13.1-E13.5 define the format of a record, which this contract reads and
      appends.
   2. The step depends on no code step, so it can run before the code steps of Stage 1
      ([plan.md](../plan.md) section 3.3.6).
3. **Shared entities.**
   1. **E36.1: API of the reader.**
      1. Fixed by the sources:
         1. One reader of the rank logs serves the launcher, the pytest part and `InstanceB`. Its module imports
            no torch at module level, because `harness/instance_b.py` uses it
            ([spec_update.md](../../spec_update.md) `files.md`: 16;
            [instance_a.md](../instance_a.md) sections 2.3 and 2.3.3).
         2. A record is one line of strict JSON that ends with `\n`, in a file with the encoding `utf-8`
            ([instance_a.md](../instance_a.md) sections 2.5.1 and 2.5.2).
         3. `InstanceB` reads a record with `record.get("status")` and `record["call"]`
            ([instance_a.md](../instance_a.md) section 6.4.1.1).
         4. The launcher reads the rank logs periodically while the instance runs (TD110), and it reads all rank
            logs after the instance ends (TD120). It does not read a line without `\n` as a record
            ([spec_update.md](../../spec_update.md) `processes.md`: 15).
         5. Each caller takes the set of the ranks from N and never from the files that exist (HL120, RL10).
      2. Undefined:
         1. The names, the signatures and the result types of the read of a whole file and of the offset-based
            tail: the type of a record (the reads of item 1.3 fit a `dict`), the unit of the offset (candidate:
            the count of the bytes of the complete lines that the tail consumed), and what the tail returns for a
            file that is shorter than the offset. The tail must serve the launcher (Step 56) without a decoder of
            its own.
         2. The validation of each record at the read: the root is a JSON object; the field of E13.1 exists and
            has the format of RL10. E13.5 gives the strict decoding (the literals `NaN`, `Infinity` and
            `-Infinity`, and a key that an object has two times).
         3. The exception types for an I/O error and for a corrupt record.
         4. The module or the modules of the reader, the tail, the append helper and the record model.
      3. Candidate owning file (candidate; the user decides): `files.md` (document map,
         [index.md](../index.md) section 6.10).
      4. Used by: Steps 37, 38, 56, 57, 66.
      5. User decisions: none in the sources.
   2. **E36.2: truncated-line rule.**
      1. Fixed by the sources:
         1. After a kill, the last line of a rank log can have no `\n`. The launcher starts its own records on
            a line of their own. The line of the rank then ends with `\n`, but it is not a valid record
            ([spec_update.md](../../spec_update.md) `processes.md`: 15; `files.md`: 16).
         2. The launcher, the pytest part and `InstanceB.after_run_shared()` skip that line. They still raise
            for an I/O error and for an unexpected corrupt record
            ([spec_update.md](../../spec_update.md) `files.md`: 16;
            [instance_a.md](../instance_a.md) section 6.4.1.2). E36.3 gives the rule for a file that does not
            exist.
      2. Undefined:
         1. How does the reader tell the line that the launcher terminated from an unexpected corrupt record: by
            its position, by a marker that the launcher writes, or by another rule? The records of the launcher
            have no marker in the sources. A marker field is a change of the record format, which E13.1 (Step 13)
            owns.
         2. A fragment that is a complete JSON object without its `\n`: is it a record after the launcher
            terminated it?
         3. A read of a whole file whose last line has no `\n`, by the pytest part and by `InstanceB`: does the
            reader skip the line, or raise? The sources give the rule for the launcher only. Steps 40 and 41 run B
            on rank logs of A that no launcher processed.
         4. A file with more than one line that is not a valid record.
      3. Candidate owning file (candidate; the user decides): `files.md`.
      4. Used by: Steps 37, 38, 56, 57, 66. The entity E52.5 (Step 52) refers to this entity.
      5. User decisions: none in the sources.
   3. **E36.3: rule for a rank log that does not exist, for each caller.**
      1. Fixed by the sources:
         1. The pytest part: a rank log that does not exist is a log without records. If the log of rank 0 does
            not exist or has no `world_size` value, the instance has no records (HL120, PI60.2.2).
         2. `InstanceB.after_run_shared()`: the read raises, and the rank ends as a crash
            ([instance_a.md](../instance_a.md) section 6.4.1.2).
         3. The launcher while the instance runs: before the rank creates its log, the launcher uses the time of
            the start of the instance as the time of the last record (TD100.4). A file that does not exist is thus
            a normal state of the tail.
         4. The launcher after the instance ends: it creates the log of each rank 0 to N-1 that does not exist
            (RL10).
      2. Undefined:
         1. Where the rule of each caller lives: in a parameter of the reader, in separate functions, or in the
            caller, which then handles the exception of E36.1.2.3.
         2. [spec_update.md](../../spec_update.md) (`files.md`: 16) says that the reader raises on missing files
            also for the pytest part. HL120 says that such a log has no records. The requirements have the
            priority. The gate session reports this conflict, and the user decides the text of the specification.
      3. Candidate owning file (candidate; the user decides): `files.md`.
      4. Used by: Steps 37, 38, 56, 57, 66, 74, 76. The entity E62.6 (Step 62) builds on this entity.
      5. User decisions: none in the sources.
   4. **E36.4: append helper.**
      1. Fixed by the sources:
         1. The writer of the rank creates the file with the mode `"x"`
            ([instance_a.md](../instance_a.md) section 2.5.1), so it cannot append to a rank log that exists.
         2. The launcher appends `started=false world_size=<N>` to each rank log without a `started=true` record,
            and then the records of TD120 (RL10, TD120). The pytest part appends `case=<case_id> pass=true` to
            each rank log (PI30).
         3. Each record has the UTC timestamp of RL10. The rank and the launcher delete nothing from the file
            (RL10).
         4. The rank logs use strict JSON (HL160; [spec_update.md](../../spec_update.md) `files.md`: 14).
      2. Undefined:
         1. The name, the signature and the module of the helper.
         2. Do the appended records use the same encoder as the records of the rank (E13.1-E13.4: key names,
            booleans, `ensure_ascii`, the form of `warnings=`)?
         3. Does each append add `\n` after a last byte that is not `\n`, or only an append of the launcher?
         4. A rank log that does not exist: the launcher creates it (RL10). What does the append of PI30 do?
         5. Does the helper flush and close the file at each call, and does it call `os.fsync()`? The rule "no
            `os.fsync()`" of [instance_a.md](../instance_a.md) section 2.5.3 covers the writer of the rank.
         6. The helper has a precondition: no process of the instance writes the rank log at the time of the
            append. During the instance execution only the rank writes to its rank log, and after the instance
            ends the launcher owns the rank logs (RL10). The launcher side of this guarantee is E52.3 (Step 52),
            and only Step 57 depends on it. This entity does not ask it, and Steps 36 and 37 do not wait for
            E52.3. Open question of this entity: who gives this guarantee to the pytest part (Step 72)?
      3. Candidate owning file (candidate; the user decides): `files.md`.
      4. Used by: Steps 37, 57 and 72. No other step appends a record to a rank log after a rank ended
         ([plan.md](../plan.md) section 2.5). The entities E52.3 (Step 52) and E65.8 (Step 65) build on this entity.
      5. User decisions: none in the sources.
   5. **E36.5: record model.**
      1. Fixed by the sources:
         1. The class of a call comes from its last status in a rank log (HLS16): *open* for ABOUT_TO_START,
            PRE_FIDELITY and PRE_REPLAY; *settled* in A and in B for UNSUPPORTED, CALL_EXCEPTION,
            CASE_CALLS_MISMATCH, CRASHED and HANGED; *settled* in A only for FIDELITY_PASSED, FIDELITY_FAILED,
            FIDELITY_READ_FAILED and FIDELITY_EXCEPTION; *settled* in B only for CALL_A_NOT_FOUND,
            CALL_A_NOT_APPROPRIATE, REPLAY_READ_FAILED, REPLAY_CAST_FAILED, REPLAY_EXCEPTION, REPLAY_WRITE_FAILED
            and REPLAYED; *pending* for every other last status.
         2. The scope of a `status=` record comes from its fields: with `case=` and `call=` a call, with `case=`
            and without `call=` a case, without `case=` the instance (HLS30, HLS15).
         3. The rule for N of the pytest part: N of an instance is the `world_size` value in the log of rank 0 of
            that instance, also in a rerun (HL120). The launcher uses the N that it gave to torchrun (RL10).
         4. The code is modular, so that no rule exists two times ([index.md](../index.md) section 2.1.6).
         5. The deadline of a call runs from the record of its starting status (ABOUT_TO_START, PRE_FIDELITY or
            PRE_REPLAY) to the record of its ending status (TD100.3). The launcher (Step 56) thus needs the
            timestamp of the record that opened each open call, and it has no decoder of its own.
      2. Undefined:
         1. The content of the status table: only the HLS16 class of each call status for A and for B, or also
            the columns of HLS17 that Step 66 validates (scope, writer, permitted previous statuses)?
         2. The name and the fields of the result of the fold of one rank log. Item 6.6 of Step 37 lists the
            data that the requirements make the consumers read, with the timestamps of the status records of a
            call (item 1.5). Does the fold accept records in increments? Step 56 polls with the tail and must not
            keep a second state of the fold, and a fold of the whole file at each poll reads each record again.
         3. The key of a call in the fold: the value of `call=`, or the pair of `case=` and `call=`.
         4. What does the fold do with a record that breaks HLS30, or with a status that the table does not have:
            does it raise, or keep the record for the validation of Step 66? The launcher (Step 57) folds logs of
            an instance that crashed.
         5. The rule for N when the log of rank 0 has more than one `world_size` value, or a value that is not a
            positive `int`.
      3. Candidate owning file (candidate; the user decides): `statuses.md` for the status table of item 2.1
         (document map, [index.md](../index.md) section 6.7), `files.md` for the fold and the rule for N of items
         2.2-2.5.
      4. Used by: Steps 37, 56, 57, 66, 74, 76. The entities E62.6 (Step 62) and E65.7 (Step 65) build on this entity.
      5. User decisions: none in the sources.
4. **Single-step questions.**
   1. Step 37: none. All open points of Step 37 are in E36.1-E36.5.
   2. Step 38:
      1. **Q38.1.** What does `dumped_call_settled()` do when the deletion of a file fails, for a file that does not
         exist and for another `OSError`? Evidence: [spec_update.md](../../spec_update.md) (`instance_b.md`: 13.5)
         says "Decide what a failed deletion does". RL120 gives no rule. An exception of an extension point ends
         the rank ([instance_a.md](../instance_a.md) section 2.4.2), and the launcher deletes the files that
         remain after B ends (TD150).
      2. **Q38.2.** Which exception type does `after_run_shared()` raise for a DUMPED record whose `call` or `case` is
         not a `str`? Does it raise `ValueError` for two DUMPED records with the same call identifier? Evidence:
         [instance_a.md](../instance_a.md) section 6.4.1.1 says only "validates". Answered by the sources for
         `calls_not_found()` only: that function validates the same list for unique call identifiers with
         `ValueError` ([instance_a.md](../instance_a.md) section 6.4.2.2;
         [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 10). The question asks only the
         types of `after_run_shared()`.
   3. Step 39:
      1. **Q39.1.** A container of the inputs that holds no tensor of the cast: is it the same object in the result,
         or a copy? Evidence: the contract of [instance_a.md](../instance_a.md) section 2.4.1 gives the rule for
         tensors only.
      2. **Q39.2.** [spec_update.md](../../spec_update.md) (`instance_b.md`: 19.2) gives the algorithm of the cast
         (one cast of each whole storage, then `Tensor.set_()` for each view) as a recommendation, without the mark
         of a user decision. Is it the algorithm of version 1? Does the cast find the distinct storages by
         `storage._cdata`, as [instance_a.md](../instance_a.md) section 5.3.4.1 does for the save? Evidence: no
         source names the identity of a storage for the cast, and `_cdata` is a private attribute of torch.
      3. **Q39.3.** [spec_update.md](../../spec_update.md) (`instance_b.md`: 19.6) requires the cast to keep the conj
         bit of a tensor that it rebuilds. Only a tensor with a complex dtype has the conj bit. If the location of
         E32.4 says that the helper casts no complex dtype, this code never runs. Does the step implement it?
      4. The rebuild of the containers is E17.5 and E17.6 (Step 17), not a question of this step. E17.6 also
         says where the rebuild lives and which step implements it first.
   4. Step 40:
      1. **Q40.1.** The test needs a fake runner whose component has at least one floating-point parameter and gets
         at least one floating-point input with fewer mantissa bits than the reference dtype. Otherwise the test
         cannot see the effects of IB20 and of RL100 step 2. Does Step 40 add this to the fake runner of Step 22, and
         how does the test see the two effects? Evidence: [spec_update.md](../../spec_update.md)
         (`harness_tests.md (new file)`: 4) gives only the topology of the fake runner, and no source says what its
         components compute. Q22.1 (Step 17) gives the components of the fake runner of Step 22, and E32.7 gives
         what the fake runner holds for the discovery; this question asks only what B adds to them. E46.4
         (Step 46) holds the content of the fake runner that the later tests need.
   5. Step 41:
      1. **Q41.1.** Does M2 use the configuration directory of the run of A of Step 31 (the answer to Q31.2 says what
         stays in it), or does it run A again first? Evidence: B replays the inputs of A, so it needs the rank
         logs and the data files of a complete run of A (RL80, RL100). The definition of M2 in
         [plan.md](../plan.md) section 3.5.5.2 does not name the run of A that gives them.
      2. **Q41.2.** The value of the plain timeout of the run of B. Evidence: the deadlines of TD100.2 are values of the
         launcher, and M2 has no launcher. The answer to Q29.5 gives what the driver does when the timeout ends.
      3. **Q41.3.** Does the milestone driver set `PYTORCH_ALLOC_CONF=expandable_segments:True` for B when none of the
         three variables of TD130 is defined? Evidence: TD130 gives this duty to the launcher, M2 has no launcher,
         and Q29.6 asks about `HSA_DISABLE_COREDUMP_ON_EXCEPTION` and the environment checks, and not about
         `PYTORCH_ALLOC_CONF`.
      4. **Q41.4.** The parameters of B in M2: the defaults of [test_definition.md](../test_definition.md) section 4
         (`float32`, `sdpa_efficient`, no cross-attention backend)? Evidence: the definition of M2 in
         [plan.md](../plan.md) section 3.5.5.2 names no parameter of B.
      5. **Q41.5.** Which results does M2 record as facts, for example the duration of each phase against the defaults
         of TD100.2 and the memory for each rank?
      6. **Q41.6.** Does M2 succeed when a rank of B writes FIDELITY_FAILED or a failure status of the fidelity check
         for a call, or CALL_A_NOT_APPROPRIATE or CALL_A_NOT_FOUND? Evidence: the success criteria name "a fidelity
         status" and "REPLAYED" only.
5. **Procedure** ([plan.md](../plan.md) section 3.3.4).
   1. The gate session checks each entity of item 3 against the sources.
   2. It shows the user the exact list of what is missing for each entity, and stops.
   3. The user has the specification updated in a specification session. A step is blocked only by the entities
      and the questions that it uses: it waits until the table of item 6 has the location of each such entity, and
      until the step has the answer to each such question ([plan.md](../plan.md) section 3.3.5).
   4. When an entity is defined, the gate session records the file and the section of its definition in the
      table of item 6. That location is authoritative for the later steps, also when the file is otherwise an
      outdated hint.
   5. The gate session asks the user each question of item 4 and writes each answer into the step that uses it:
      into item 5 of Steps 38, 39 and 40 (`code` and `test` steps), and into Step 41.8 (a `milestone`
      step).
   6. Each edit of this plan and of a specification document goes through the modification gate of the user.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E36.1 | |
   | E36.2 | |
   | E36.3 | |
   | E36.4 | |
   | E36.5 | |

7. **Pass criteria.**
   1. Each row of the table of item 6 has a location, and the text at that location answers each question of the
      entity.
   2. The questions Q38.1, Q38.2, Q39.1-Q39.3, Q40.1 and Q41.1-Q41.6 have their answers in item 5 of Steps 38-40
      and in Step 41.8.
   3. The step contains no code change.

## Step 37: Rank-log reader, record model, tail and append helper

1. **Type and goal.** `code`. The step implements the one reader of the rank logs, its offset-based tail, the
   append helper, and the record model: the status table of HLS16, the fold of one rank log, and the rule for N of
   the pytest part. The location table of Step 36 gives the API. This step invents no name and no signature.
2. **Prerequisites.** Steps 02, 14 and 15. Gates: Step 36 (E36.1-E36.5) and Step 13 (E13.1-E13.5). Step 01 for
   E01.1 and E01.2 (the packaging and the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/rank_log_reader.py` (suggested): the read, the tail and the append helper.
   2. `xDiT/tests/component/harness/rank_log_model.py` (suggested): the status table, the fold and the rule for N.
   3. `<harness tests>/test_rank_log_reader.py` and `<harness tests>/test_rank_log_model.py` (suggested; location
      from Step 01).
   4. The location of E36.1 can give other module names. They replace the names of items 3.1 and 3.2.
   5. `xDiT/tests/component/harness/rank_log.py` (mandated: [instance_a.md](../instance_a.md) section 2.3), only
      in the case of item 6.4.3.
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, HL160, HLS15, HLS16, HLS30, RL10, RL20, RL30,
      RL70, RL130, TD100.3, TD100.4, TD110, TD120, TD150, PI30, PI60.2.2, PM90).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.3, 2.3.3, 2.5.1, 2.5.2 and 6.4.1;
      [index.md](../index.md) section 2.1.6.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 14, 16, 17; `processes.md`: 15).
   4. Gate locations: E36.1-E36.5 (Step 36.6); E13.1-E13.5 (Step 13); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. One reader serves the launcher, the pytest part and `InstanceB`
      ([spec_update.md](../../spec_update.md) `files.md`: 16). The read of a whole file and the tail use one
      decoder of a line. No other step has a decoder of a line of a rank log.
   2. The read of a whole file returns the records of the file in file order, with the API of the location of
      E36.1. It applies the truncated-line rule of the location of E36.2 and the rule of the location of E36.3
      for a file that does not exist. It raises for an I/O error and for an unexpected corrupt record
      ([instance_a.md](../instance_a.md) section 6.4.1.2). It decodes with the strict decoder of Step 14 (E13.5).
   3. The tail reads from an offset, with the API of the location of E36.1: this location gives the result of the
      tail and the unit of the offset. The tail does not read a line without `\n` as a record
      ([spec_update.md](../../spec_update.md) `processes.md`: 15). For a file that does not exist, the tail
      follows the location of E36.3. The launcher polls before a rank creates its log (TD100.4, TD110), so this
      state is not an error for the launcher.
   4. The append helper appends records to a rank log, with the API of the location of E36.4:
      1. Each appended record has the UTC timestamp of RL10 with the key of E13.1, and it is strict JSON (HL160).
         The helper never changes and never deletes a line that exists (RL10).
      2. The location of E36.4 says which encoder the helper uses, when it starts its records on a line of their
         own after a last byte that is not `\n` ([spec_update.md](../../spec_update.md) `processes.md`: 15 gives
         this rule for the launcher), what it does for a file that does not exist, and how it flushes. This step
         decides none of these points.
      3. If that location requires the encoder of the writer of the rank, and `rank_log.py` of Step 15 gives no
         function for it that other code can call, the needed function is a change of Step 15. The agent reports
         it to the user with its effects ([plan.md](../plan.md) section 3.4.2), and `rank_log.py` is then a target
         file of this step. The step copies no encoding rule and no timestamp format.
   5. The status table holds, for each call status and for each of A and B, the HLS16 class. The location of E36.5
      gives its other content. No other step has a list of open, settled or pending statuses.
   6. The fold of one rank log gives the data that the requirements make the consumers read, in the form of the
      location of E36.5:
      1. the `started` value and the `world_size` value (RL10, RL30, HL120);
      2. `finished` (RL130, TD120.3);
      3. the current phase, the timestamp of its `phase=` record and the latest `duration_excluded` (RL20, RL70);
      4. the timestamp of the last record (TD100.4);
      5. for each call: its case, its statuses in file order with the timestamp of each status record, its HLS16
         class for the instance, and the fields `files=`, `file=`, `reason=` and `warnings=` of its records
         (HLS16, TD100.3, TD120.2, TD150, PM90). The deadline of a call runs from the timestamp of the record
         that opened the call (TD100.3), and Step 56 reads this timestamp from the fold;
      6. the case-level statuses of each case and the cases with a `pass=true` record (HLS15.2, PI30);
      7. the instance-level statuses with their reasons (HLS15.3, TD120.1).
   7. The rule for N of the pytest part: N of an instance is the `world_size` value in the log of rank 0. If that
      log does not exist or has no `world_size` value, the instance has no records. A log of a rank 0 to N-1 that
      does not exist is a log without records. The code never lists a directory to find the ranks (HL120).
   8. The modules import no torch and no xfuser at module level
      ([spec_update.md](../../spec_update.md) `files.md`: 16; [instance_a.md](../instance_a.md) section 2.3.3).
      They import no pytest. Reason: the ranks and the launcher import them, and these processes run without
      pytest.
   9. The step does not implement: the deadlines (Step 56), the records of TD120 and the check of the world sizes
      (Step 57), the validation of the transitions of HLS17 and the data of a case across ranks (Step 66), and the
      pass records (Step 72). These steps use this step and add no second reader, table or fold.
7. **Estimated production code lines.** About 170 (read, decoder and tail: about 55; append helper: about 25;
   status table and fold: about 75; rule for N: about 15). The step is above the target of 150 lines. It stays
   one step, because the read, the tail, the append helper and the record model share one decoder and one record
   format.
8. **Required tests.**
   1. Read: complete records in file order; records with characters outside ASCII; a last line without `\n`; a
      line that the launcher terminated, followed by records of the launcher; a file that does not exist, for each
      caller rule of the location of E36.3; an unexpected corrupt record raises; an I/O error raises; a line that
      the strict decoder of E13.5 rejects.
   2. Tail: a file that does not exist, and then exists, with the result that the locations of E36.1 and E36.3
      define; records that arrive between two calls; a line without `\n` that is complete at the next call; the
      offsets of two calls give each record one time.
   3. Append helper: a file whose last byte is `\n`; a file whose last byte is not `\n`, with the result that
      the location of E36.4 defines for each caller; the timestamp has the format of RL10; the lines before the
      append are byte-equal after it; a record with a non-finite `float` is rejected; the read of item 8.1 returns
      each appended record; a file that does not exist, as the location of E36.4 says; the form of an appended
      record (key names, booleans, characters outside ASCII), as the location of E36.4 says.
   4. Status table: the class of each call status for A and for B. The expected values are literal lists in the
      test, copied from HLS16.
   5. Fold: logs with nested open calls; a call with DUMPED in A and in B; a call with a status of the fidelity
      check in A and in B; case-level and instance-level statuses; `pass=true`; `phase=` records with
      `duration_excluded`; records that the launcher appended; the timestamp of the record that opened each open
      call.
   6. Rule for N: the log of rank 0 with `started=true`, with `started=false`, absent, and without `world_size`;
      the log of rank 1 absent; a directory with a file of a rank above N-1, which the code ignores.
   7. In a separate interpreter, an import of each module puts no `torch`, no `xfuser` and no `pytest` module
      into `sys.modules`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_log_reader.py <harness tests>/test_rank_log_model.py`,
      with the packaging of Step 01.
   2. Checklist:
      1. Each name and signature is in the location of E36.1, E36.4 or E36.5.
      2. One decoder of a line; one status table.
      3. The encoder of the append helper, its `\n` rule and its flush are those of the location of E36.4. The
         modules hold no copy of an encoding rule or of the timestamp format of `rank_log.py`.
      4. No `os.listdir()`, `glob` or other directory listing in the rule for N.
      5. No module-level import of torch, xfuser or pytest.

## Step 38: `InstanceB` RL80 and RL120 hooks

1. **Type and goal.** `code`. The step implements `after_run_shared()`, `lists_of_a()` and `dumped_call_settled()`
   of `InstanceB`.
2. **Prerequisites.** Steps 02, 07, 34 and 37. Gate: Step 36 (E36.1-E36.3; Q38.1, Q38.2). Step 01 for E01.1 and
   E01.2 (the packaging and the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `<harness tests>/test_instance_b_after_run.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL80, RL120, IB10.6, HLS17 rows 20, 26 and 27).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.3, 2.4.1, 2.4.2, 2.4.3, 5.8.1.4,
      6.1 and 6.4; [index.md](../index.md) section 3.4.2.2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 8, 12, 13.5, 13.6, 13.7; `files.md`:
      16).
   4. Gate locations: E36.1-E36.3 (Step 36.6); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q38.1: not answered (asked in Step 36).
   2. Q38.2: not answered (asked in Step 36).
6. **Scope and key invariants.**
   1. `after_run_shared(rank)` ([instance_a.md](../instance_a.md) section 6.4.1):
      1. It reads the rank log of rank `rank` of A one time, with the read of a whole file of Step 37. The path
         is `config_dir` joined with `rank_log_name("A", rank)` of Step 02.
      2. From the records with `record.get("status") == "DUMPED"`, it makes the list of the pairs
         `(record["call"], record["case"])` in file order. It validates that `"call"` and `"case"` are `str` and
         that no call identifier comes two times. Q38.2 gives the exception.
      3. It collects the `record["call"]` values of the records with
         `record.get("status") == "CASE_CALLS_MISMATCH"`.
      4. It returns `((dumped_call_ids, mismatched_call_ids), dumped_pairs)`. The first item goes into the gather
         of RL80, so pickle must be able to save it ([instance_a.md](../instance_a.md) section 2.4.1). The second
         item stays on the rank.
      5. The read skips the line that the launcher terminated and raises for a file that does not exist, for an
         I/O error and for an unexpected corrupt record (locations of E36.2 and E36.3). The method does not catch
         the exception, so the rank ends as a crash ([instance_a.md](../instance_a.md) sections 6.4.1.2 and
         2.4.2).
   2. `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases)`
      ([instance_a.md](../instance_a.md) section 6.4.2) calls `calls_of_a(final_replay_list, gathered_shared)` and
      `calls_not_found(local_state, recorded_calls, case_level_cases)` of `replay_lists.py` (Step 07) and returns
      `ListsOfA(calls, not_appropriate, not_found)`. The method holds no logic of RL80 of its own.
   3. `dumped_call_settled(call_id, paths)` deletes the files of `paths` (RL120;
      [instance_a.md](../instance_a.md) section 2.4.1). `paths` holds absolute path strings
      ([instance_a.md](../instance_a.md) section 5.8.1.4). The answer to Q38.1 gives the behavior after a failed
      deletion.
   4. `instance_b.py` still imports no torch and no xfuser at module level.
   5. The step does not implement: the places that call these methods (Steps 26 and 27), and the deletion of
      TD150 by the launcher (Step 57).
7. **Estimated production code lines.** About 70.
8. **Required tests.**
   1. `after_run_shared()` on rank logs of A that the test writes with the writer of Step 15 and the append helper
      of Step 37:
      1. DUMPED records of two cases, in file order;
      2. a call with DUMPED and then CASE_CALLS_MISMATCH: the call is in both lists of the first item and in the
         second item ([spec_update.md](../../spec_update.md) `instance_b.md`: 12.4);
      3. a log with a line that the launcher terminated and with records of the launcher;
      4. a log that the launcher created, with `started=false` only: three empty lists;
      5. two DUMPED records with one call identifier, and a `call` that is not a `str`: the exception of Q38.2;
      6. a file that does not exist: the read raises;
      7. `pickle.loads(pickle.dumps(shared_value))` is equal to `shared_value`.
   2. `lists_of_a()`: one example with a call that a rank of A did not dump, a call that a rank of A marked with
      CASE_CALLS_MISMATCH, a call that A dumped and B did not make, and a case with a case-level status. The test
      checks the three fields of `ListsOfA`. Step 07 tests the pure functions in full.
   3. `dumped_call_settled()`: it deletes the files of `paths` and no other file of the directory; the behavior of
      the answer to Q38.1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_instance_b_after_run.py`, with the packaging of Step 01.
   2. Checklist:
      1. The code agrees with [instance_a.md](../instance_a.md) section 6.4.
      2. One read of the rank log of A; no decoder of a line in `instance_b.py`.
      3. Q38.1 and Q38.2 have answers in item 5, and the code follows them.
      4. No module-level import of torch or xfuser.

## Step 39: `InstanceB.cast_inputs_of_a()`

1. **Type and goal.** `code`. The step implements the cast of the inputs of A of RL100 step 2: it casts the tensors
   that the mantissa rule selects and keeps the layout of the inputs, counted in elements (FD30.1).
2. **Prerequisites.** Steps 18, 34 and 35. Gate: Step 36 (Q39.1-Q39.3). Step 32 for E32.3 and E32.4. Step 17 for
   E17.3, E17.4, E17.5 and E17.6. If the location of E17.6 names another step before this step as the step that
   implements the rebuild of the containers, that step is also a prerequisite. Step 01 for E01.1 and E01.2 (the
   packaging and the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a.md](../instance_a.md) section 2.3), only
      if the location of E17.6 names this step as the step that implements the rebuild of the containers and
      this module as its place.
   3. `<harness tests>/test_instance_b_cast_inputs.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IB18, RL90, RL100 step 2, FD30.1, FD30.3, FD30.4).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.4.1, 2.4.2, 2.6.1.4, 5.3.2.4, 5.3.3,
      5.3.4.1, 5.3.5, 5.3.7, 7.2.2, 7.3.1 and 7.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 13.8, 19;
      `harness_tests.md (new file)`: 21.1, 21.5).
   4. Gate locations: E32.3, E32.4 (Step 32); E17.3, E17.4, E17.5, E17.6 (Step 17); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q39.1: not answered (asked in Step 36).
   2. Q39.2: not answered (asked in Step 36).
   3. Q39.3: not answered (asked in Step 36).
6. **Scope and key invariants.**
   1. Contract ([instance_a.md](../instance_a.md) section 2.4.1;
      [spec_update.md](../../spec_update.md) `instance_b.md`: 13.8):
      1. the method does not mutate `args`, `kwargs` or the objects in them;
      2. the result has the structure of `args` and `kwargs`, with one object for each object that they contain
         several times (FD30.1);
      3. each tensor that the method does not cast is the same object in the result. `alignment_warnings()`
         finds the tensors of the cast by this identity ([instance_a.md](../instance_a.md) section 7.5.2.2).
   2. The method casts a tensor if the helper of Step 35 says yes for its dtype and the reference dtype (IB18,
      RL100 step 2). The reference dtype comes from `reference` (location of E32.3).
   3. The cast keeps the sizes, the strides, the storage offsets and the storage sharing of the inputs, counted in
      elements (RL100 step 2, FD30.1). A `Tensor.to()` call for each tensor does not keep them
      ([spec_update.md](../../spec_update.md) `instance_b.md`: 19.1), so the method does not use it for each
      tensor.
   4. Algorithm, if the answer to Q39.2 confirms it
      ([spec_update.md](../../spec_update.md) `instance_b.md`: 19.2): for each storage of the inputs whose dtype
      the rule casts, the method casts the whole storage one time (a 1-D view of `nbytes // element_size`
      elements, then `.to(reference_dtype)`), and it makes each view of that storage on the result with
      `Tensor.set_()`, with the same storage offset, sizes and strides
      ([instance_a.md](../instance_a.md) section 5.3.2.4 names `Tensor.set_()` for this cast). After the read,
      each storage has one dtype ([instance_a.md](../instance_a.md) section 5.3.5).
   5. A tensor that the method makes with `Tensor.set_()` gets `torch.nn.Parameter(new,
      requires_grad=t.requires_grad)` if `type(t)` is `torch.nn.Parameter`. The method ignores `requires_grad` of a
      plain `torch.Tensor` and `t.__dict__`. The method never gets a `torch.complex32` tensor or a tensor with the
      neg bit ([spec_update.md](../../spec_update.md) `instance_b.md`: 19.6, User's decision;
      [instance_a.md](../instance_a.md) sections 5.3.2.4 and 5.3.3). The answer to Q39.3 says if the method has
      code for the conj bit.
   6. The walk keeps one object for an object that the inputs contain several times, with a memo keyed by `id()`
      ([spec_update.md](../../spec_update.md) `instance_b.md`: 19.3). The method walks the containers with the
      input walk of Step 18 and makes the containers of the result with the rules of the location of E17.5. The
      rebuild of the containers has one implementation in the harness: this method and the clones of FD30.5
      (Step 44) use the same function. The location of E17.6 names its module, its interface and the step that
      implements it. If that step is before this step, this step calls the function. If the location names this
      step, this step implements the function at that place. This step does not decide these points and adds no
      second copy.
   7. A leaf that is not a tensor is the same object in the result. Reason: the contract forbids a mutation and
      requires no copy of a leaf.
   8. The cast of a storage that has only a small view uses the device memory of the whole storage and of its
      cast copy. The method does not catch an exception, also not an out-of-memory error: the replay of Step 27
      gives REPLAY_CAST_FAILED for an `Exception` of the method
      ([spec_update.md](../../spec_update.md) `instance_b.md`: 19.4;
      [instance_a.md](../instance_a.md) sections 2.4.2 and 7.3.1).
   9. The method runs inside `torch.inference_mode()` ([instance_a.md](../instance_a.md) section 2.6.1.4; RL90).
   10. `instance_b.py` still imports no torch and no xfuser at module level.
   11. The step does not implement the alignment check of FD30.4 and does not call `alignment_warnings()`: the
       replay (Step 27) owns the call, and Step 44 implements the check. Q20.1 (Step 17) gives the form of the
       function before Step 44. With option 1 of Q20.1, the function exists from Step 20 on and returns an empty
       list. With option 2, it does not exist before Step 44. In both cases, the part of this step is the identity
       rule of item 6.1.3, which the check of Step 44 uses to skip the tensors of the cast
       ([instance_a.md](../instance_a.md) section 7.5.2.2). Step 44 holds the test that runs the cast and the
       check together (see item 8.4 of this step).
   12. The step does not implement the statuses of the replay (Step 27).
7. **Estimated production code lines.** About 135 (cast of the storages and rebuild of the views: about 65; walk
   and rebuild of the containers: about 70). About 95 if the location of E17.6 gives the rebuild function of an
   earlier step. The answer to E17.5 can change the second number.
8. **Required tests.** All tests run inside `torch.inference_mode()`.
   1. The layouts of [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 21.1, 21.5), with
      bf16 inputs and the reference dtype fp32: a slice at a storage offset, a transpose, an expanded tensor
      (stride 0), and a flat view of the same storage. Each result tensor has the reference dtype, the device, the
      sizes, the strides and the storage offset of the input, a storage with the same number of elements, and the
      values of `input.to(reference_dtype)`.
   2. Two views of one storage share one storage in the result. An object that the inputs contain two times is one
      object in the result.
   3. A `torch.nn.Parameter` input with `requires_grad` gives a `torch.nn.Parameter` with the same `requires_grad`.
   4. Tensors that the rule does not cast (fp32, fp64, integer and boolean tensors with the reference dtype fp32;
      fp32 tensors with the reference dtype bf16) are the same objects (`is`) in the result. Each tensor that the
      cast makes is another object than each tensor of the inputs. This is the part of
      [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 21.5) "no alignment check for the
      tensors that the cast makes" that this step can test. Step 44 holds the test that runs
      `InstanceB.cast_inputs_of_a()` and `alignment_warnings()` together, so this step is a prerequisite of Step
      44.
   5. `args`, `kwargs`, each container in them and each input tensor are unchanged after the call: the same
      members by identity, and the same dtype and values.
   6. Each container kind of the location of E17.4, with the result that the location of E17.5 and the answer to
      Q39.1 define.
   7. Complex inputs and an input with the conj bit: the result that the location of E32.4 and the answer to Q39.3
      define.
   8. An exception inside the cast leaves the method.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_instance_b_cast_inputs.py`, with the packaging of Step 01.
   2. Checklist:
      1. The code agrees with the contract of [instance_a.md](../instance_a.md) section 2.4.1.
      2. No mutation of an input object; the tests of items 8.5 and 8.6 prove it for each container kind.
      3. One implementation of the mantissa rule (Step 35) and one implementation of the rebuild of the
         containers, at the place and in the step that the location of E17.6 names.
      4. Q39.1-Q39.3 have answers in item 5, and the code follows them.
      5. No module-level import of torch or xfuser in `instance_b.py`.
      6. The tensors that the cast makes keep the storage offsets, the sizes, the strides and the storage sharing
         of the inputs, counted in elements (tests 8.1 and 8.2).

## Step 40: Test: A, then B, on the fake runner

1. **Type and goal.** `test`. The test runs A and then B with the fake runner on CPU, with several ranks and
   `gloo`, with torchrun started directly, and checks the best case of B from end to end.
2. **Prerequisites.** Steps 22, 28, 29, 30, 33, 34, 35, 37, 38 and 39. Gate: Step 36 (Q40.1). Step 32 for
   E32.1, E32.3, E32.5, E32.6 and E32.7. Step 17 for E17.8. Step 01 for E01.1, E01.2 and E01.4.
3. **Target files.**
   1. `<harness tests>/test_rank_a_then_b.py` (suggested; location from Step 01).
   2. The fake runner of Step 22 (suggested; location from Step 01), only for the additions of the answer to
      Q40.1.
   3. The milestone driver of Step 29 (suggested; location from Step 01, E01.4). Step 29 builds the rank input of
      A only. This step adds the rank input of B to the driver.
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL20, HL140, IB10, IB18, IB20, IB40, IB50, RL80, RL90,
      RL100, RL120, RL130, TD115, HLS17 rows 2, 5, 6, 10 and 15).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.2.6, 2.8.1, 6.4, 7.1, 7.2 and 9.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 11;
      `harness_tests.md (new file)`: 4, 5, 11, 16).
   4. Gate locations: E32.1, E32.3, E32.5, E32.6, E32.7 (Step 32); E17.8 (Step 17); E01.1, E01.2, E01.4
      (Step 01). The command of torchrun comes from the builder of Step 29 (E23.6, Step 23). The answers to
      Q29.1-Q29.8 are in Step 29.5.
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q40.1: not answered (asked in Step 36).
6. **Scope and key invariants.**
   1. The test starts torchrun directly, with the command builder of Step 29 and the helper of Step 30 (item 6.6).
      The rank inputs come from the code of the milestone driver of Step 29 (item 6.2), so that M2 runs code that
      this test covers. The test uses no launcher and no pytest fixture of the harness.
      `XDITTEST_RUNNER_FACTORY` names the fake runner
      ([instance_a.md](../instance_a.md) section 2.2.6), which initializes the default process group with `gloo`,
      so the ranks run in CPU mode (HL140; [instance_a.md](../instance_a.md) section 2.8.1). The test runs at least
      2 ranks and makes no CUDA call. The ranks import `harness` and the module of the fake runner as the location
      of E01.1 says. The master address, the master port and the environment of the ranks follow the location of
      E17.8 (Step 17).
   2. A runs first, to `finished=true` in each rank log. Then B runs in the same configuration directory, with
      the same cases (TD115, IB10.6; E32.6) and the same N (IB10, HL120; E32.5). The driver builds the rank input of
      B with the builders of Step 33: the flags of the settings with layer 3, `expected_flags`, `expected_fields`
      and `reference`. The additions to the driver follow the answers to Q29.1-Q29.8 (Step 29.5) and add no
      second copy of code of the driver. The interface of the driver for A does not change (Q29.2).
   3. The test checks for each rank of B:
      1. the exit code 0 of torchrun, `started=true world_size=<N>` and `finished=true` (RL30, RL130);
      2. for each call of the final replay list: DUMPED, PRE_FIDELITY, FIDELITY_PASSED, PRE_REPLAY with `file=`,
         and REPLAYED with the same `file=`, in this order (RL100; HLS17 rows 2, 5, 6, 10 and 15);
      3. the files of the field `files=` of each DUMPED record of B do not exist after the run (RL120;
         [instance_a.md](../instance_a.md) section 7.2.7);
      4. the file of the field `file=` of each REPLAYED record exists, and `read_outputs()` reads it
         ([instance_a.md](../instance_a.md) section 9);
      5. the data files of A still exist (RL120 deletes only files of B).
   4. The test shows the effects of IB20 (Step 35) and of RL100 step 2 (Step 39), in the way that the answer to Q40.1
      defines.
   5. The test reads the rank logs with the reader of Step 37.
   6. The test starts torchrun with the helper of Step 30, which has a time limit: when the limit ends, the helper
      kills the processes of torchrun and the ranks, and the test fails. The step adds no second copy of this
      helper. Reason: no launcher enforces the deadlines in this test, and a hang of a rank must not block the
      test session.
   7. The code that runs A and then B in one configuration directory is a helper in the test support code. Step 49
      uses this helper.
   8. The test does not cover: failures of a rank (Steps 48 and 49), the launcher and TD150 (Steps 59 and 60), the
      IB80 checks (Step 43), FD30.5 (Step 44), and the dtype audit of IB30 (Step 45).
7. **Estimated production code lines.** 0 lines of harness code. About 20 lines for the rank input of B in the
   milestone driver. The additions to the fake runner are test infrastructure.
8. **Required tests.** The test of item 6, for one configuration with at least two cases.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_a_then_b.py`, with the packaging of Step 01. If the
      location of E01.2 gives a marker to the tests that start `gloo` ranks (E01.2.1.6), the test has it.
   2. Checklist:
      1. The test starts real `torchrun` processes with `gloo` and creates no CUDA context.
      2. A and B get the same cases and the same N.
      3. Each check of item 6.3 is in the test.
      4. No process of the test is alive after the test.
      5. Q40.1 has an answer in item 5, and the test follows it.

## Step 41: Milestone M2: B on Wan2.2

1. **Type and goal.** `milestone`. M2 shows that the rank program of B works on the real model: each rank of B
   captures its calls, runs its fidelity checks, and replays the inputs of A
   ([plan.md](../plan.md) section 3.5.5.2).
2. **Prerequisites.** Step 31 (M1 is passed) and Step 40. Gate: Step 36 (Q41.1-Q41.6). Step 32 for E32.5 and
   E32.6. Step 01 for E01.4 (the location of the milestone driver and of the data of the run). The facts of Step
   04 show if B builds and runs on this machine with the vendor packages blocked.
3. **What runs.**
   1. The real harness code, with the configuration `wan2_2.default.gfx950` of
      [test_definition.md](../test_definition.md) section 2.1, with the override `num_inference_steps: 5`, on 8
      GPUs.
   2. The milestone driver of Step 29, with the additions of Step 40, starts torchrun directly. The run uses no
      launcher and no pytest. `XDITTEST_RUNNER_FACTORY` is absent from the environment, so the factory is
      `xfuser.runner:xFuserModelRunner` ([instance_a.md](../instance_a.md) section 2.2.6).
   3. B runs after a complete run of A (answer to Q41.1), for the cases of M1, with the settings of layer 3 of
      Step 33 and the parameters of B of the answer to Q41.4. B gets the cases and the N of A as the locations of
      E32.5 and E32.6 say.
   4. Not in the run, because later steps implement these parts:
      1. the support checks of the rank program (Step 43): the pre-build and post-build checks of
         [instance_a.md](../instance_a.md) section 3.4, the check of the expected settings with `expected_flags`
         and `expected_fields`, and the IB80 checks of B. Thus no rank writes the instance-level UNSUPPORTED, and
         a configuration that these checks reject runs or crashes;
      2. the handling of FD30.5 (Step 44). Thus a call whose inputs have views of one storage with different
         dtypes is UNSUPPORTED, and storages that overlap give no warning (Step 19 states this state);
      3. the warnings of FD30.4 (Step 44);
      4. the dtype audit of IB30 (Step 45);
      5. the deadlines of TD100, the records of TD120 and the deletion of TD150 (launcher, Stage 4).
4. **Permission and command rules.**
   1. The agent asks the user for permission for each run ([plan.md](../plan.md) section 3.5.1). The command is
      `/opt/brr/brr run --gpus 8 -- <the command of the driver>`.
   2. The driver uses a plain timeout (answer to Q41.2), because no launcher enforces the deadlines
      ([plan.md](../plan.md) section 3.5.2).
   3. The agent does not change xDiT source code. If the run needs such a change, the agent stops and asks the
      user (HL90; [plan.md](../plan.md) section 3.5.4). Step 51 holds such a change.
   4. Each edit of a fact file, of a plan file or of a specification file goes through the modification gate of
      the user.
5. **Success criteria.** With the answer to Q41.6 for the statuses that count:
   1. Each rank of B dumps the calls of the cases, reads them back, replays them, and writes a fidelity status
      for each call of its final replay list.
   2. Each rank of B replays the inputs of A for each call of the list of A's calls, to REPLAYED.
   3. Each rank log of B has `finished=true`.
6. **What to record and where.**
   1. The agent tells the user the result of the run with the evidence: the command, the exit code, and the
      records of the rank logs that show each criterion of item 5.
   2. The agent records the results that other sessions can use in the facts database [_facts/](../_facts/), as
      its `_rules.md` says ([plan.md](../plan.md) section 3.5.3). The answer to Q41.5 gives the list of the
      results.
7. **What to do on failure.**
   1. The agent stops. It changes no code inside the milestone. It shows the user the evidence: the criterion that
      failed, the exit code, the output of the run, and the last records of each rank log.
   2. If the cause needs a change of xDiT source code: item 4.3 applies.
   3. If the cause contradicts a statement of the specification or an answer of a gate step: this is a change of
      an earlier decision. The agent tells the user the problem and a suggestion, with all effects on the
      requirements, the specification, the plan and the code. The user decides, and one change then updates all of
      them ([plan.md](../plan.md) sections 3.4.2 and 3.4.3).
   4. If the cause is a defect of the code of an earlier step: the agent tells the user the defect and a
      correction, and it corrects the code only with the approval of the user. Then the run repeats, with a
      permission of its own.
   5. The milestone is not passed until one run meets all criteria of item 5.
8. **Answers to single-step questions.**
   1. Q41.1: not answered (asked in Step 36).
   2. Q41.2: not answered (asked in Step 36).
   3. Q41.3: not answered (asked in Step 36).
   4. Q41.4: not answered (asked in Step 36).
   5. Q41.5: not answered (asked in Step 36).
   6. Q41.6: not answered (asked in Step 36).
