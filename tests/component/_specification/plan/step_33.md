# Step 33: Layer-3 forced settings of B (pytest side)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `code`. The settings module gets the builder of the xDiT settings of B (layer 3) and of the
   `expected_flags` and `expected_fields` of B. The module `harness/reference_dtype.py` gets the permitted names of the reference dtype and the builder of the field `reference` of the rank input.
2. **Prerequisites.** Steps 05 and 08. Gate: Step 32 (E32.1, E32.3). Step 01 for E01.1 and E01.2 (the packaging
   and the location of the tests), and for Q08.1 (the key order of layer 3, [step_08.md](step_08.md): 5.1).
3. **Target files.**
   1. The settings module of Step 08, `xDiT/tests/component/harness/settings.py` (mandated: [instance_b_new.md](../instance_b_new.md): 1.6), for `instance_settings_b()`.
   2. `xDiT/tests/component/harness/reference_dtype.py` (mandated: instance_b_new.md: 3.2), only for the
      permitted names and `make_reference()`.
   3. `<harness tests>/test_settings_b.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements_IB.md](../requirements_IB.md): IB10, IB70, IB80, [requirements_HL.md](../requirements_HL.md): HL120, HL160.
   2. Up-to-date specification: [test_definition_1.md](../test_definition_1.md): 1.8, [test_definition_3_1.md](../test_definition_3_1.md): 3.1.6, [test_definition_3_2.md](../test_definition_3_2.md): 3.2 and [test_definition_4.md](../test_definition_4.md): 4;
      [instance_a_2_2.md](../instance_a_2_2.md): 2.2.1, 2.2.3, [instance_a_3_4.md](../instance_a_3_4.md): 3.4.3; [index.md](../index.md): 2.2.3.
   3. Handover notes: [su_pytest_integration.md](../../su_pytest_integration.md): 8; [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 19.
   4. Gate locations: E32.1, E32.3 ([step_32.md](step_32.md): 6); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `instance_settings_b()` gets the merged xDiT settings, that is, the result of `merge_settings()` and not the settings of A. It applies
      layer 2 and then layer 3 (test_definition_3_2.md: 3.2.2-3.2.3). It does not change its input. Reason: the caller
      gives the same merged settings to the builder of A. The order of the
      keys of `args` in the result follows the location of E32.1 (E32.1.2.9).
   2. `attention_backend` is the self-attention backend of B. `cross_attention_backend` is the cross-attention
      backend of B if it is set. If it is `None`, the builder removes the key `cross_attention_backend` from
      `args`, also when the entry sets it (IB80; test_definition_3_2.md: 3.2.3 and test_definition_4.md: 4.3.2).
   3. The builder resets the options of E32.1.1.3 (IB10.5;
      instance_b_new.md: 1.3) and sets `gemm_quantization` to `none`
      (IB10.2; instance_b_new.md: 1.2). For each option, the location of
      E32.1 says whether the builder removes the key or sets a value.
   4. The builder applies each other setting that the location of E32.1 lists for IB10.2 (quantization off),
      IB10.3 (dense attention) and IB10.5 (no step cache, no FP8 communication, no hybrid schedules). It applies no
      setting that this location does not list.
   5. Invariant: layer 3 changes no key outside the list of E32.1. Thus `num_gpus`, an `args` key
      `nproc_per_node` and the parallel degrees stay as in A (IB10, HL120). An option inside the value of another key is an exception that the step does not handle (instance_b_new.md: 6.1).
   6. The builder does not change the spelling of a key. An `args` key with `-` in place of `_`, for example
      `cross-attention-backend`, stays in the settings. The check of the rank after the parse finds it if the parsed value differs from the expected one
      (test_definition_3_2.md: 3.2.4; Step 43).
   7. `expected_flags` of B holds the flags of only the settings that layers 2 and 3 set, made with the flag
      builder of Step 05, so its first two items are `--model` and the model. `expected_fields` of B holds the
      `dest` names of the settings that layers 2 and 3 set or remove
      (instance_a_2_2.md: 2.2.3). A setting that layer 3 removes has a name in
      `expected_fields` and no flag in `expected_flags` (instance_a_3_4.md: 3.4.3.1.2).
   8. The builder of `reference` makes the `dict` that the location of E32.3 defines, at the place that this
      location defines. The values are strict-JSON values, because the field goes into the rank input (HL160;
      instance_a_2_2.md: 2.2.2).
   9. The interfaces: `instance_settings_b()` takes the merged settings and the two backends (instance_b_new.md: 1.6), and
      `make_reference()` takes only the name of the reference dtype (instance_b_new.md: 3.2.2). The step does not use `harness.Reference`, which Step 63 implements. The step adds
      layer 3 to the layer code of Step 08 without a change for the callers that use A.
   10. The module imports no torch and no xfuser at module level. Reason: the decorator uses the settings module
       during collection, and the collection does not import the xDiT runtime
       (test_definition_1.md: 1.8).
   11. The step does not implement: the check of the expected settings in the rank (Step 43), the checks of the
       parameters of B during collection (Step 63), and the use of the builders in the configuration fixture
       (Step 76).
7. **Estimated production code lines.** About 70 (the table of the settings of layer 3 and the builder: about 45;
   `expected_flags` and `expected_fields`: about 10; the builder of `reference`: about 15).
8. **Required tests.**
   1. Each setting of the location of E32.1: set to its value, or removed. The test data use the settings of the
      two entries of index.md: 2.2.3 (`attention_backend`, `cross_attention_backend`,
      `gemm_quantization`, `memory_efficient_replicated_load`). The order of the keys of `args` is the order that
      the location of E32.1 defines.
   2. `cross_attention_backend`: removed for `None` when the entry sets it; set for a name.
   3. An `args` key `cross-attention-backend` stays in the settings, and `expected_fields` has
      `cross_attention_backend`.
   4. `expected_flags`: the first two items are `--model` and the model; it has the settings that layers 2 and 3
      set and no other flag; a removed setting has no flag. `expected_fields` has each setting that layers 2 and 3
      set or remove.
   5. Invariant of item: 6.5: `num_gpus`, `nproc_per_node` and each key outside the list of E32.1 are equal before
      and after layer 3.
   6. The input of the builder is equal to a deep copy of it that the test makes before the call.
   7. `reference`: the content that the location of E32.3 defines, and `json.dumps(reference, allow_nan=False)`
      passes.
   8. In a separate interpreter, an import of the settings module and an import of `harness.reference_dtype` put no `torch` and no `xfuser` module into
      `sys.modules`. The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md): 2.5).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_settings_b.py`, with the packaging of Step 01.
   2. Checklist:
      1. Each setting of the code has a row in the location of E32.1, and each row has code and a test.
      2. No citation of an outdated file as the authority of a setting.
      3. The builders do not import `harness.Reference`.
      4. No module-level import of torch or xfuser.
      5. The tests of Step 08 pass without a change.
