# Step 35: `InstanceB` weight cast ([requirements_IB.md](../requirements_IB.md): IB20)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `code`. The step implements the mantissa helper of IB18 and `InstanceB.after_load()`, the
   cast of the weights of the model to the reference dtype (IB20).
2. **Prerequisites.** Step 34. Gates: Step 32 (E32.3, E32.4, E32.7; Q35.1) and Step 23 (E23.1). Step 01 for E01.1
   and E01.2 (the packaging and the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `xDiT/tests/component/harness/reference_dtype.py` (mandated: [instance_b_new.md](../instance_b_new.md): 3.2), for the mantissa helper `cast_target()`.
   3. `<harness tests>/test_instance_b_weight_cast.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: IB18, IB20, [requirements_HL.md](../requirements_HL.md): HL40.
   2. Up-to-date specification: [instance_a_2_4.md](../instance_a_2_4.md): 2.4.1-2.4.2, [instance_a_2_6.md](../instance_a_2_6.md): 2.6.1.4, [instance_a_4.md](../instance_a_4.md): 4.2-4.4;
      [test_definition_4.md](../test_definition_4.md): 4.1, instance_b_new.md: 3-5.
   3. Handover notes: none.
   4. Gate locations: E32.3, E32.4, E32.7 ([step_32.md](step_32.md): 6); E23.1 (Step 23); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q35.1: the cast is in place. The parameters, the buffers, the other tensors and the modules stay the same objects (instance_b_new.md: 5.3).
6. **Scope and key invariants.**
   1. The mantissa helper says if B casts data of a dtype to the reference dtype: yes, if the dtype has fewer
      mantissa bits than the reference dtype; never for boolean and integer dtypes (IB18). The location of E32.4
      gives its module, its signature and its results for the other dtypes. The rule exists once in the code;
      Steps 39 and 45 use this helper.
   2. `after_load(runner)` runs at the end of phase=loading, after the check of the rank numbers and after
      `device.configure_mode()` (instance_a_2_4.md: 2.4.1, instance_a_4.md: 4.4). The rank is inside
      `torch.inference_mode()` at that time (instance_a_2_6.md: 2.6.1.4). The cast of each
      tensor runs in the inference mode of that tensor (`torch.inference_mode(t.is_inference())`): after
      `initialize()` the weights are inference tensors, and a cast of an inference tensor outside inference mode
      succeeds, but each later forward with it raises `RuntimeError: Inference tensors do not track version
      counter.` ([_facts/inference-param-cast-outside.md](../_facts/inference-param-cast-outside.md),
      [_facts/wan22-spike-b-results.md](../_facts/wan22-spike-b-results.md)).
   3. `after_load()` converts all components in this one call (IB20). It finds them with the rule of the location
      of E32.7. The code of the search does not recurse, so that the depth of the object graph of a model cannot give
      a `RecursionError`. The reference dtype comes from `reference` of the rank input (location of E32.3).
   4. For each tensor that the rule of E32.7 gives, `after_load()` casts the tensor in place to the reference dtype if the
      helper says yes. Each other tensor keeps its dtype. Example of IB20: with the reference dtype bf16, fp32 data
      stays unchanged. The helper selects no complex tensor, so a complex tensor stays unchanged. The answer to Q35.1 gives the mechanism. A tensor for which `is_traceable_wrapper_subclass()` is true, for example a `DTensor`, needs the steps of instance_b_new.md: 5.3.3.
   5. B loads the model with the code of A, so the weights get the data types of A before any quantization (IB20;
      instance_a_4.md: 4.2.2). This step changes nothing in the load.
   6. An exception of `after_load()` ends the rank (instance_a_2_4.md: 2.4.2).
   7. `instance_b.py` still imports no torch at module level. `after_load()` imports torch inside the function.
   8. The step does not implement the dtype audit of IB30 (`model_execution_context()`, `pause_audit()`): Step 45.
   9. **Dtypes that the helper or the cast rejects.** For `float4_e2m1fn_x2`, the helper raises `NotImplementedError`
      (instance_b_new.md: 4.4). `Tensor.to()` and `torch.utils.swap_tensors()` can also raise for a tensor. In each case, `after_load()` raises an exception whose message has the path
      of the tensor and its dtype (instance_b_new.md: 5.4), and B ends as a crash (item: 6.6; [requirements_IA.md](../requirements_IA.md): IA80).
7. **Estimated production code lines.** About 75 (helper: about 20; discovery and cast: about 55).
8. **Required tests.**
   1. The helper: each reference dtype of test_definition_4.md: 4.1 with the data
      dtypes `float64`, `float32`, `float16`, `bfloat16`, `int64` and `bool`, and with the dtypes that the location
      of E32.4 names (complex dtypes, other floating-point dtypes). The expected values are literal values of a
      table in the test, taken from IB18 and from the location of E32.4.
   2. `after_load()` inside `torch.inference_mode()`, on a runner object that follows the rule of E32.7:
      1. reference dtype fp32: bf16 and fp16 parameters and buffers get fp32; fp32 and fp64 tensors, integer
         tensors and boolean tensors keep their dtypes and values;
      2. reference dtype bf16: fp32 parameters keep their dtype (IB20);
      3. the values of each tensor that the call casts are the values of `tensor.to(reference_dtype)` of the tensor before the cast. Each other tensor keeps its values;
      4. a module or a parameter that two components share: the result that the location of E32.7 defines;
      5. each component that the rule of E32.7 finds is converted after one call;
      6. a complex tensor is the same object with the same dtype and values after the call;
      7. with parameters and buffers made under `torch.inference_mode()`, a forward of the converted modules under
         `torch.inference_mode()` runs without an error. For modules whose floating-point weights all have the reference dtype after the cast, it gives results in the reference dtype;
      8. each place that the rule of E32.7 names holds a tensor that is converted: a plain attribute of a module and
         of an object that is not a module, an item of a `list` and of a `tuple`, and a value of a `dict`, also
         several levels deep. A reference cycle does not stop the search;
      9. an exception of the helper or of the cast gives an exception whose message has the path and the dtype of
         the tensor. The test makes the helper or the cast raise for one tensor, so that it does not depend on a dtype
         that torch does not support;
      10. a split weight: the test starts a `gloo` process group of one process on the CPU and splits a `torch.nn.Linear` with bf16 weights with
         `parallelize_module()` and `ColwiseParallel`. After the call, the weight is the same object, an attribute that the test set on it is still
         there, its dtype, the dtype of its local tensor and the values of its local tensor are those of the cast, and a
         forward with an fp32 input gives the result of the same layer without the split, in fp32. If `torch.utils.swap_tensors()` raises for a split weight, the call raises the exception of item: 8.2.9. The test makes the function raise, so that it does not depend on a restriction of torch.
   3. The property that the answer to Q35.1 defines (object identity of the parameters, of the buffers, of the other tensors and of the modules after
      the cast).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_instance_b_weight_cast.py`, with the packaging of Step 01.
   2. Checklist:
      1. One implementation of the mantissa rule, at the place of the location of E32.4.
      2. The discovery follows the location of E32.7 and no other rule.
      3. Q35.1 has an answer in item: 5, and the code follows it.
      4. No audit code, and no change of the load.
      5. No module-level import of torch or xfuser in `instance_b.py`.
      6. A tensor that `after_load()` cannot cast ends the rank with an exception that has the path of the tensor and
         its dtype (item: 6.9).
      7. The cast of each tensor runs in the inference mode of that tensor (item: 6.2).
