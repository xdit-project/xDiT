# Step 35: `InstanceB` weight cast (IB20)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `code`. The step implements the mantissa helper of IB18 ([requirements_IB.md](../requirements_IB.md)) and `InstanceB.after_load()`, the
   cast of the weights of the model to the reference dtype (IB20).
2. **Prerequisites.** Step 34. Gates: Step 32 (E32.3, E32.4, E32.7; Q35.1) and Step 23 (E23.1). Step 01 for E01.1
   and E01.2 (the packaging and the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. The module of the mantissa helper, if the location of E32.4 names another module (suggested).
   3. `<harness tests>/test_instance_b_weight_cast.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: IB18, IB20, HL40 ([requirements_HL.md](../requirements_HL.md)).
   2. Up-to-date specification: [instance_a_2_4.md](../instance_a_2_4.md): 2.4.1-2.4.2, [instance_a_2_6.md](../instance_a_2_6.md): 2.6.1.4, [instance_a_4.md](../instance_a_4.md): 4.3-4.4;
      [test_definition_4.md](../test_definition_4.md): 4.1.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 5, 13.3, 14).
   4. Gate locations: E32.3, E32.4, E32.7 ([step_32.md](step_32.md): 6); E23.1 (Step 23); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q35.1: not answered (asked in Step 32).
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
      of E32.7. The reference dtype comes from `reference` of the rank input (location of E32.3).
   4. For each tensor that the rule of E32.7 gives, `after_load()` casts the tensor to the reference dtype if the
      helper says yes. Each other tensor keeps its dtype. Example of IB20: with the reference dtype bf16, fp32 data
      stays unchanged. A complex tensor stays complex and keeps its imaginary part: a cast to a real dtype drops the
      imaginary part. The answer to Q35.1 gives the mechanism.
   5. IB20 requires a load in bf16, or in the dtype of A if that dtype is more precise, and no load of a
      checkpoint in the reference dtype, unless this dtype is the one that A uses. B loads the model with the code
      of A, so the weights load in the dtypes that the runner model uses
      ([spec_update.md](../../spec_update.md) `instance_b.md`: 14). The location of E23.1 says if the load needs
      an extension point:
      1. if it adds a load extension point, this step implements the method of `InstanceB` for it, as the
         location says (Step 24 has the method of the base class, and Step 28 has the call);
      2. otherwise this step changes nothing in the load.
   6. An exception of `after_load()` ends the rank (instance_a_2_4.md: 2.4.2).
   7. `instance_b.py` still imports no torch at module level. `after_load()` imports torch inside the function.
   8. The step does not implement the dtype audit of IB30 (`model_execution_context()`, `pause_audit()`): Step 45.
   9. **Dtypes that cannot be cast.** The helper can select a tensor whose dtype `Tensor.to()` cannot convert to the
      reference dtype; `float4_e2m1fn_x2` is such a dtype in torch `2.13.0+git3369fa2` (`NotImplementedError`). Then
      `after_load()` raises an exception whose message names the tensor and its dtype, and B ends as a crash (item: 6.6; IA80 ([requirements_IA.md](../requirements_IA.md))). A later support of such a cast removes this case.
7. **Estimated production code lines.** About 65 (helper: about 20; discovery and cast: about 45). The answers to
   E32.7 and Q35.1 can change the second number. The method of a load extension point (item: 6.5.1) is not in
   this number.
8. **Required tests.**
   1. The helper: each reference dtype of test_definition_4.md: 4.1 with the data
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
      6. a complex tensor that the helper selects stays complex, with the real and the imaginary parts of the
         tensor before the cast.
      7. with parameters and buffers made under `torch.inference_mode()`, a forward of the converted modules under
         `torch.inference_mode()` runs without an error and gives results in the reference dtype.
   3. The property that the answer to Q35.1 defines (object identity of the parameters and of the modules after
      the cast).
   4. Only if the location of E23.1 adds a load extension point: the method of `InstanceB` has the behavior that
      the location defines.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_instance_b_weight_cast.py`, with the packaging of Step 01.
   2. Checklist:
      1. One implementation of the mantissa rule, at the place of the location of E32.4.
      2. The discovery follows the location of E32.7 and no other rule.
      3. Q35.1 has an answer in item: 5, and the code follows it.
      4. No audit code. No change of the load, unless the location of E23.1 adds a load extension point; then
         the method of `InstanceB` agrees with that location.
      5. No module-level import of torch or xfuser in `instance_b.py`.
      6. A tensor that `after_load()` cannot cast ends the rank with an exception that names the tensor and its
         dtype (item: 6.9).
      7. The cast of each tensor runs in the inference mode of that tensor (item: 6.2).
