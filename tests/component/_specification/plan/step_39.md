# Step 39: `InstanceB.cast_inputs_of_a()`

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `code`. The step implements the cast of the inputs of A of RL100 step 2 ([requirements_RL.md](../requirements_RL.md)): it casts the tensors
   that the mantissa rule selects and keeps the layout of the inputs, counted in elements (FD30.1 ([requirements_FD.md](../requirements_FD.md))).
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
   1. Requirements: IB18 ([requirements_IB.md](../requirements_IB.md)), RL90, RL100 step 2, FD30.1, FD30.3, FD30.4.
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
      code for the conj bit. A tensor whose dtype the helper selects but `Tensor.to()` cannot convert (for example
      `float4_e2m1fn_x2`) does not reach the method, because [instance_a.md](../instance_a.md) section 5.3.3 makes
      such an input UNSUPPORTED before the save; if one reached it, item 6.8 applies. A complex tensor stays complex
      and keeps its imaginary part (Step 35, item 6.4).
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
