# Step 45: Dtype audit of B (IB30)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `code`. Implement `InstanceB.model_execution_context()` and `InstanceB.pause_audit()` in
   `harness/instance_b.py`: the `TorchDispatchMode` audit of IB30 ([requirements_IB.md](../requirements_IB.md)), which prints warnings while B runs the model and
   the replays, and which the capture pauses around its own work.
2. **Prerequisites.** Step 24 (`ExtensionPoints`). Step 34 (`InstanceB`, with the reference dtype from
   `RankInput.reference`). Step 35 (the weight cast; the mantissa helper of E32.4 exists). Step 32 (gate: E32.4).
   Step 42 (gate: E42.6).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_instance_b_audit.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: IB18, IB30, HL140 ([requirements_HL.md](../requirements_HL.md)).
   2. Up-to-date specification: instance_a_2_3.md: 2.3.3, [instance_a_2_4.md](../instance_a_2_4.md): 2.4, [instance_a_5_1.md](../instance_a_5_1.md): 5.1.4, [instance_a_5_2.md](../instance_a_5_2.md): 5.2.3-5.2.4, [instance_a_6.md](../instance_a_6.md): 6 (the
      text before [instance_a_6_1.md](../instance_a_6_1.md): 6.1), 7 (the text before [instance_a_7_1.md](../instance_a_7_1.md): 7.1), 7.2.4, 8.1.3; the definitions that the location
      tables name for E42.6 (Step 42) and E32.4 (Step 32).
   3. Facts: [dispatch-mode-harness-ops.md](../_facts/dispatch-mode-harness-ops.md).
   4. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 6, 13.4, 17).
   5. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `model_execution_context()` returns a context manager that enables the audit. The rank enters it only around
      `runner.run(input_args)` and around `target(*args, **kwargs)` of RL100.4 ([requirements_RL.md](../requirements_RL.md)), in the fidelity checks and in the
      replays of the inputs of A (instance_a_2_4.md: 2.4.1, instance_a_5_1.md: 5.1.4, [instance_a_7_2.md](../instance_a_7_2.md): 7.2.4). Thus the
      rank enters it many times, and each entry must work.
   2. `pause_audit()` returns a re-entrant context manager. `Capture.call_started()` and `Capture.call_ended()`
      enter it around the work of the harness inside `runner.run()` (instance_a_2_4.md: 2.4.1, instance_a_5_2.md: 5.2.3-5.2.4). It is a counter inside the `TorchDispatchMode`: the audit gives no warning while the
      counter is above 0 ([spec_update.md](../../spec_update.md) `instance_b.md`: 17).
   3. The audit checks the dtypes and the custom calls as E42.6 defines them, with the mantissa helper of E32.4. It
      does not fail: it only prints a warning (IB30). An exception of an extension point ends the rank
      (instance_a_2_4.md: 2.4.2), so a finding of the audit must not raise.
   4. The audit does not change the result of an operation: it calls the operation and returns its result.
      Reason: the audit only prints (IB30).
   5. `instance_b.py` imports no torch at module level (instance_a_2_3.md: 2.3.3). A subclass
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
      (_facts/dispatch-mode-harness-ops.md: fact 1).
   4. Two entries of `model_execution_context()` one after the other: both audit.
   5. The tests of item: 8.1-8.4 also pass inside `torch.inference_mode()`
      ([instance_a_2_6.md](../instance_a_2_6.md): 2.6.1.4).
   6. For each reference dtype of [test_definition_4.md](../test_definition_4.md): 4.1 (`float32`, `bfloat16`,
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
