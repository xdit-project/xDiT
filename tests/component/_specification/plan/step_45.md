# Step 45: Dtype audit of B (IB30)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `code`. Implement `model_execution_context()`, `pause_audit()`, `open_audit_issues()` and `close_audit_issues()` of `InstanceB` in
   `harness/instance_b.py`: the `TorchDispatchMode` audit of IB30 ([requirements_IB.md](../requirements_IB.md)), which prints warnings while B runs the model and
   the replays, which the capture pauses around its own work, and which collects its own errors as audit issues (IB35).
2. **Prerequisites.** Step 24 (`ExtensionPoints`, `AuditIssues`). Step 25 (`exception_texts()`; `run_phase()` and the capture for item: 8.13). Step 27 (the replay for item: 8.13). Step 34 (`InstanceB`, with the reference dtype from
   `RankInput.reference`). Step 35 (the weight cast; the mantissa helper of E32.4 exists). Step 32 (gate: E32.4).
   Step 42 (gate: E42.6).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_instance_b_audit.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: IB18, IB30, IB35, HL140 ([requirements_HL.md](../requirements_HL.md)).
   2. Up-to-date specification: instance_a_2_3.md: 2.3.3, [instance_a_2_4.md](../instance_a_2_4.md): 2.4, [instance_a_2_7.md](../instance_a_2_7.md): 2.7.2.1, [instance_a_5_1.md](../instance_a_5_1.md): 5.1.4, [instance_a_5_2.md](../instance_a_5_2.md): 5.2.3-5.2.4, [instance_a_6.md](../instance_a_6.md): 6 (the
      text before [instance_a_6_1.md](../instance_a_6_1.md): 6.1), 7 (the text before [instance_a_7_1.md](../instance_a_7_1.md): 7.1), 7.2.4, 8.1.3; the definitions that the location
      tables name for E42.6 (Step 42) and E32.4 (Step 32).
   3. Facts: [dispatch-mode-harness-ops.md](../_facts/dispatch-mode-harness-ops.md), [dispatch-mode-exception-type.md](../_facts/dispatch-mode-exception-type.md), [stored-exception-keeps-locals.md](../_facts/stored-exception-keeps-locals.md).
   4. Handover notes: [su_instance_b.md](../../su_instance_b.md): 6, 13.4, 17.
   5. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `model_execution_context()` returns a context manager that enables the audit. The rank enters it only around
      `runner.run(input_args)` and around `target(*args, **kwargs)` of RL100.4 ([requirements_RL.md](../requirements_RL.md)), in the fidelity checks and in the
      replays of the inputs of A (instance_a_2_4.md: 2.4.1, instance_a_5_1.md: 5.1.4, [instance_a_7_2.md](../instance_a_7_2.md): 7.2.4). Thus the
      rank enters it many times, and each entry must work.
   2. `pause_audit()` returns a re-entrant context manager. `Capture.call_started()` and `Capture.call_ended()`
      enter it around the work of the harness inside `runner.run()` (instance_a_2_4.md: 2.4.1, instance_a_5_2.md: 5.2.3-5.2.4). It is a counter inside the `TorchDispatchMode`: the audit gives no warning while the
      counter is above 0 (su_instance_b.md: 17).
   3. The audit checks the dtypes and the custom calls as E42.6 defines them, with the mantissa helper of E32.4. It
      does not fail: it only prints a warning (IB30). An exception of an extension point ends the rank
      (instance_a_2_4.md: 2.4.2), so a finding of the audit must not raise.
   4. The audit does not change the result of an operation: it calls the operation and returns its result.
      Reason: the audit only prints (IB30).
   5. `instance_b.py` imports no torch at module level (instance_a_2_3.md: 2.3.3). A subclass
      of `TorchDispatchMode` needs torch, so the module makes the class inside a function that runs after
      `process_setup()`.
   6. The call sites exist: Step 25 (`run_phase()` and the capture) and Step 27 (RL100.4) call the four extension
      points. This step changes no other module.
   7. Limitation that Step 84 documents: the warnings are not recorded, and only B produces them (IB30;
      su_instance_b.md: 6).
   8. Not in this step: the weight cast of IB20 (Step 35); the cast of the inputs of A (Step 39); the test of the
      audit in a rank process with collectives (Step 49).
   9. **Audit issues** (IB35, instance_a_2_4.md: 2.4.1, 2.4.4). The audit first calls the operation, outside of its `try`. Then it checks the operation inside `try ... except Exception`. Reason: an exception of the operation belongs to the component, and a `try` around both would make it an audit issue (_facts/dispatch-mode-exception-type.md: fact 2). While the audit is paused, it checks nothing, so it has no audit issues. The handler of the `try`:
      1. makes the texts with `exception_texts()` (instance_a_2_7.md: 2.7.2.1) and puts the name of the operation before the first one. It keeps no exception object, because its traceback would keep the tensors of the operation in memory (_facts/stored-exception-keeps-locals.md);
      2. adds the issue to each open `AuditIssues`, but to the one that was opened first only if no other one is open. The rank program always opens one before it enters `model_execution_context()`. If none is open, the handler only prints the issue;
      3. prints the issue to stderr if its number in the innermost `AuditIssues`, that is, the last opened one of those that are still open, is at most 3: this number, the rank (`LOCAL_RANK`), the text `what` of this object, the text of the issue and its traceback (IB35.4);
      4. raises nothing, because the error would reach the component (IB35.1). If the name of the operation cannot be read, the text has a replacement for the name, and the issue still counts. An error of the print is ignored after the issue is counted.
   10. `InstanceB` keeps the text `what` with each open `AuditIssues`. `close_audit_issues()` prints the total with the rank and this text, and ignores an error of the print (instance_a_2_4.md: 2.4.1).
   11. The start and the stop of the `TorchDispatchMode` have no handler: their exceptions leave the context manager (instance_a_2_4.md: 2.4.2).
7. **Estimated production code lines.** About 100.
8. **Required tests.** All tests run in one process on the CPU, with an `InstanceB` object that the test makes. Each test opens an `AuditIssues` before it enters `model_execution_context()`, as the rank program does.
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
   8. Audit issues, with a check of the audit that the test makes raise for one operation: the operation returns its normal result, also to a component with its own `except Exception`; the issue has the name of the operation, the type and the message, and a traceback; the audit checks the next operations. An operation whose name cannot be read still gives an issue. An exception of the operation itself reaches the caller unchanged and is no issue.
   9. The open objects: with one open object, it gets the issue; with several, all except the first one get it; a closed object gets no more issues, also if it was not the last one that was opened.
   10. The output on stderr: of four issues in one object, the first three are printed, with the number, the rank, the text `what` and the traceback; `close_audit_issues()` prints the total with the rank and `what`; the numbers of the next object start at 1. An object without issues prints nothing. With a stderr whose write raises, neither the component nor the caller of `close_audit_issues()` gets an exception, and the object has the issues.
   11. After an issue, a tensor of the checked operation that the component deletes is free (a `weakref` is dead while the garbage collector is disabled).
   12. An exception of the start and of the stop of the `TorchDispatchMode` leaves the context manager.
   13. The real audit of `InstanceB` together with `run_phase()`, the capture and `replay_phase()`, with stand-ins as in [step_25.md](step_25.md): 8 and [step_27.md](step_27.md): 8, and with a check that raises for one operation. In the run: an issue in one of two captured calls gives UNSUPPORTED to this call and DUMPED to the other one, and an issue outside of the captured calls gives the record `audit_issues=`. In a fidelity check: an issue gives FIDELITY_EXCEPTION, and the next call of the list gets FIDELITY_PASSED.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_instance_b_audit.py`, with the packaging of Step 01.
   2. Checklist:
      1. the rule of the audit and its output are those of the location of E42.6;
      2. the pause is re-entrant;
      3. a finding never raises and never changes a result;
      4. no torch import at module level;
      5. the methods of `ExtensionPoints` for A do not change;
      6. the `try` of the audit covers only its own code, and its handler raises nothing;
      7. no exception object stays in the audit or in an `AuditIssues`.
