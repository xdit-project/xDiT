# Step 34: `InstanceB` process setup (rank side)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `code`. The step creates `harness/instance_b.py` with `InstanceB(ExtensionPoints)`, its
   `__init__()` and its `process_setup()`.
2. **Prerequisites.** Steps 14, 24, 28 and 33 (`REFERENCE_DTYPES`). Gate: Step 32 (E32.2, E32.3; Q34.1, Q34.2). Step 23 for E23.3. Step
   17 for E17.8 (item: 8.4 starts a rank as the tests of Step 28 do). Step 01 for E01.1 and E01.2 (the packaging and
   the location of the tests).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3;
      [test_definition_1.md](../test_definition_1.md): 1.3).
   2. `xDiT/tests/component/harness/instance_rank.py` (mandated: instance_a_2_3.md: 2.3),
      only for the object of B of item: 6.5.
   3. `xDiT/tests/component/harness/reference_dtype.py` (mandated: [instance_b_new.md](../instance_b_new.md): 3.2), only for `read_reference()`.
   4. `<harness tests>/test_instance_b_setup.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements_IB.md](../requirements_IB.md): IB10.1, IB10.4, [requirements_HL.md](../requirements_HL.md): HL40.
   2. Up-to-date specification: [instance_a_2_2.md](../instance_a_2_2.md): 2.2.3, instance_a_2_3.md: 2.3, 2.3.3, [instance_a_2_4.md](../instance_a_2_4.md): 2.4.1-2.4.2, [instance_a_2_6.md](../instance_a_2_6.md): 2.6.1.3-2.6.1.4, [instance_a_2_7.md](../instance_a_2_7.md): 2.7.1-2.7.2, [instance_a_3_1.md](../instance_a_3_1.md): 3.1.
   3. Handover notes: [su_instance_b.md](../../su_instance_b.md): 13;
      [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 17.
   4. Gate locations: E32.2, E32.3 ([step_32.md](step_32.md): 6); E23.3 (Step 23); E17.8 (Step 17); E01.1, E01.2 (Step 01).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q34.1: B does nothing about the `allow_tf32 = True` of VDN-H3 in version 1, and xDiT does not change (User's decision). It is future work: [future_work/index_new.md](../future_work/index_new.md): 4.
   2. Q34.2: `ValueError`, for each `reference` that breaks a rule, also for a value of a wrong type (instance_b_new.md: 3.2.3).
6. **Scope and key invariants.**
   1. `harness/instance_b.py` holds `InstanceB(ExtensionPoints)`. The module imports no torch and no xfuser at
      module level, and the modules that it imports at module level do not import them
      (instance_a_2_3.md: 2.3, 2.3.3;
      su_instance_b.md: 13).
   2. `InstanceB.__init__(rank_input)` calls `ExtensionPoints.__init__()`, which stores `self._rank_input`
      (instance_a_2_4.md: 2.4.1). Then it validates the inner fields of
      `rank_input.reference` with `read_reference()`, which holds the rules of the location of E32.3
      (instance_a_2_2.md: 2.2.3). Q34.2 gives the exception.
   3. `process_setup()` is the first step of phase=initialization
      (instance_a_2_4.md: 2.4.1, instance_a_3_1.md: 3.1). It does these steps in this order:
      1. It blocks the vendor packages (IB10.4), with the list, the mechanism and the check for a package that is
         already loaded, as the location of E32.2 defines them.
      2. It imports torch. No import of torch comes before item: 6.3.1
         (instance_a_2_3.md: 2.3.3).
      3. If the reference dtype is fp32, it sets `torch.backends.cuda.matmul.allow_tf32 = False`,
         `torch.backends.cudnn.allow_tf32 = False` and `torch.set_float32_matmul_precision("highest")` (IB10.1).
         For another reference dtype, it sets none of the three (IB10.1 gives them for fp32 only).
   4. An exception of `process_setup()` ends the rank (instance_a_2_4.md: 2.4.2).
   5. `instance_rank.py` makes `InstanceB(rank_input)` in B
      (instance_a_2_4.md: 2.4.1). Step 28 makes only the object of A. This step adds the
      object of B to `instance_rank.py`, at the place and with
      the handling of an exception of `InstanceB.__init__()` that the location of E23.3 gives. It also adds the import of
      `harness.instance_b` to `instance_rank.py`, at module level (instance_a_2_3.md: 2.3.3).
   6. The step does not implement: `pre_build_support_reasons()` and `support_reasons()` (IB80, Step 43; until
      then they return `[]` as in the base class), `after_load()` (Step 35), `model_execution_context()`,
      `pause_audit()`, `open_audit_issues()` and `close_audit_issues()` (Step 45), `after_run_shared()`, `lists_of_a()` and `dumped_call_settled()` (Step 38), and
      `cast_inputs_of_a()` (Step 39).
7. **Estimated production code lines.** About 60 (`InstanceB.__init__()` with the validation: about 25;
   `process_setup()`: about 25; the object of B in `instance_rank.py`: about 10).
8. **Required tests.**
   1. In a separate interpreter: after `import harness.instance_b`, `sys.modules` has no `torch` and no `xfuser`
      module and none of their submodules (instance_a_2_3.md: 2.3.3). The same check for
      `import harness.instance_rank` still passes, and `sys.modules` then has `harness.instance_b`. The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md): 2.5).
   2. `InstanceB.__init__()`: a valid `reference` for each reference dtype of
      [test_definition_4.md](../test_definition_4.md): 4.1, and each invalid `reference` that the rules of the
      location of E32.3 name.
   3. `process_setup()`, each case in its own subprocess:
      1. `sys.modules` has no `torch` before the call and has it after the call.
      2. After the call, an import of each blocked package has the effect that the location of E32.2 defines,
         and a package outside the list is importable. If `sys.modules` has a value other than `None` for a
         package of the list before the call, the call raises `RuntimeError` with the name of the package, and it blocks no package. If it
         has `None` for a package of the list before the call, the call raises no error, and the package stays blocked.
      3. For the reference dtype `"float32"`, the three settings of item: 6.3.3 have their values after the call.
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
      4. Q34.1 and Q34.2 have answers in item: 5, and the code follows them.
      5. No IB80 code in this step.
