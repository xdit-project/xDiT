# Step 24: `ExtensionPoints` base class

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement `harness/extension_points.py` with the class `ExtensionPoints`: one method for
   each extension point, with the behavior of A. Create `harness/support.py` with the class `SupportFacts` only
   (the candidate of E23.2; the location of E23.2 decides).
2. **Prerequisites.** Steps 07 (`ListsOfA`), 14 (`RankInput`) and 23 (gate: E23.1, E23.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/extension_points.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness/support.py` (mandated: instance_a.md section 2.3). This step creates the file with
      the class `SupportFacts` only, if the location of E23.2 confirms the candidate of E23.2.2.2.
   3. `<harness tests>/test_extension_points.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: IA10 ([requirements_IA.md](../requirements_IA.md)), IB10 ([requirements_IB.md](../requirements_IB.md)), RL80 ([requirements_RL.md](../requirements_RL.md)), RL100, RL120, HL100 ([requirements_HL.md](../requirements_HL.md)).
   2. Up-to-date specification: instance_a.md sections 2.3, 2.4 and 6.4.6; [index.md](../index.md) section 3.2.8; the
      locations of E23.1 and E23.2 in the table of Step 23.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 13 and 14;
      `harness_tests.md (new file)`: 17).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `ExtensionPoints.__init__(self, rank_input: RankInput)` stores `self._rank_input = rank_input` (instance_a.md
      section 2.4.1).
   2. The class has one method for each row of the table of instance_a.md section 2.4.1, with the signature of the
      row and the behavior of the column "A":
      1. `process_setup()`: nothing.
      2. `pre_build_support_reasons(actual, facts) -> list[str]`: returns `[]`.
      3. `support_reasons(config, facts) -> list[str]`: returns `[]`.
      4. `after_load(runner)`: nothing.
      5. `model_execution_context()`: returns `contextlib.nullcontext()`.
      6. `pause_audit()`: returns `contextlib.nullcontext()`.
      7. `after_run_shared(rank) -> tuple[object, object]`: returns `(None, None)`.
      8. `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases) -> ListsOfA`:
         returns `ListsOfA([], {}, [])`.
      9. `dumped_call_settled(call_id: str, paths: tuple[str, ...]) -> None`: nothing.
      10. `cast_inputs_of_a(args, kwargs) -> tuple[tuple, dict]`: returns `(args, kwargs)`.
   3. If the location of E23.1 adds an extension point, the class also has its method, with the behavior of A that the
      location gives.
   4. The docstring of each method states the contract for B (instance_a.md section 2.4.1). Its content comes from the
      columns "Place" and "B" of the row of the method. The outdated `instance_b.md` is not a source of these texts.
   5. The class has no check of the instance (instance_a.md section 2.4.1: "the shared program has no checks of the
      instance").
   6. `support.py` holds the frozen dataclass `SupportFacts` with exactly the fields of the location of E23.2. Reasons:
      `extension_points.py` depends on `support.py` for this class (instance_a.md section 2.3), and Step 43 adds the
      functions of `support.py` without a change of the class. If the location of E23.2 gives another way to get the
      type, this step follows it.
   7. Imports: `extension_points.py` imports `rank_input.py`, `replay_lists.py` and `support.py`, and no torch and no
      xfuser at module level (instance_a.md sections 2.3 and 2.3.3). `support.py` imports no torch, no xfuser, no
      rank log and no pytest (instance_a.md section 2.3).
   8. This step does not implement: `InstanceB` (Steps 34, 35, 38 and 39); the functions
      `pre_build_unsupported_reasons()` and `unsupported_reasons()` of `support.py` and the facts functions of
      `xdit_runner.py` (Step 43); the calls of `pre_build_support_reasons()` and `support_reasons()` (Step 43, at the
      two places that Step 28 holds); the calls of the other extension points (Steps 25-28).
7. **Estimated production code lines.** About 60: about 45 for `extension_points.py`, and about 15 for `SupportFacts`
   (this part depends on the location of E23.2).
8. **Required tests.**
   1. Each method of `ExtensionPoints(rank_input)` gives the result of item 6.2. `cast_inputs_of_a(args, kwargs)`
      returns the same two objects. The two context managers enter and exit, and `pause_audit()` works when it is
      entered inside itself.
   2. In a fresh interpreter, `import harness.extension_points` leaves `sys.modules` without `torch`, without `xfuser`
      and without their submodules (instance_a.md section 2.3.3). The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md), section 2.5).
   3. If this step creates `support.py` (item 3.2): in a fresh interpreter, `import harness.support` leaves
      `sys.modules` without `torch`, `xfuser` and `pytest` ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 17; instance_a.md sections 2.3 and 2.3.4). The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md), section 2.5).
   4. If this step creates `support.py` (item 3.2): `SupportFacts` is frozen, and it has the fields of the location of
      E23.2. Otherwise, the test of the class is in the step that the location of E23.2 names for the class.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_extension_points.py`.
   2. Checklist:
      1. Each method name, parameter list and result agrees with the table of instance_a.md section 2.4.1 and with
         the location of E23.1.
      2. If this step creates `support.py`: `SupportFacts` agrees with the location of E23.2, and `support.py` holds
         nothing else.
      3. The import tests run in a fresh interpreter.
