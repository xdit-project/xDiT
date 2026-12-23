# Step 21: xDiT runner adapter and factory loader

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement `harness/xdit_runner.py` with the logging setup, `load_factory()`,
   `parse_flags()`, `build_runner()` and `load_model()`, without the support facts (Step 43).
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (package skeleton), Step 17 (gate: Q21.1 and Q21.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/xdit_runner.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_xdit_runner.py` (suggested; [harness_tests.md](../harness_tests.md): 2.1.1).
4. **Authoritative references.**
   1. Requirements: [requirements_HL.md](../requirements_HL.md): HL20, HL100, HL140, [requirements_TD.md](../requirements_TD.md): TD50.
   2. Up-to-date specification: [test_definition_3_1.md](../test_definition_3_1.md): 3.1.7;
      [instance_a_2_2.md](../instance_a_2_2.md): 2.2.6, instance_a_2_3.md: 2.3, [instance_a_3_1.md](../instance_a_3_1.md): 3.1, [instance_a_3_2.md](../instance_a_3_2.md): 3.2, [instance_a_3_3.md](../instance_a_3_3.md): 3.3.1, [instance_a_4.md](../instance_a_4.md): 4.2.
   3. [su_xdit_changes.md](../../su_xdit_changes.md): 7; [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 11.
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q21.1: `setup_logging(spec: str | None) -> None` of `xdit_runner.py`. `spec` is the value of `XDITTEST_RUNNER_FACTORY`, or
      `None` if the variable is not set (instance_a_3_1.md: 3.1.2).
   2. Q21.2: `ValueError` for a `spec` that does not have exactly one `:`, also for `""`, and `TypeError` for a target that is not
      callable (instance_a_2_2.md: 2.2.6.2).
6. **Scope and key invariants.**
   1. `setup_logging(spec: str | None) -> None` (instance_a_3_1.md: 3.1.2): when `spec` is `None`,
      the function calls `setup_logging()` of the xDiT runner. For each other value, also `""`, it calls
      `logging.basicConfig(level=logging.INFO)` directly. The module does not read `XDITTEST_RUNNER_FACTORY`: `instance_rank.py` reads it (instance_a_2_2.md: 2.2.6.2) and gives its value to this function and to `load_factory()`.
   2. `load_factory(spec: str | None)` (instance_a_2_2.md: 2.2.6.2) returns `xFuserModelRunner` of `xfuser.runner` when
      `spec is None`. Otherwise it raises `ValueError` for a `spec` without exactly one `:` (also `""`), for an empty or relative module name and for an
      empty qualified name. Then it imports the module, walks `.split(".")` of the qualified name with
      `getattr()`, and raises `TypeError` for a target that is not callable. An exception of the import or of `getattr()` leaves the function unchanged.
   3. `parse_flags(flags)` (instance_a_3_2.md: 3.2.2; TD50) returns
      `xFuserArgs.add_runner_args(FlexibleArgumentParser(description="xFuser Arguments")).parse_args(flags)`. An
      error of the flags leaves as the `SystemExit` of argparse (instance_a_3_2.md: 3.2.3).
   4. `build_runner(namespace, factory=None)` (instance_a_3_3.md: 3.3.1) uses `xFuserModelRunner` when `factory` is `None`,
      calls `factory(vars(namespace))`, then calls `runner.print_args(vars(namespace))`, and returns the runner.
      It does not read `XDITTEST_RUNNER_FACTORY` (instance_a_2_2.md: 2.2.6.2; HL100).
   5. `load_model()` (instance_a_4.md: 4.2) does `input_args = runner.preprocess_args(vars(namespace))` and
      `runner.initialize(input_args)`. The rank keeps `input_args` for `runner.run(input_args)`, so the function
      gets the runner and the namespace and returns `input_args`.
   6. No import of `xfuser.runner` at module level. Only the default path of item: 6.1, `load_factory(None)` and
      `build_runner()` with `factory` `None` import it, inside the function. `parse_flags()` imports
      `FlexibleArgumentParser` and `xFuserArgs` from `xfuser.config.args`, where `xfuser.runner` also gets them
      ([runner.py:28](../../../../xfuser/runner.py#L28-L28)). Reason: with a custom factory, the rank program
      must not import `xfuser.runner`, which changes `os.environ` when `RANK` is absent or empty
      (instance_a_3_1.md: 3.1.2).
   7. The module uses neither the rank log nor pytest (instance_a_2_3.md: 2.3, 2.3.4;
      HL100).
   8. Not in this step: `support_facts()`, `pre_build_support_facts()` and the import of `support.py` (Step 43);
      the calls of these functions in `instance_rank.py` (Step 43, at the two places that Step 28 holds).
7. **Estimated production code lines.** About 60.
8. **Required tests.**
   1. `load_factory()`: `pkg.mod:Factory` and a nested qualified name return the object; an empty module name
      (`:F`), a relative module name (`.mod:F`), an empty qualified name (`pkg.mod:`), `""`,
      a `spec` without `:` and a `spec` with two `:` raise `ValueError`; a target that is not callable raises `TypeError`; `None` returns
      `xFuserModelRunner`. The test of `None` runs in a child process or with `RANK` temporarily set to `"0"`, because the import of
      `xfuser.runner` changes `os.environ` when `RANK` is absent or empty.
   2. `parse_flags()`: valid flags of the xDiT runner give a namespace; `--help` raises `SystemExit(0)`; an
      unknown flag raises `SystemExit(2)`.
   3. `build_runner()` and `load_model()` with a recording stub factory: `factory(vars(namespace))`, then
      `print_args(vars(namespace))`; `preprocess_args(vars(namespace))`, then `initialize(input_args)` with its
      result; `load_model()` returns `input_args`.
   4. `setup_logging()`: `None` calls `setup_logging()` of the xDiT runner; `""` and a name of a factory do not call it and call `logging.basicConfig(level=logging.INFO)`. The test uses test doubles for both functions. The part with `None` imports `xfuser.runner`, so it runs as the test of `None` in item: 8.1.
   5. In a fresh interpreter, started with an environment without `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT`: `import harness.xdit_runner`, `setup_logging("<module>:<name>")`,
      `load_factory("<module>:<name>")` of a test module, and `parse_flags([...])` leave `xfuser.runner` out of
      `sys.modules`, and `os.environ` still has none of these variables. The import of `xfuser.runner` sets them ([runner.py:18-22](../../../../xfuser/runner.py#L18-L22)).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest cpu/test_xdit_runner.py`, started in `xDiT/tests/component/harness/harness_tests/` (harness_tests.md: 3.3.1).
   2. Checklist:
      1. each function is as instance_a_2_2.md: 2.2.6.2, instance_a_3_1.md: 3.1.2, instance_a_3_2.md: 3.2.2, instance_a_3_3.md: 3.3.1, instance_a_4.md: 4.2 give
         it;
      2. no module-level import of `xfuser.runner`;
      3. no read of `os.environ`;
      4. no rank-log or pytest import;
      5. the module has no code of the support check.
