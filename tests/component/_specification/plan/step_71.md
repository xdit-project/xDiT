# Step 71: Check runner with `pytest-check`

Plan rules: [plan.md](../plan.md). Stage overview: [stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md).

1. **Type and goal.** `code`. The step adds the function that does the work of the test function for one case that
   reached it (PM10 ([requirements_PM.md](../requirements_PM.md))): it reports the failure reasons from the statuses, compares the outputs of each comparable
   pair, runs all checks before the test fails (PM60), and writes the record of the metrics file.
2. **Prerequisites.** Steps 19 and 20 (`save_outputs()` for the test data, `read_outputs()`), Steps 67, 69 and 70.
   Gate: Step 65 (E65.1-E65.7, E65.9, E65.10; Q71.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/checks.py` (suggested).
   2. `<harness tests>/test_checks_runner.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: TM10 ([requirements_TM.md](../requirements_TM.md)), TM20, TM30, TM35, TM60, TM70, PM40, PM50, PM60,
      PM70.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 7.4 and 9;
      [test_definition_5_1.md](../test_definition_5_1.md): 5.1; [index.md](../index.md) section 4.7.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`checks.md`: 2-4, 6, 7, 12).
   4. Entities: E65.1-E65.7, E65.9 and E65.10 (Step 65).
   5. Design basis: [pytest_integration.md](../pytest_integration.md) section 5 (section 5.3 conflicts with the
      requirements, see E65.10); [prototype_changes.md](../prototype_changes.md) section 2.7.
5. **Answers to single-step questions.**
   1. Q71.1: not answered (asked in Step 65).
6. **Scope and key invariants.**
   1. **Inputs.** The result of the resolver of Step 67 for the case (the comparable pairs and the failure reasons
      from the statuses), the configured output names and tolerances of the case, the configuration directory, the
      metrics root, the run mode, and the values of E65.4. E65.7 gives the signature.
   2. **Deferred checks.** The step reports each failure through the installed `pytest-check` package, so that the
      test runs all checks before it fails and pytest lists every independent reason (PM50, PM60).
   3. **Statuses.** Each failure reason of Step 67.6.4.2 is one reported failure (PM40.1-PM40.4, PM50).
   4. **Outputs.** For each comparable pair (a call and a rank r), the step reads the outputs file of the capture
      of rank r of A and the outputs file of the replay of the inputs of A on rank r of B with `read_outputs()`
      ([instance_a.md](../instance_a.md) section 9), compares them with Step 69, and reports each failure of
      Step 69. A failed read follows E65.9. One pair that fails does not stop the other pairs (PM60). What the step
      reports and records for an output of an edge case follows E65.6.
   5. **Metrics file.** The step builds the record of TM70 (E65.3, E65.5) from all pairs. If the run computed at
      least one metric value, it appends the record with Step 70 before the failure of the test is generated (PM60).
      If the run computed no metric value, it does not touch the metrics file (TM60).
   6. **Report of the values.** TM30 follows E65.10.
   7. **Limits of the step.** The pass caching of PI30 ([requirements_PI.md](../requirements_PI.md)) is Step 72. The fixtures, `test_c` and the command-line
      options are Steps 74-77; this step gets the run mode and the option values as arguments. The step reads no
      rank log and appends nothing to one: the data of the rank logs come from the result of Step 67, so the step
      has no decoder of a line, no status table, no fold and no rule for N ([plan.md](../plan.md) section
      2.5).
7. **Estimated production code lines.** About 115.
8. **Required tests.** The tests make the outputs files with `save_outputs()`. They build the result of the
   resolver directly, in the type of E65.7; they write no rank log, because the step reads none. How a test
   observes the failures that `pytest-check` holds (for example a run inside `pytester`) is the choice of the
   implementing agent.
   1. All checks pass: no failure, and one record with all values is in the metrics file.
   2. A tolerance is exceeded on one rank and met on another rank: one failure that names the rank, and both ranks
      are in the record.
   3. A failure reason from the statuses with metrics inside the tolerances: the case fails, and the record is in
      the file.
   4. Several independent failures (a reason from the statuses, a name of TM20, a tolerance): all are reported.
   5. A run without a metric value: the metrics file is not created, and an existing file keeps its bytes.
   6. The record is in the file when the failure of the test is reported (PM60).
   7. A failed read, as E65.9 defines it, also with `TORCH_FORCE_WEIGHTS_ONLY_LOAD` set to a value that torch reads
      as true ([instance_a.md](../instance_a.md) section 7.4.4).
   8. The report of E65.10 and the answer of Q71.1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_checks_runner.py`, started as the packaging of Step 01
      defines.
   2. Checklist: no check stops the other checks; the record is written before the failure and only with at least
      one metric value; the files are read only with `read_outputs()`; E65.9 and E65.10 are implemented as defined;
      the step has no code of PI30 and no code that reads a rank log.
