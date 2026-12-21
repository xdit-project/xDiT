# Step 75: Console writer and case selection (port of the prototype `harness.py`)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_7_pytest_integration.md](stage_7_pytest_integration.md).

1. **Type and goal.** `code`. Port the console functions of the prototype
   [harness.py](../../_prototypes/pytest_integration/harness.py) with their tests: `console_writer()`,
   `_capture_suspended()`, `_console_size()` and `run_process()`. Adapt `selected_cases()` to configuration classes.
2. **Prerequisites.** Step 54 (`terminal.py` of the harness: `run_in_pty()`, the default size and the grace period),
   Step 74 (the recognition of the items of the harness). Step 01 (gate, passed: E01.1, E01.2, E01.5) and Step 62
   (gate, passed: E62.1, E62.5, E62.7). Step 73 has no question for this step.
3. **Target files.**
   1. `xDiT/tests/component/harness/console.py` (suggested).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_console_output.py` (suggested;
      [prototype_changes_new.md](../prototype_changes_new.md), item 3).
4. **Authoritative references.**
   1. Requirements: HL130 ([requirements_HL.md](../requirements_HL.md)), TD110 ([requirements_TD.md](../requirements_TD.md)), UC8 ([requirements_UC.md](../requirements_UC.md)).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) section 2.2.3 (the field `cases`).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`prototype_changes.md`: 5).
   4. Design basis: [pytest_integration.md](../pytest_integration.md) sections 3.3, 6 and 7.1;
      [prototype_changes.md](../prototype_changes.md) sections 1.1, 1.2, 2.2, 2.11, 2.13 and 3; the prototype
      [harness.py](../../_prototypes/pytest_integration/harness.py) and
      [test_harness_output.py](../../_prototypes/pytest_integration/harness_output_tests/test_harness_output.py).
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `console_writer(config)` ([harness.py:42-52](../../_prototypes/pytest_integration/harness.py#L42-L52)) returns
      a function that writes bytes to the console at once, past the output capture of pytest: it suspends the
      capture, flushes `sys.stdout` so that text that pytest wrote before comes first, writes the bytes to
      `sys.stdout.buffer` and flushes it. The harness keeps this function
      ([prototype_changes.md](../prototype_changes.md) section 1.2).
   2. `_capture_suspended()`
      ([harness.py:107-112](../../_prototypes/pytest_integration/harness.py#L107-L112)) uses the internal pytest
      function `CaptureManager.global_and_fixture_disabled()`. With `-p no:capture` there is no capture manager and
      nothing to suspend. The internal function is a limitation that stays
      ([prototype_changes.md](../prototype_changes.md) section 3.1;
      [pytest_integration.md](../pytest_integration.md) section 6.2).
   3. `_console_size(config)` ([harness.py:115-122](../../_prototypes/pytest_integration/harness.py#L115-L122)) reads
      the size of the console while the capture is off. If stdout is not a terminal, or the size has a zero, it
      returns the default size of `terminal.py`.
   4. `run_process()` ([harness.py:55-74](../../_prototypes/pytest_integration/harness.py#L55-L74)) runs a command
      through `run_in_pty()` of Step 54 with the console writer and the console size, and returns the exit status.
      It passes on the parameters of `run_in_pty()` that the prototype function passes on: the working directory and
      the grace period.
   5. `selected_cases()` ([harness.py:27-39](../../_prototypes/pytest_integration/harness.py#L27-L39);
      [prototype_changes.md](../prototype_changes.md) section 1.1), adapted:
      1. it returns the case identifiers of the selected cases of one configuration, from `request.session.items`.
         This is the final selection of pytest, after `-k`, `-m`, node IDs, `--deselect` and `--lf`
         ([pytest_integration.md](../pytest_integration.md) sections 3.3 and 7.1; TD110);
      2. it takes the cases of one configuration class, not of one module, and it uses the recognition of Step 74
         (E62.5);
      3. the result has no duplicates and follows the order of `components`
         ([instance_a.md](../instance_a.md) section 2.2.3).
   6. The port has no weaker guarantees for the visibility of the console output than the prototype (HL130;
      [spec_update.md](../../spec_update.md) `prototype_changes.md`: 5). The differences from the prototype are the
      imports from the package `harness`, the adaptation of item 5, and what E01.5 requires: the prototype module
      `harness.py` has the name of the package ([prototype_changes.md](../prototype_changes.md) section 2.13), and
      the prototype test puts the prototype directory on `sys.path`
      ([test_harness_output.py:14-21](../../_prototypes/pytest_integration/harness_output_tests/test_harness_output.py#L14-L21)).
      The port has no `sys.path.insert` ([prototype_changes_new.md](../prototype_changes_new.md), item 3).
   7. All ranks share one pseudo-terminal, so progress bars can mix their `\r` updates. This is a limitation that
      stays ([pytest_integration.md](../pytest_integration.md) section 6.3;
      [prototype_changes.md](../prototype_changes.md) section 3.2).
   8. Not in this step: `run_a()`, `run_b()` and `_run_mock()` of the prototype, which serve the mock processes and
      the shared result files ([prototype_changes.md](../prototype_changes.md) sections 2.2 and 2.11); the header
      line and the start of the launchers (Step 76); `terminal.py` (Steps 53 and 54).
7. **Estimated production code lines.** About 50.
8. **Required tests.**
   1. The port of the six tests of
      [test_harness_output.py](../../_prototypes/pytest_integration/harness_output_tests/test_harness_output.py):
      the stdout text, the stderr text and the terminal size of a program that a fixture runs reach the output of
      the session before the summary line, without a terminal for the default capture, `-s`, `--capture=sys`,
      `--capture=tee-sys` and `-p no:capture`, and in a terminal, where the program sees the size of the console of
      pytest. The inner sessions run in a separate process, as the tests of the prototype do, unless the location of
      E62.7 says otherwise.
   2. `selected_cases()`: a selection with `-k`, with a node ID and with `--deselect`; two configuration classes in
      one module (each gets only its own cases); another test function of the class is not a case; the order of
      `components`; no duplicates.
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `python -m pytest cpu/test_console_output.py` ([harness_tests.md](../harness_tests.md), section 3.3).
   2. Checklist:
      1. a comparison with the prototype file shows only the differences of item 6.6;
      2. all six output tests of the prototype have a port, and none is weaker;
      3. no test and no module imports the prototype module `harness.py` (E01.5).
