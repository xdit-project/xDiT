# Step 53: `terminal.py`: port of the prototype with its tests

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `code`. Put the prototype module
   [terminal.py](../../_prototypes/pytest_integration/terminal.py) into the harness package without a change, with
   all its tests, so that the harness runs a program under a pseudo-terminal with live output and leaves no process
   of the run behind (HL130 ([requirements_HL.md](../requirements_HL.md))).
2. **Prerequisites.** Steps 01 (E01.1, E01.2, E01.5), 02. The step uses no entity and no question of Step 52, so it
   does not wait for Step 52 ([plan.md](../plan.md) section 3.3.5).
3. **Target files.**
   1. `xDiT/tests/component/harness/terminal.py` (suggested).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_terminal.py` (suggested;
      [prototype_changes_new.md](../prototype_changes_new.md), item 3).
4. **Authoritative references.**
   1. Requirements: HL130, TD110 ([requirements_TD.md](../requirements_TD.md)).
   2. Handover notes: [spec_update.md](../../spec_update.md) (`prototype_changes.md`: 5).
   3. Facts: [pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md).
   4. Design basis: [prototype_changes.md](../prototype_changes.md) sections 1.3, 2.13 and 3;
      [pytest_integration.md](../pytest_integration.md) section 1.5; [processes.md](../processes.md) sections 1.2
      and 3.2; the prototype files [terminal.py](../../_prototypes/pytest_integration/terminal.py) and
      [test_terminal.py](../../_prototypes/pytest_integration/terminal_tests/test_terminal.py).
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. The module is a copy of the prototype module: `run_in_pty()`, `DEFAULT_GRACE_PERIOD` (5.0), `DEFAULT_SIZE`,
      and the supervisor side. The harness keeps `run_in_pty()` and the subreaper supervisor, and the tests of
      `terminal_tests/` go with it ([prototype_changes.md](../prototype_changes.md) section 1.3).
   2. The copy keeps every guarantee of the prototype (HL130): one pseudo-terminal as stdout and stderr without
      output processing, stdin `/dev/null`, the signal state of a direct run, the exit status in the `subprocess`
      convention, the child subreaper with `PR_SET_PDEATHSIG`, SIGTERM and then SIGKILL after the grace period for
      all descendants, the cleanup before an exception of the caller propagates, and `OSError` for a program that
      cannot start ([terminal.py:63-80](../../_prototypes/pytest_integration/terminal.py#L63-L80)).
   3. The module imports only the standard library, and it has no relative import and no import of `harness`.
      Reason: `run_in_pty()` starts the supervisor as a script with `python -I <path of the module>`
      ([terminal.py:89](../../_prototypes/pytest_integration/terminal.py#L89-L89),
      [terminal.py:330-332](../../_prototypes/pytest_integration/terminal.py#L330-L332)). In that process the file
      is not a module of the package, and `-I` removes the working directory and `PYTHONPATH` from `sys.path`.
   4. The tests are the 19 test functions of the prototype test file. They differ from the prototype only in the import
      of the module: the import at the top
      ([test_terminal.py:13-15](../../_prototypes/pytest_integration/terminal_tests/test_terminal.py#L13-L15)) and the
      import in the child process of `_start_caller()`
      ([test_terminal.py:104-112](../../_prototypes/pytest_integration/terminal_tests/test_terminal.py#L104-L112)). Both
      import the module of the harness package without `sys.path.insert`: the test session imports `harness` when pytest
      imports `harness.conftest` ([harness_tests.md](../harness_tests.md), section 3.2), and the child process through
      the `PYTHONPATH` that it inherits ([test_definition.md](../test_definition.md), section 1.3.3;
      [prototype_changes_new.md](../prototype_changes_new.md), item 3).
   5. The tests do not put the prototype directory on `sys.path` (E01.5). Reason: the directory holds
      [harness.py](../../_prototypes/pytest_integration/harness.py), which then hides the package `harness`
      ([prototype_changes.md](../prototype_changes.md) section 2.13;
      [pytest_integration.md](../pytest_integration.md) section 1.5).
   6. The limitations of the prototype stay: Linux only, and descendants survive when the supervisor gets SIGKILL
      ([prototype_changes.md](../prototype_changes.md) sections 3.3 and 3.4).
   7. The step does not change the prototype files.
   8. Not in this step: the grace period, a stop interface and the channel of the failure reason (Step 54); the
      console writer of the prototype `harness.py` (Step 75); the call of `run_in_pty()` for a launcher (Step 76).
7. **Estimated production code lines.** About 218 (the prototype module).
8. **Required tests.** The 19 test functions of the prototype test file, with their parameters: the output tests
   (terminal and stdin state, signal state, unchanged bytes, order, live output, large output, last output, output
   of a grandchild, window size, process group, exit status, no descriptor leak, missing program) and the cleanup
   tests (leftover grandchild, daemon after `setsid()` and a double fork, grandchild that ignores SIGTERM, exception
   in the caller, SIGKILL of the caller, SIGKILL of the process group of the caller).
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`: `python -m pytest cpu/test_terminal.py`
      ([harness_tests.md](../harness_tests.md), section 3.3).
   2. Checklist: `harness/terminal.py` has no difference from the prototype module; the test file has all 19 test
      functions with the assertions of the prototype; no test puts the prototype directory on `sys.path`; the tests
      leave no process behind.
