# Step 54: `terminal.py`: adaptations

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `code`. Change `harness/terminal.py` only where the definitions of E52.3, E52.4 and E52.7
   need it, and keep every guarantee of the prototype (HL130 ([requirements_HL.md](../requirements_HL.md))).
2. **Prerequisites.** Steps 52 (E52.3, E52.4, E52.7), 53.
3. **Target files.**
   1. `xDiT/tests/component/harness/terminal.py` (suggested).
   2. `<harness tests>/test_terminal.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL130, TD110 ([requirements_TD.md](../requirements_TD.md)), TD140.
   2. Handover notes: [spec_update.md](../../spec_update.md) (`prototype_changes.md`: 4, 5; `processes.md`: 22).
   3. The locations of E52.3, E52.4 and E52.7 in the table of Step 52.
   4. Design basis: [prototype_changes.md](../prototype_changes.md) sections 2.3 and 2.9;
      [processes.md](../processes.md) sections 4.5 and 4.6.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Grace period.** GPU processes need a longer grace period than the 5-second default of the prototype
      ([prototype_changes.md](../prototype_changes.md) section 2.9; [processes.md](../processes.md) section 4.6).
      The step implements the part of E52.4 that is in `terminal.py`. `run_in_pty()` has the parameter `grace_period`
      ([terminal.py:54-62](../../_prototypes/pytest_integration/terminal.py#L54-L62)), so a caller can give the
      value without a change of the module.
   2. **Stop of the process tree.** The step implements the interface that E52.3 puts into `terminal.py`, if any:
      for example a public function that stops all descendants of the calling process, or a stop handle. The design
      basis says that `run_in_pty()` needs no stop handle ([prototype_changes.md](../prototype_changes.md) section
      2.3.2); the definition of E52.3 decides.
   3. **Failure reason.** The step implements the part of E52.7 that needs a change of `run_in_pty()` or of the
      supervisor, if any.
   4. Each change keeps the guarantees of [step_53.md](step_53.md): 6.2 and the rule of step_53.md: 6.3 (HL130;
      [spec_update.md](../../spec_update.md) `prototype_changes.md`: 5).
   5. If the definitions of E52.3, E52.4 and E52.7 need no change of `terminal.py`, the step has no code. The
      implementing agent tells the user and proposes to close the step as "not needed".
   6. Not in this step: the use of the interfaces by the launcher (Step 58) and by the configuration fixture
      (Step 76).
7. **Estimated production code lines.** 0 to about 80: about 30 to 50 for a stop interface, about 15 to 30 for a
   reason channel through the supervisor, and a few lines for the grace period.
8. **Required tests.**
   1. All tests of Step 53 pass with their assertions. One exception: if `DEFAULT_GRACE_PERIOD` changes, the test of
      the grandchild that ignores SIGTERM keeps an upper limit that proves that the parameter reached the supervisor.
      The prototype uses `DEFAULT_GRACE_PERIOD` as that limit
      ([test_terminal.py:272](../../_prototypes/pytest_integration/terminal_tests/test_terminal.py#L272-L272)).
   2. For a stop interface: it stops a program with a grandchild, a daemon after `setsid()` and a double fork, and a
      process that ignores SIGTERM (SIGKILL after the grace period), and it returns only when none is left.
   3. For a reason channel: the caller gets the reason of a program that exits with a nonzero status, separate from
      the output of the program, and the output on the pseudo-terminal stays complete.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_terminal.py`, from the directory and with the import mechanism
      of E01.1.
   2. Checklist: each change maps to a location of E52.3, E52.4 or E52.7; no guarantee of the prototype is weaker;
      the module imports only the standard library.
