# Step 54: `terminal.py`: adaptations

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `code`. Change `harness/terminal.py` only where the definitions of E52.3, E52.4 and E52.7
   need it, correct the code problems of item: 6.7, and keep every guarantee of the prototype ([requirements_HL.md](../requirements_HL.md): HL130).
2. **Prerequisites.** Steps 29 (the tests of `run_torchrun()`, for item: 8.4), 52 (E52.3, E52.4, E52.7), 53.
3. **Target files.**
   1. `xDiT/tests/component/harness/terminal.py` (mandated: [harness_tests.md](../harness_tests.md): 7.2).
   2. `<harness tests>/test_terminal.py` (suggested; location from Step 01).
   3. `<harness tests>/test_instance_runs.py` and `<harness tests>/test_rank_program_a.py`, for item: 6.7.4.
4. **Authoritative references.**
   1. Requirements: HL130, [requirements_TD.md](../requirements_TD.md): TD110, TD140.
   2. Handover notes: [su_prototype_changes.md](../../su_prototype_changes.md): 4-5; [su_processes.md](../../su_processes.md): 22.
   3. The locations of E52.3, E52.4 and E52.7 in the table of Step 52, and [processes_new.md](../processes_new.md): 3 (the grace period).
   4. Design basis: [prototype_changes.md](../prototype_changes.md): 2.3, 2.9;
      [processes.md](../processes.md): 4.5-4.6.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Grace period.** GPU processes need a longer grace period than the 5-second default of the prototype
      (prototype_changes.md: 2.9; processes.md: 4.6).
      The step implements the part of E52.4 that is in `terminal.py`. `run_in_pty()` has the parameter `grace_period`
      ([terminal.py:54-62](../../_prototypes/pytest_integration/terminal.py#L54-L62)), so a caller can give the
      value without a change of the module.
   2. **Stop of the process tree.** The step implements the interface that E52.3 puts into `terminal.py`, if any:
      for example a public function that stops all descendants of the calling process, or a stop handle. The design
      basis says that `run_in_pty()` needs no stop handle (prototype_changes.md: 2.3.2); the definition of E52.3 decides.
   3. **Failure reason.** The step implements the part of E52.7 that needs a change of `run_in_pty()` or of the
      supervisor, if any.
   4. Each change keeps the guarantees of [step_53.md](step_53.md): 6.2 and the rule of step_53.md: 6.3 (HL130;
      su_prototype_changes.md: 5).
   5. If the definitions of E52.3, E52.4 and E52.7 need no change of `terminal.py`, the step has only the corrections of item: 6.7 and the tests of item: 8.5-8.9.
      The implementing agent tells the user.
   6. Not in this step: the use of the interfaces by the launcher (Step 58) and by the configuration fixture
      (Step 76).
   7. **Code problems to correct.** item: 6.7.1-6.7.3 are in the module that Step 53 copies from the prototype, and item: 6.7.4 is in the tests of the process cleanup.
      1. **An exception during the start of the supervisor skips the cleanup.** `run_in_pty()` starts the supervisor with `subprocess.Popen()`, but the `try` block that calls `_stop_supervisor()` starts a few statements later ([terminal.py:88-107](../../harness/terminal.py#L88-L107)). If an exception, for example `KeyboardInterrupt` from Ctrl+C, occurs after `Popen()` made the supervisor process and before this `try` block, `run_in_pty()` raises and does not stop the supervisor. The program and its descendants then stay alive until the program ends or the calling thread ends. This breaks the contract in the docstring: the whole tree is stopped before the exception propagates. Most of this time is inside `Popen()`, where the caller has no `Popen` object yet. Thus a `try` block around `Popen()` is not sufficient ([popen-interrupt-leaks-child.md](../_facts/popen-interrupt-leaks-child.md): facts 2-3, consequence 1).
      2. **The docstring of `run_in_pty()` is wrong about ignored signals.** It says that the program starts with default signal dispositions, "except the ones that the caller ignores" ([terminal.py:66-67](../../harness/terminal.py#L66-L67)). But the program always gets the default dispositions of SIGPIPE and SIGXFSZ, also if the caller ignores them, because the supervisor resets them ([terminal.py:221](../../harness/terminal.py#L221)). This behavior is intended: correct the docstring, not the code.
      3. **A live process can count as dead.** If the main thread of a process ended and another thread still runs, Linux shows the state `Z` for the process. `_live_descendants()` treats each process in this state as dead ([terminal.py:305-313](../../harness/terminal.py#L305-L313)), so `run_in_pty()` can return or raise while the process runs ([zombie-leader-live-threads.md](../_facts/zombie-leader-live-threads.md): facts 1-3). This breaks the contract in the docstring: the program and all its descendants are dead. The correction treats a process as dead only by the rule of zombie-leader-live-threads.md: consequence 1. `_alive()` of `test_terminal.py` has the same defect and gets the same correction. The docstring of `_forward_output()` must agree with the corrected behavior.
      4. **Two checks of the process cleanup in the tests can miss a live process.**
         1. `is_alive()` of `test_instance_runs.py` handles the disappearance of a thread outside the loop over the threads ([test_instance_runs.py:35-45](../../harness/harness_tests/cpu/test_instance_runs.py#L35-L45)). If a thread ends between the list of the threads and the read of its `stat` file, the function returns false and does not check the remaining threads, although one of them can still run. The correction skips only the thread that disappeared, and returns false without a check of all threads only if the directory of the process disappeared. The correction of `_alive()` in item: 6.7.3 must not copy this defect.
         2. `find_marked_pids()` of `test_rank_program_a.py` skips a thread after each `OSError` ([test_rank_program_a.py:69-86](../../harness/harness_tests/cpu/test_rank_program_a.py#L69-L86)), so a live process whose environment it cannot read counts as absent. The correction skips only a thread that ended and a process of another user. Each other error makes the test fail. The control process of the test shows only that the search finds this one process. It does not show that the search finds each rank and its descendants ([environ-marker-search.md](../_facts/environ-marker-search.md)).
7. **Estimated production code lines.** A few to about 80: a few lines or more for item: 6.7.1, depending on its design, a few lines for item: 6.7.3, about 30 to 50 for a stop interface, about 15 to 30 for a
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
   4. The tests of `run_torchrun()` ([step_29.md](step_29.md): 8.3, 8.6-8.7, 8.9) pass with the changed module.
   5. For item: 6.7.1: if a signal handler raises an exception during the start of the supervisor, the program and its descendants are dead when `run_in_pty()` raises. The test covers a signal inside `Popen()` after the supervisor process exists, and a signal after `Popen()` returned.
   6. For item: 6.7.3: a descendant whose main thread ended and whose other thread still runs is dead when `run_in_pty()` returns.
   7. A descendant that is alive when the program ends gets SIGTERM before SIGKILL: it handles SIGTERM, writes a file and ends, and the file exists when `run_in_pty()` returns.
   8. Behavior of `run_in_pty()` and of the supervisor:
      1. The program gets the given `env` and starts in the given `cwd`.
      2. stdin of the program is `/dev/null`, also if stdin of the caller is open and has data.
      3. During a stop, a process that writes more than the terminal buffer holds is not blocked: it finishes its writes and its own shutdown before the grace period ends.
      4. If the supervisor gets SIGKILL while a descendant holds the terminal open, `run_in_pty()` raises `RuntimeError` and does not wait for the end of the descendant. The test stops the descendant itself.
      5. If the parent of the supervisor is already dead when the supervisor starts, the supervisor does not start the program.
      6. The program does not inherit the status pipe: its only inherited descriptors are 0, 1 and 2.
   9. For item: 6.7.4.1: `is_alive()` returns true for a process whose list of threads has, in this order, a main thread that ended, a thread that disappears before the read of its `stat` file, and a live thread. The test controls the list and the reads.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_terminal.py <harness tests>/test_instance_runs.py <harness tests>/test_rank_program_a.py`, from the directory and with the import mechanism
      of E01.1.
   2. Checklist: each change maps to a location of E52.3, E52.4 or E52.7, or to item: 6.7; no guarantee of the prototype is weaker;
      the module imports only the standard library.
