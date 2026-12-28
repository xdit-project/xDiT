# Step 58: Launcher entrypoint

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `code`. Implement the launcher process of one instance: it uses Steps 54-57 to check the
   input, start torchrun, enforce the deadlines, stop the instance, process the rank logs, and report its own
   failures ([requirements_TD.md](../requirements_TD.md): TD110, TD140).
2. **Prerequisites.** Steps 01 (E01.1), 13 (E13.3, E13.5), 15 (the mock ranks of the tests write rank logs), 23
   (E23.6), 29, 52 (E52.1-E52.9), 53, 54, 55, 56, 57. The step does not need the rank program (Steps 21-28 and
   33-39): its tests replace torchrun.
3. **Target files.**
   1. `xDiT/tests/component/harness/launcher.py` (design basis: [processes.md](../processes.md): 1.3,
      `python -m harness.launcher`).
   2. `<harness tests>/test_launcher.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements_HL.md](../requirements_HL.md): HL120, HL130, TD100, TD110, TD120, TD125, TD130, TD140,
      TD150, [requirements_RL.md](../requirements_RL.md): RL10, RL130.
   2. Up-to-date specification: [index.md](../index.md): 3.2.4, 4.4;
      [instance_a_2_1.md](../instance_a_2_1.md): 2.1.1, [instance_a_2_2.md](../instance_a_2_2.md): 2.2.1, [instance_a_2_7.md](../instance_a_2_7.md): 2.7.4, [instance_a_8.md](../instance_a_8.md): 8.5.
   3. Handover notes: [su_processes.md](../../su_processes.md): 11-14, 22; [su_pytest_integration.md](../../su_pytest_integration.md): 10; [su_prototype_changes.md](../../su_prototype_changes.md): 4-5.
   4. The locations of E52.1-E52.9 in the table of Step 52, of E01.1 in the table of Step 01, of E13.3 and E13.5 in
      the table of Step 13, and of E23.6 in the table of Step 23.
   5. Design basis: processes.md: 1.2-1.4, 2, 3.2, 4;
      [prototype_changes.md](../prototype_changes.md): 2.1, 2.3.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Sequence** (index.md: 4.4):
      1. decode the launcher input (E52.1, E52.2; the strictness of the decode follows E13.5, and `ensure_ascii`
         follows E13.3);
      2. run the checks and steps of Step 55;
      3. print the torchrun command ([processes_new.md](../processes_new.md): 2);
      4. start torchrun with N ranks as a child process (processes.md: 4.1), with
         `/dev/null` as stdin of the ranks (processes.md: 3.2) and with the import path that E01.1 defines for the ranks;
      5. until torchrun ends: read the rank logs and ask the monitor of Step 56, with the interval of E52.6
         (TD110);
      6. on a missed deadline: print the warning message (TD110; E52.9) and stop the instance and all its
         descendant processes (E52.3, E52.4);
      7. when the instance ended as E52.3 defines: run Step 57 with N, the cases and the way the instance ended;
      8. exit.
   2. **Way the instance ended.** A missed deadline for which the launcher stopped the instance gives HANGED with a
      reason that names the deadline. Every other end gives the exit code or the signal of torchrun as the reason of
      a possible CRASHED (TD120.2.1; E52.9). Step 57 decides from the rank logs if the end is a normal end
      (TD120.3) or an UNSUPPORTED instance (TD120.1).
   3. **After `finished=true`.** The loop of item: 6.1.5 runs until torchrun ends. Thus a rank that does not exit
      after `finished=true` is stopped after the deadline of TD100.4, and the end is still a normal end when all N
      rank logs have `finished=true` (su_processes.md: 14.1-14.2).
   4. **Exit code (TD140).** The launcher exits with 0 when it worked, also after a crash, a hang or an UNSUPPORTED
      instance. It exits with a nonzero code for an error of Step 55 and for a world-size defect of RL10. The
      location of E52.5 gives the other cases.
   5. **Reason.** For a nonzero exit, the launcher prints the reason to stderr (TD140) and gives it to the channel
      of E52.7.
   6. **Environment.** The launcher sets the variables of TD130 for itself, so torchrun and the ranks inherit them.
   7. **Stop of the instance.** The launcher uses the interface that E52.3 defines (code of Step 54, if E52.3 puts
      it into `terminal.py`). The guarantees for the child processes are not weaker than those of the prototype
      (HL130).
   8. Implementation need: the tests replace the start of torchrun with a script that writes rank logs as ranks do.
      The code has a seam for this that the command line of the launcher does not offer. Rationale: the command of
      processes_new.md: 1 stays the only command that the launcher process
      starts for a user.
   9. Not in this step: the rank program; the call of the launcher by the configuration fixture and the header line
      (Step 76); the tests with the real torchrun and the fake runner (Steps 59 and 60).
   10. **Defaults of the deadlines.** If the location of E52.2 gives the launcher the replacement of a `None`
       deadline, this step holds the table of the twelve defaults of [test_definition_6.md](../test_definition_6.md): 6.1 and applies it in the decode of item: 6.1.1. Otherwise Step 63 holds the table, and this step
       requires six values.
7. **Estimated production code lines.** About 140, and about 15 more if item: 6.10 gives this step the table.
8. **Required tests.** Each test runs the launcher with mock ranks in place of torchrun.
   1. Normal end: exit 0, and no record of the launcher.
   2. Crash: a mock that exits with a nonzero status without `finished=true`, and one that a signal kills: exit 0,
      the instance-level CRASHED has the exit code or the signal, and a case without a record gets FAILED_TO_START
      (TD120.2.3).
   3. Hang: the warning message, the stop of the mock with a grandchild and with a process that ignores SIGTERM
      (SIGKILL after the grace period), HANGED with the name of the deadline, exit 0, and no process of the instance
      left.
   4. A mock that writes `finished=true` in all rank logs and does not exit: the launcher stops it after
      `since_last_record`, appends nothing, and exits with 0.
   5. A mock rank that writes the instance-level UNSUPPORTED: the records of TD120.1, and exit 0.
   6. Nonzero exits with the reason on stderr and on the channel of E52.7: an error of Step 55, a rank log that
      exists, and a world-size defect. For a TD125 defect, a torchrun that cannot start and a failure after
      torchrun started: the result that the location of E52.5 defines.
   7. The printed command.
   8. The invariant of E52.3: a mock rank that stays alive after its parent ends does not write after the launcher
      started Step 57.
   9. TD130 through the process: when the environment of the launcher does not define the variables, the mock ranks
      of A get `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` and no `PYTORCH_ALLOC_CONF`, and the mock ranks of B get both
      variables; a value that the environment of the launcher defines reaches the mock ranks without a change. The
      test removes `HSA_DISABLE_COREDUMP_ON_EXCEPTION` from the environment that it gives to the launcher, because
      [conftest.py](../../harness/conftest.py) sets the variable for the pytest process.
   10. If item: 6.10 gives this step the table of the defaults: the twelve values of
       test_definition_6.md: 6.1, and a `None` deadline of A and of B gets its default.
   11. The grace period: with `PET_SHUTDOWN_TIMEOUT=40` in the environment, the stop of the instance (item: 6.7) gets a grace period of 52 seconds. The test checks this value and does not wait 52 seconds.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_launcher.py`, from the directory and with the import mechanism
      of E01.1.
   2. Checklist: each behavior of E52.1-E52.9 follows its location; exit 0 for normal, crashed, hanged and
      unsupported instances, and a nonzero exit only for the cases of TD140 and E52.5; the module has no parser of
      rank logs and no status table; the tests leave no process behind.
