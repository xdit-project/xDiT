# Step 29: torchrun command builder and milestone driver

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement the pure builder of the torchrun command of an instance (the argument list and
   the `$` escape of the rank input), the function that gives the grace period of a stop, the print of the command, and the milestone driver: a script that builds the rank
   input of A for one configuration and starts torchrun directly, with a time limit.
2. **Prerequisites.** Steps 01 (E01.1, E01.4), 05 (`ci_shared.py`), 08 (the merged xDiT settings and the forced
   settings of layer 2), 13 (E13.6: the text form of `to_json()`), 14 (`RankInput`), 22 (`free_port()`), 23 (gate: E23.6,
   Q29.1-Q29.8, and the answer to Q31.1 in [step_31.md](step_31.md): 8) and 53 (`harness/terminal.py`). Step 53 must be done before this step can start. The code of this step does not import `instance_rank.py`; a run of the driver needs Step 28.
3. **Target files.**
   1. `xDiT/tests/component/harness/torchrun_command.py` (mandated: [processes_new.md](../processes_new.md): 1).
   2. `xDiT/tests/component/harness/_temp/milestone_driver.py` (mandated: [harness_tests.md](../harness_tests.md): 4.1): the driver, with only the content that harness_tests.md: 4.2 permits. The code that the permanent tests use is in item: 3.5.
   3. `<harness tests>/test_torchrun_command.py` (suggested; location from Step 01).
   4. `<harness tests>/test_instance_runs.py` (suggested; location from Step 01).
   5. `xDiT/tests/component/harness/testing/instance_runs.py` (mandated: harness_tests.md: 7): the permanent module of E23.6.2.3, with the code that builds the rank input of A, and the code that runs torchrun with a time limit and
      stops it.
4. **Authoritative references.**
   1. Requirements: [requirements_HL.md](../requirements_HL.md): HL120, [requirements_TD.md](../requirements_TD.md): TD50, TD90, [requirements_RL.md](../requirements_RL.md): RL10.
   2. Up-to-date specification: [instance_a_2_1.md](../instance_a_2_1.md): 2.1.1, [instance_a_2_2.md](../instance_a_2_2.md): 2.2, [instance_a_7_4.md](../instance_a_7_4.md): 7.4.5;
      [test_definition_2_1.md](../test_definition_2_1.md): 2.1, [test_definition_3_1.md](../test_definition_3_1.md): 3.1.5.5, 3.1.6 and [test_definition_3_2.md](../test_definition_3_2.md): 3.2; [index.md](../index.md): 2.2.3; processes_new.md: 1-3; harness_tests.md: 4, 7; the location of E23.6 in the table of Step 23; the locations of E01.1 and E01.4 in the table of
      Step 01; the location of E13.6 in the table of Step 13.
   3. Handover notes: [su_processes.md](../../su_processes.md): 9.4, 16, 21;
      [su_xdit_changes.md](../../su_xdit_changes.md): 6; [future_work/ci_refactoring.md](../future_work/ci_refactoring.md): 1.3-1.4, 2.4-2.5.
   4. Facts: [torchrun-macros-substitute.md](../_facts/torchrun-macros-substitute.md); [torchrun-signals-rank-cleanup.md](../_facts/torchrun-signals-rank-cleanup.md).
   5. Design basis: [processes.md](../processes.md): 1.4-1.5 (torchrun with the options of the xDiT CLI
      and a module of the harness in place of `xfuser.runner`). For the module name, processes_new.md: 1 applies: `harness.instance_rank`.
5. **Answers to single-step questions.**
   1. Q29.1: As a script, with the commands of harness_tests.md: 4.3: `python harness/_temp/milestone_driver.py A`.
   2. Q29.2: harness_tests.md: 7.3.4. In this step, the driver permits only the instance `A`; Step 40 adds `B`.
   3. Q29.3: harness_tests.md: 7.3.4.3. All flags of the flag builder go to the ranks, because the entry has no torchrun option in `args`. With Python assertions enabled, xDiT stops a run whose N does not match the parallel degrees ([config.py:262-264](../../../../xfuser/config/config.py#L262-L264)).
   4. Q29.4: harness_tests.md: 7.3.1.
   5. Q29.5: harness_tests.md: 7.2, 7.3.2-7.3.3.
   6. Q29.6: harness_tests.md: 7.3.5. The driver uses `os.environ.setdefault()`. The checks that it does not make are work of the launcher (Step 55).
   7. Q29.7: harness_tests.md: 7.3.2, 7.3.6. The agent of Step 31 examines the rank logs, because their reader comes with Step 37.
   8. Q29.8: Yes. Step 30 runs `torchrun_command()`, `torchrun_options()` and `run_torchrun()` with the fake runner. This step has the tests of item: 8.3, 8.5-8.7, 8.9.
6. **Scope and key invariants.**
   1. **The command.** `torchrun_command(torchrun_options, rank_input)` returns `[sys.executable, "-m",
      "torch.distributed.run", "--nproc_per_node=<value>", "--nnodes=<value>", "--node_rank=<value>",
      "--master_addr=<value>", "--master_port=<value>", "-m", "harness.instance_rank", <the escaped rank input>]`
      (processes_new.md: 1). The five options have the order and the form of
      [cli.py:206-210](../../../../xfuser/cli.py#L206-L210).
   2. **The escape.** The last argument is the text of `RankInput.to_json()` with each `$` replaced by `$$`.
      `RankInput.to_json()` itself stays unescaped (instance_a_2_2.md: 2.2.2; processes_new.md: 1.2). Reason: torchrun runs `string.Template.safe_substitute()` on each argument of a rank (torchrun-macros-substitute.md: fact 2).
   3. **The printed command.** `run_torchrun()` prints the command in the form of processes_new.md: 2. No function of its own
      gives the text, because it is one call of `shlex.join()`.
   4. **Pure code.** The builder reads no environment variable and no file, and it starts no process. Its module
      imports no torch. Reason: the command needs no function of torch, because torchrun runs as a subprocess. No
      source requires a launcher without torch: instance_a_7_4.md: 7.4.5 says only that the launcher can use
      `weights_only_env.py` without an import of torch. A builder without torch keeps this possible for the code
      that builds the command.
   5. **Source of the options.** A comment at the lines of item: 6.1 names the command of `main()` of
      [cli.py:202-213](../../../../xfuser/cli.py#L202-L213) as the source of the form of the five options
      (processes_new.md: 1.1). Reason: the two commands must stay equal when
      `cli.py` changes, and a reader finds the counterpart only through this comment. The command has no counterpart in
      [run.py](../../../../../.ci/run.py), so it gets no mark "Shared with CI"
      (future_work/ci_refactoring.md: 2 lists the shared code). The copy mark of
      su_processes.md: 9.4 is for the order of the steps of `main()`
      ([cli.py:181-197](../../../../xfuser/cli.py#L181-L197)), which Step 55 holds.
   6. **The driver.** The driver builds one `RankInput` for instance A of one configuration, builds the command with the
      builder, and gives it to `run_torchrun()` with the time limit. It uses no launcher and no pytest. Reason:
      Step 31 runs before the launcher exists, so no launcher enforces the deadlines ([plan_step_spike_milestone.md](../plan_step_spike_milestone.md): 3.5.2). The driver has no code for `PYTHONPATH`: it expects `PYTHONPATH` from its starter, and the ranks
      inherit it ([test_definition_1.md](../test_definition_1.md): 1.3.3;
      harness_tests.md: 4.3).
   7. **The settings and the flags of the driver.** The driver gets the entry and the merged xDiT settings from the code of Steps 05 and 08, and gives the merged settings to `rank_input_a()`. This function applies the forced settings of TD90 and makes the flags, `expected_flags` and `expected_fields`
      with the flag builder of `harness/ci_shared.py` and the code of Step 08 (harness_tests.md: 7.1.1; test_definition_3_1.md: 3.1.6 and test_definition_3_2.md: 3.2;
      instance_a_2_2.md: 2.2.3). The driver holds no second copy of code of
      [run.py](../../../../../.ci/run.py): the duplicates of CI stay in `harness/ci_shared.py`, which is shared with
      CI and is a subject of the CI refactoring (future_work/ci_refactoring.md: 1.3-1.4).
   8. **The other parts of the driver** follow the answers to Q29.1-Q29.7 and harness_tests.md: 7.3.
   9. **`run_torchrun()`** has the contract of harness_tests.md: 7.1.3 and stops a run as harness_tests.md: 7.2 says. It raises
      `subprocess.TimeoutExpired` only for a status and a time of harness_tests.md: 7.2.4 (torchrun-signals-rank-cleanup.md: fact 9).
   10. **`torchrun_grace_period(environ)`** has the contract of processes_new.md: 3.3. It is in the module of the builder and is pure
       code, too: it reads only its argument. The launcher uses it later (Steps 55 and 58).
   11. This step does not implement: the launcher steps of HL120 (the parse with `_launcher_parser()`, the extraction
       of the torchrun options, the check of a shortened option, the computation of N, and the checks of N, `--nnodes`
       and `--node_rank`), the checks of `PYTHONOPTIMIZE`, `PET_VIRTUAL_LOCAL_RANK`, `PET_MAX_RESTARTS` and `TORCH_FORCE_WEIGHTS_ONLY_LOAD`, the check for rank logs that exist, the environment of
       TD130 except for `HSA_DISABLE_COREDUMP_ON_EXCEPTION` (the answer to Q29.6), and the check of the size of the escaped rank input against `MAX_ARG_STRLEN` (all Step 55); the
       deadlines and the processing of the rank logs (Steps 56-58); the rank input of B (Stage 2).
7. **Estimated production code lines.** About 125: about 25 for the builder, about 10 for `torchrun_grace_period()`, about 45 for `instance_runs.py`, and about 45
   for the driver.
8. **Required tests.**
   1. The command: for given torchrun options and a given rank input, the result is exactly the list of item: 6.1.
   2. The escape: a rank input whose fields hold `$`, `$$`, `$local_rank` and `${local_rank}`. The last argument has
      each `$` doubled, `RankInput.to_json()` is unchanged, and `macros.substitute([argument], "3")` of
      `torch.distributed.elastic.utils.api` gives a text that `RankInput.from_json()` reads as the same rank input.
      The test with a real torchrun start is in Step 60.
   3. `run_torchrun()` prints the command in the form of processes_new.md: 2, writes the output of the command to stdout, and returns its
      exit code, also a nonzero one.
   4. In a fresh interpreter, the import of the builder module leaves `sys.modules` without `torch`. The test uses `probe_imports()` of `harness/testing/import_probe.py` (harness_tests.md: 2.5).
   5. `rank_input_a()`, without a start of torchrun: the rank input for the configuration of the
      answer to Q29.2 has the instance `"A"`, the cases, the flags with the forced settings of TD90, `expected_flags`
      and `expected_fields`.
   6. The time limit of `run_torchrun()`, with a real torchrun of two ranks on CPU. Each rank starts a child process in a
      session of its own, and then both sleep. The test proves that both ranks and both child processes started before the limit, for example with a file for each process that holds its PID. After `subprocess.TimeoutExpired`, none of the four processes is alive.
      Reason for a real torchrun and for the child process: a stand-in command, or ranks without such a child, pass
      this test also without `run_in_pty()` (torchrun-signals-rank-cleanup.md: fact 8). The ranks do not use Gloo, so the test needs no marker.
   7. `run_torchrun()` returns 124 for a command that exits with 124 at once, and -9 for a command that sends SIGKILL to itself at once. Both leave no process, and `run_torchrun()` raises no `subprocess.TimeoutExpired`.
   8. `torchrun_grace_period()`: 40 without the two variables; 1.3 times the value of each variable alone; 1.3 times the value of
      `PET_SHUTDOWN_TIMEOUT` if both are set, also if the other value is not an integer; for a used value that is not an integer, `ValueError` with the variable and the value in the message. The test gives its own mapping.
   9. The grace period in `run_torchrun()`: a mock replaces `run_in_pty()`, and the test sets `PET_SHUTDOWN_TIMEOUT` in `os.environ` to 10. The value of `--kill-after` and the argument `grace_period` are both 13.
      Reason for 10: the grace period then differs from its default and from `DEFAULT_GRACE_PERIOD` of `terminal.py`. With `abc`, `run_torchrun()` raises `ValueError` and does not call the mock.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_torchrun_command.py
      <harness tests>/test_instance_runs.py`.
   2. Checklist:
      1. The argument list agrees with processes_new.md: 1 and with
         `cli.py:206-210`.
      2. Only the argument of the command is escaped.
      3. The comment of item: 6.5 is present, and the driver has no copy of code of `run.py`.
      4. The driver agrees with the answers in item: 5.
      5. The builder module has no torch import and no side effect.
