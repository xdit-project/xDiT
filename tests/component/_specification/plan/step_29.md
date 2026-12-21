# Step 29: torchrun command builder and milestone driver

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement the pure builder of the torchrun command of an instance (the argument list,
   the `$` escape of the rank input, and the printed command), and the milestone driver: a script that builds the rank
   input of A for one configuration and starts torchrun directly, with a plain timeout.
2. **Prerequisites.** Steps 01 (E01.1, E01.4), 05 (`ci_shared.py`), 08 (the merged xDiT settings and the forced
   settings of layer 2), 13 (E13.6: the text form of `to_json()`), 14 (`RankInput`) and 23 (gate: E23.6,
   Q29.1-Q29.8). The code of this step does not import `instance_rank.py`; a run of the driver needs Step 28.
3. **Target files.**
   1. `xDiT/tests/component/harness/torchrun_command.py` (suggested).
   2. `xDiT/tests/component/harness/_temp/milestone_driver.py` (mandated: [harness_tests.md](../harness_tests.md),
      section 4.1): the command-line interface of the driver. The code that the permanent tests use is in the
      permanent modules of E23.6.2.3 (Step 23; [harness_tests.md](../harness_tests.md), section 4.2).
   3. `<harness tests>/test_torchrun_command.py` (suggested; location from Step 01).
   4. `<harness tests>/test_milestone_driver.py` (suggested; location from Step 01; its content follows the answer to
      Q29.8).
   5. The permanent modules of E23.6.2.3 (names and interfaces from Step 23; [harness_tests.md](../harness_tests.md),
      section 4.2): the code that builds the rank input of A, and the code that runs torchrun with a time limit and
      stops it.
4. **Authoritative references.**
   1. Requirements: HL120 ([requirements_HL.md](../requirements_HL.md)), TD50 ([requirements_TD.md](../requirements_TD.md)), TD90, RL10 ([requirements_RL.md](../requirements_RL.md)).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.1.1, 2.2 and 7.4.5;
      [test_definition_2_1.md](../test_definition_2_1.md): 2.1, [test_definition_3_1.md](../test_definition_3_1.md): 3.1.5.5, 3.1.6 and [test_definition_3_2.md](../test_definition_3_2.md): 3.2; [index.md](../index.md)
      section 2.2.3; the location of E23.6 in the table of Step 23; the locations of E01.1 and E01.4 in the table of
      Step 01; the location of E13.6 in the table of Step 13.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 9.4, 9.7, 11, 12, 16 and 21;
      `xdit_changes.md`: 6); [ci_refactoring.md](../future_work/ci_refactoring.md) sections 1.3, 1.4, 2.4 and 2.5.
   4. Facts: [torchrun-macros-substitute.md](../_facts/torchrun-macros-substitute.md).
   5. Design basis: [processes.md](../processes.md) sections 1.4 and 1.5 (torchrun with the options of the xDiT CLI
      and a module of the harness in place of `xfuser.runner`). The module name `harness.worker` of its section 1.5
      conflicts with instance_a.md section 2.1.1, which applies: the module is `harness.instance_rank`.
5. **Answers to single-step questions.**
   1. Q29.1: not answered (asked in Step 23).
   2. Q29.2: not answered (asked in Step 23).
   3. Q29.3: not answered (asked in Step 23).
   4. Q29.4: not answered (asked in Step 23).
   5. Q29.5: not answered (asked in Step 23).
   6. Q29.6: not answered (asked in Step 23).
   7. Q29.7: not answered (asked in Step 23).
   8. Q29.8: not answered (asked in Step 23).
6. **Scope and key invariants.**
   1. **The command.** The builder has the interface of the location of E23.6 and returns `[sys.executable, "-m",
      "torch.distributed.run", "--nproc_per_node=<value>", "--nnodes=<value>", "--node_rank=<value>",
      "--master_addr=<value>", "--master_port=<value>", "-m", "harness.instance_rank", <the escaped rank input>]`
      ([spec_update.md](../../spec_update.md) `processes.md`: 11). The five options have the order and the form of
      [cli.py:206-210](../../../../xfuser/cli.py#L206-L210) ([spec_update.md](../../spec_update.md)
      `processes.md`: 9.7).
   2. **The escape.** The last argument is the text of `RankInput.to_json()` with each `$` replaced by `$$`.
      `RankInput.to_json()` itself stays unescaped (instance_a.md section 2.2.2; [spec_update.md](../../spec_update.md)
      `processes.md`: 12). Reason: torchrun runs `string.Template.safe_substitute()` on each argument of a rank (the
      fact file of item 4.4).
   3. **The printed command.** A function gives the text of the command in the form of the location of E23.6
      ([spec_update.md](../../spec_update.md) `processes.md`: 11, "The launcher prints the command").
   4. **Pure code.** The builder reads no environment variable and no file, and it starts no process. Its module
      imports no torch. Reason: the command needs no function of torch, because torchrun runs as a subprocess. No
      source requires a launcher without torch: instance_a.md section 7.4.5 says only that the launcher can use
      `weights_only_env.py` without an import of torch. A builder without torch keeps this possible for the code
      that builds the command.
   5. **Source of the options.** A comment at the lines of item 6.1 names the command of `main()` of
      [cli.py:202-213](../../../../xfuser/cli.py#L202-L213) as the source of the form of the five options
      ([spec_update.md](../../spec_update.md) `processes.md`: 9.7 and 11). Reason: the two commands must stay equal when
      `cli.py` changes, and a reader finds the counterpart only through this comment. The command has no counterpart in
      [run.py](../../../../../.ci/run.py), so it gets no mark "Shared with CI"
      ([ci_refactoring.md](../future_work/ci_refactoring.md) section 2 lists the shared code). The copy mark of
      [spec_update.md](../../spec_update.md) (`processes.md`: 9.4) is for the order of the steps of `main()`
      ([cli.py:181-197](../../../../xfuser/cli.py#L181-L197)), which Step 55 holds.
   6. **The driver.** The driver builds one `RankInput` for instance A of one configuration, builds the command with the
      builder, prints it, and starts it as a subprocess with a plain timeout. It uses no launcher and no pytest. Reason:
      Step 31 runs before the launcher exists, so no launcher enforces the deadlines ([plan.md](../plan.md) section
      3.5.2). The driver has no code for `PYTHONPATH`: it expects `PYTHONPATH` from its starter, and the ranks
      inherit it ([test_definition_1.md](../test_definition_1.md): 1.3.3;
      [harness_tests.md](../harness_tests.md), section 4.3).
   7. **The settings and the flags of the driver.** The driver gets the entry, the merged xDiT settings and the
      forced settings of TD90 from the code of Steps 05 and 08, and the flags, `expected_flags` and `expected_fields`
      from the flag builder of `harness/ci_shared.py` and from Step 08 (test_definition_3_1.md: 3.1.6 and test_definition_3_2.md: 3.2;
      instance_a.md section 2.2.3). The driver holds no second copy of code of
      [run.py](../../../../../.ci/run.py): the duplicates of CI stay in `harness/ci_shared.py`, which is shared with
      CI and is a subject of the CI refactoring (ci_refactoring.md sections 1.3 and 1.4).
   8. **The other parts of the driver** follow the answers to Q29.1-Q29.8: its start and its command line, the source
      of N, of the torchrun options and of the runner flags, the configuration directory, the timeout and the stop of
      the processes, the environment, the output and the exit code, and its tests.
   9. If an answer puts the order of the steps of `main()` of `xfuser/cli.py` into the driver, a comment marks these
      lines as a copy ([spec_update.md](../../spec_update.md) `processes.md`: 9.4). If an answer needs code of `run.py`
      that `harness/ci_shared.py` does not have, the code goes into `harness/ci_shared.py` with the mark of
      ci_refactoring.md section 1.3, and it gives the same result as its counterpart in `run.py` (ci_refactoring.md
      section 1.5).
   10. This step does not implement: the launcher steps of HL120 (the parse with `_launcher_parser()`, the extraction
       of the torchrun options, the check of a shortened option, the computation of N, and the checks of N, `--nnodes`
       and `--node_rank`), the checks of the environment, the check for rank logs that exist, the environment of
       TD130, and the check of the size of the escaped rank input against `MAX_ARG_STRLEN` (all Step 55); the
       deadlines and the processing of the rank logs (Steps 56-58); the rank input of B (Stage 2).
7. **Estimated production code lines.** About 120: about 30 for the builder, and about 90 for the driver (this part
   depends on the answers to Q29.2-Q29.7).
8. **Required tests.**
   1. The command: for given torchrun options and a given rank input, the result is exactly the list of item 6.1.
   2. The escape: a rank input whose fields hold `$`, `$$`, `$local_rank` and `${local_rank}`. The last argument has
      each `$` doubled, `RankInput.to_json()` is unchanged, and `macros.substitute([argument], "3")` of
      `torch.distributed.elastic.utils.api` gives a text that `RankInput.from_json()` reads as the same rank input.
      The test with a real torchrun start is in Step 60.
   3. The printed command has the form of the location of E23.6.
   4. In a fresh interpreter, the import of the builder module leaves `sys.modules` without `torch`. The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md), section 2.5).
   5. The code of E23.6.2.3, without a start of torchrun: the rank input that it builds for the configuration of the
      answer to Q29.2 has the instance `"A"`, the cases, the flags with the forced settings of TD90, `expected_flags`
      and `expected_fields`.
   6. The code of E23.6.2.3 with a stand-in command that does not end: the timeout path does what the answer to Q29.5
      says, and no process of the stand-in stays.
   7. The tests that the answer to Q29.8 adds.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_torchrun_command.py
      <harness tests>/test_milestone_driver.py`.
   2. Checklist:
      1. The argument list agrees with [spec_update.md](../../spec_update.md) (`processes.md`: 11) and with
         `cli.py:206-210`.
      2. Only the argument of the command is escaped.
      3. The comment of item 6.5 is present, and the driver has no copy of code of `run.py`.
      4. The driver agrees with the answers in item 5.
      5. The builder module has no torch import and no side effect.
