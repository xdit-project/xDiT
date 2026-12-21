# Step 60: Launcher tests: environment guards, `$` round trip, unsupported

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `test`. Test, through the launcher process and the real torchrun on CPU, the launcher
   failures before torchrun starts, the transport of `$` characters to the ranks, and the UNSUPPORTED instance
   (HL140 ([requirements_HL.md](../requirements_HL.md))).
2. **Prerequisites.** Steps 01 (E01.2), 17 (E17.8), 22, 28, 33, 34, 43, 46 (E46.2, E46.5), 52 (E52.1, E52.5,
   E52.7), 55, 58.
   The scenarios of this step need no fault of the fake runner, so the step does not need Step 47 and E46.1. The
   step uses the support checks only through the code of Step 43, and it compares the reason of the launcher
   records with the reason of the rank records, so it names no entity of Step 42.
3. **Target files.**
   1. `<harness tests>/test_launcher_guards.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL120, HL140, RL10 ([requirements_RL.md](../requirements_RL.md)), RL40, TD90 ([requirements_TD.md](../requirements_TD.md)), TD120.1, TD125, TD140,
      TD200, IB80 ([requirements_IB.md](../requirements_IB.md)).
   2. Up-to-date specification: [index.md](../index.md): 4.4.1; [instance_a_2_2.md](../instance_a_2_2.md): 2.2.2, 2.2.6, [instance_a_2_5.md](../instance_a_2_5.md): 2.5.1, [instance_a_3_2.md](../instance_a_3_2.md): 3.2.1, [instance_a_3_3.md](../instance_a_3_3.md): 3.3.3.1, [instance_a_3_4.md](../instance_a_3_4.md): 3.4, [instance_a_7_4.md](../instance_a_7_4.md): 7.4.5; [test_definition_3_2.md](../test_definition_3_2.md): 3.2.4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 9, 11, 13, 16-18, 22, 24;
      `unsupported.md`: 2, 6, 8; `harness_tests.md (new file)`: 12, 13, 18, 19).
   4. Facts: [torchrun-macros-substitute.md](../_facts/torchrun-macros-substitute.md).
   5. The locations of E52.1, E52.5 and E52.7 in the table of Step 52, of E46.2 and E46.5 in the table of Step 46,
      of E17.8 in the table of Step 17, and of E01.2 in the table of Step 01.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Environment guards.** For each of `PYTHONOPTIMIZE`, `PET_VIRTUAL_LOCAL_RANK`, `PET_MAX_RESTARTS` and
      `TORCH_FORCE_WEIGHTS_ONLY_LOAD`, one value that fails: the launcher exits with a nonzero code, the reason on
      the channel of E52.7 names the variable, and `config_dir` has no rank log, so torchrun did not start
      (index.md: 4.4.1). The tables of values are in the tests of Step 55.
   2. **Arguments.** `help: true` and one flag error: a nonzero exit with the reason, and no rank log
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 13).
   3. **Rank logs that exist.** A rank log of the instance in `config_dir`: a nonzero exit, the file without a
      change, and no other rank log ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12).
   4. **`$` round trip.** An `args` value with `$`, `$$`, `$local_rank` and `${local_rank}`: the record `flags=` of
      each rank (instance_a_3_2.md: 3.2.1) has the same text as the runner flags of the
      launcher (instance_a_2_2.md: 2.2.2; [spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 12).
   5. **Size.** A rank input above `MAX_ARG_STRLEN`: a nonzero exit, and no rank log
      ([spec_update.md](../../spec_update.md) `processes.md`: 18).
   6. **UNSUPPORTED instance.** A forced setting spelled with `-` in place of `_`, an abbreviation of the flag of a
      forced setting, `profile: true`, and in B the `args` key `cross-attention-backend`
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12, 19;
      test_definition_3_2.md: 3.2.4). Each gives: the instance-level UNSUPPORTED of the
      ranks, `status=UNSUPPORTED case=<case_id>` with the same reason for each case in each of the N rank logs, no other
      record of the launcher, and exit 0 (TD120.1, TD140).
   7. **Runner factory.** The record `runner_factory=` of each rank has the value of `XDITTEST_RUNNER_FACTORY` of
      the test ([spec_update.md](../../spec_update.md) `processes.md`: 16).
   8. The tests run on CPU (HL140). The master address and the master port of each test follow the location of
      E17.8. If the tests that start `gloo` ranks get the marker `gloo` follows the location of E01.2 (E01.2.1.6), and
      how a run of the CPU tests of the harness selects them follows the location of E46.5. The list of
      the tests of this step follows the location of E46.2.
   9. Not in this step: the value tables of the checks (Step 55); the support checks of a rank without the launcher
      (Steps 43, 48 and 49); the PM10 ([requirements_PM.md](../requirements_PM.md)) error of the pytest side (Steps 77-79).
7. **Estimated production code lines.** 0 (test code; about 150 to 250 test lines).
8. **Required tests.** The scenarios of item: 6.1-6.7.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_launcher_guards.py`, from the directory and with the import
      mechanism of E01.1.
   2. Checklist: each launcher failure has a nonzero exit, its reason, and no rank log from the run; the `$` test
      goes through the real torchrun; the UNSUPPORTED scenarios check each case in each rank log; the tests run on
      CPU and leave no process behind.
