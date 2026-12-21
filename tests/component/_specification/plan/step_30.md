# Step 30: A on the fake runner: several ranks, best case

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `test`. Run instance A with two ranks on the fake runner, with `gloo`, on CPU, through a direct
   start of torchrun, and examine the rank logs and the data files of the best case. This test runs the complete rank
   program across ranks.
2. **Prerequisites.** Steps 22 (the fake runner), 28 (the rank program), 29 (the command builder, and the answer to Q29.5) and 23 (gate: E23.6). Gate entities of earlier gates: E01.1 and E01.2 (Step 01), E13.1-E13.4 (Step 13) and E17.8 (Step 17).
3. **Target files.**
   1. `<harness tests>/test_rank_program_a.py` (suggested; location from Step 01).
   2. The code of item: 6.3 is the code of E23.6.2.3 (Step 23) that Step 29 creates; this step adds no file for it.
4. **Authoritative references.**
   1. Requirements: HL20 ([requirements_HL.md](../requirements_HL.md)), HL120, HL140, IA20-IA40 ([requirements_IA.md](../requirements_IA.md)), RL10-RL130 ([requirements_RL.md](../requirements_RL.md)), HLS16 ([requirements_HLS.md](../requirements_HLS.md)), HLS17
      rows 1, 2, 5 and 6.
   2. Up-to-date specification: [instance_a_2_1.md](../instance_a_2_1.md): 2.1, [instance_a_2_2.md](../instance_a_2_2.md): 2.2.5, 2.2.6, [instance_a_2_5.md](../instance_a_2_5.md): 2.5.4, [instance_a_2_6.md](../instance_a_2_6.md): 2.6, [instance_a_2_7.md](../instance_a_2_7.md): 2.7.3, [instance_a_2_8.md](../instance_a_2_8.md): 2.8, [instance_a_5.md](../instance_a_5.md): 5, [instance_a_6.md](../instance_a_6.md): 6, [instance_a_7.md](../instance_a_7.md): 7, [instance_a_8.md](../instance_a_8.md): 8, [instance_a_10.md](../instance_a_10.md): 10; [component_paths_5.md](../component_paths_5.md): 5.6; the location of E23.6 in the table of Step
      23; the location of E17.8 in the table of Step 17; the locations of E13.1-E13.4 (the form of the records); the
      locations of E01.1 and E01.2 in the table of Step 01.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 2, 11, 12, 16, 23 and
      24.9).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. The test builds a `RankInput` for instance A with cases of the fake runner of Step 22, builds the command with the
      builder of Step 29 for two ranks, and starts it as a subprocess, with `XDITTEST_RUNNER_FACTORY` set to the fake
      runner and the rendezvous of the location of E17.8. The ranks import `harness` and the module of the fake runner
      as the location of E01.1 says. Two ranks is the number of [spec_update.md](../../spec_update.md)
      (`harness_tests.md (new file)`: 23 and 24). HL20 permits the fake runner for the tests of the harness.
   2. The run uses no launcher and no pytest session inside the test. The fake runner initializes `gloo`, so each rank
      runs in CPU mode (instance_a_2_2.md: 2.2.6.1.3, instance_a_2_8.md: 2.8.1; HL140). The marker of a test that starts `gloo`
      ranks follows the location of E01.2 (E01.2.1.6 in Step 01).
   3. The code of E23.6.2.3 starts torchrun with a time limit. When the limit ends, this code kills the processes of
      torchrun and the ranks, and the test fails. Reason: a hang of a rank must not block the test session, and no
      launcher enforces deadlines in this test. The tests of Steps 40, 47, 48 and 49 use the same code.
   4. The test reads the rank logs with a function of its own that decodes the lines as JSON, because the reader of
      the rank logs comes with Step 37. The function is test code only, in the test file of this step: no harness
      module and no test of another step uses it. plan.md: 2.5 limits the rule of the one
      rank-log model to the harness modules, so the function is permitted. The tests of Steps 40 and 48 read the rank
      logs with the reader of Step 37.
   5. Best case only. This step does not test: failures and different replay lists (Step 48); crashes and hangs
      (Step 59); instance B (Steps 40 and 49); the launcher (Steps 59 and 60); the `$` round trip through torchrun
      (Step 60).
7. **Estimated production code lines.** 0 (test code only).
8. **Required tests.** One run, with these checks for each rank r of 0 and 1 and for each case of the rank input:
   1. The exit code of torchrun is 0 (instance_a_2_7.md: 2.7.3).
   2. The rank log `A_rank_<r>.jsonl` exists in `config_dir`; its first record is `started=true world_size=2`; the
      record `runner_factory=<value>` follows (RL10, RL30; instance_a_2_6.md: 2.6.2).
   3. The `phase=` records are initialization, loading, run, after_run, replay and cleanup, in this order; `flags=`
      is in phase=initialization; the records of phase=run have `duration_excluded`, and the other records do not
      (instance_a_2_1.md: 2.1.2, instance_a_2_5.md: 2.5.4.2, [instance_a_3_2.md](../instance_a_3_2.md): 3.2.1).
   4. The CP85.6 ([requirements_CP.md](../requirements_CP.md)) records agree with the elements of the cases (component_paths_5.md: 5.6).
   5. Each call has ABOUT_TO_START and DUMPED with the same `files=`, then PRE_FIDELITY and FIDELITY_PASSED. Each
      sequence of the statuses of a call is permitted by HLS17.
   6. Both ranks have the same call identifiers in the same order in their fidelity checks ([instance_a_6_2.md](../instance_a_6_2.md): 6.2.5.1). No rank log has CASE_CALLS_MISMATCH, NOT_REACHED, UNRESOLVABLE_PATH or UNSUPPORTED.
   7. No rank log has PRE_REPLAY, CALL_A_NOT_APPROPRIATE or CALL_A_NOT_FOUND ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 24.9; instance_a_10.md: 10.1).
   8. The last record is `finished=true`, and no rank log has a record `exception=`
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 12).
   9. The data files of the field `files=` of each DUMPED record exist after the run: A deletes no data file
      ([instance_a_7_2.md](../instance_a_7_2.md): 7.2.2.2; RL120).
   10. After the test, no process of the run stays.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_rank_program_a.py`.
   2. Checklist:
      1. The run starts real torchrun with the command of Step 29 and two ranks.
      2. The checks cover both ranks and all cases of the rank input.
      3. The test runs on CPU and makes no CUDA call.
      4. The timeout path stops all processes of the run.
