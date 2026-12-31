# Step 40: Test: A, then B, on the fake runner

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `test`. The test runs A and then B with the fake runner on CPU, with several ranks and
   `gloo`, with torchrun started directly, and checks the best case of B from end to end.
2. **Prerequisites.** Steps 22, 28, 29, 30, 33, 34, 35, 37, 38 and 39. Gate: Step 23 (E23.6) and Step 36 (Q40.1, E36.6). The answers to Q29.1-Q29.8 ([step_29.md](step_29.md): 5), and the answers to Q41.2-Q41.4 ([step_41.md](step_41.md): 8.2-8.4) for the time limit, the environment and the parameters of the run of B. Step 32 for
   E32.1, E32.3, E32.5, E32.6 and E32.7. Step 17 for E17.8. Step 01 for E01.1, E01.2 and E01.4.
3. **Target files.**
   1. `<harness tests>/test_rank_a_then_b.py` (suggested; location from Step 01).
   2. The fake runner of Step 22, `xDiT/tests/component/harness/testing/fake_runner.py` (mandated: [harness_tests.md](../harness_tests.md): 2.5.4), only for the additions that E32.7 and the answer to
      Q40.1 require (harness_tests.md: 6), and `<harness tests>/test_fake_runner.py`, whose inputs then need the dtype `bfloat16`.
   3. The permanent modules of E23.6.2.3 (Step 23; harness_tests.md: 4.2), which
      Step 29 creates, and the milestone driver `harness/_temp/milestone_driver.py` (mandated:
      harness_tests.md: 4.1). Step 29 builds the rank input of A only. This step adds
      the rank input of B to these modules, and to the driver only the value `B` of its argument and the settings of the run of B from the answers to Q41.2-Q41.4.
   4. `xDiT/tests/component/harness/testing/instance_runs.py` (mandated: harness_tests.md: 7), for the functions of item: 6.7.
4. **Authoritative references.**
   1. Requirements: [requirements_HL.md](../requirements_HL.md): HL20, HL140, [requirements_IB.md](../requirements_IB.md): IB10, IB18, IB20, IB40, IB50, [requirements_RL.md](../requirements_RL.md): RL80, RL90,
      RL100, RL120, RL130, [requirements_TD.md](../requirements_TD.md): TD115, [requirements_HLS.md](../requirements_HLS.md): HLS17.2, HLS17.5-HLS17.6, HLS17.10, HLS17.15.
   2. Up-to-date specification: [instance_a_2_2.md](../instance_a_2_2.md): 2.2.6, [instance_a_2_8.md](../instance_a_2_8.md): 2.8.1, [instance_a_6_4.md](../instance_a_6_4.md): 6.4, [instance_a_7_1.md](../instance_a_7_1.md): 7.1, [instance_a_7_2.md](../instance_a_7_2.md): 7.2, [instance_a_9.md](../instance_a_9.md): 9; [processes_new.md](../processes_new.md): 1-2; harness_tests.md: 7.
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 5, 11, 16.
   4. Gate locations: E32.1, E32.3, E32.5, E32.6, E32.7 (Step 32); E17.8 (Step 17); E01.1, E01.2, E01.4
      (Step 01). The command of torchrun comes from the builder of Step 29 (E23.6, Step 23). The answers to
      Q29.1-Q29.8 are in step_29.md: 5.
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q40.1: Yes. Step 40 gives the first block and the first input of the fake runner the content of harness_tests.md: 6.1-6.2. The reference dtype of the test is `float32`. The test sees the two casts because each call of B reaches REPLAYED and the outputs of the first block in the files of the field `file=` are `float32` (harness_tests.md: 6.3; User's decision).
6. **Scope and key invariants.**
   1. The test starts torchrun directly, with the command builder of Step 29 and the code of E23.6.2.3 (Step 29)
      that runs torchrun with a time limit (item: 6.6).
      The rank inputs come from the permanent modules of E23.6.2.3 (Step 23) that the milestone driver of Step 29
      uses (item: 6.2), so that M2 runs code that this test covers. The test uses no launcher and no pytest fixture
      of the harness. `XDITTEST_RUNNER_FACTORY` names the fake runner
      (instance_a_2_2.md: 2.2.6), which initializes the default process group with `gloo`,
      so the ranks run in CPU mode (HL140; instance_a_2_8.md: 2.8.1). The test runs at least
      2 ranks and makes no CUDA call. The ranks import `harness` and the module of the fake runner as the location
      of E01.1 says. The master address, the master port and the environment of the ranks follow the location of
      E17.8 (Step 17).
   2. A runs first, to `finished=true` in each rank log. Then B runs in the same configuration directory, with
      the same cases (TD115, IB10.6; E32.6) and the same N (IB10, HL120; E32.5). The permanent modules of
      E23.6.2.3 build the rank input of B with the interface of the location of E36.6 (Step 36) and the builders of Step 33: the flags of the settings with layer 3,
      `expected_flags`, `expected_fields` and `reference`. The additions follow the answers to Q29.1-Q29.8
      (step_29.md: 5) and add no second copy of code of these modules or of the driver. The interface of the driver for
      A does not change (Q29.2).
   3. The test checks for each rank of B:
      1. the exit code 0 of torchrun, `started=true world_size=<N>` and `finished=true` (RL30, RL130);
      2. for each call of the final replay list: DUMPED, PRE_FIDELITY, FIDELITY_PASSED, PRE_REPLAY with `file=`,
         and REPLAYED with the same `file=`, in this order (RL100; HLS17.2, HLS17.5-HLS17.6, HLS17.10, HLS17.15);
      3. the files of the field `files=` of each DUMPED record of B do not exist after the run (RL120;
         instance_a_7_2.md: 7.2.7);
      4. the file of the field `file=` of each REPLAYED record exists, and `read_outputs()` reads it
         (instance_a_9.md: 9);
      5. the data files of A still exist (RL120 deletes only files of B).
   4. The test shows the effects of IB20 (Step 35) and of RL100.2 (Step 39), in the way that the answer to Q40.1
      defines.
   5. The test reads the rank logs with the reader of Step 37.
   6. The test starts torchrun with the code of E23.6.2.3 (Step 29), which has a time limit: when the limit ends,
      this code kills the processes of torchrun and the ranks, and the test fails. The step adds no second copy of
      this code. Reason: no launcher enforces the deadlines in this test, and a hang of a rank must not block the
      test session.
   7. The test runs A and then B with two calls of `run_instance()` of `harness/testing/instance_runs.py` (harness_tests.md: 7.1.5), and makes the rank input of B with `rank_input_b()` (harness_tests.md: 7.1.4). Step 49 uses the same functions.
   8. The test does not cover: failures of a rank (Steps 48 and 49), the launcher and TD150 (Steps 59 and 60), the
      IB80 checks (Step 43), [requirements_FD.md](../requirements_FD.md): FD30.5 (Step 44), and the dtype audit of IB30 (Step 45).
7. **Estimated production code lines.** About 20 lines for the rank input of B in the permanent modules of E23.6.2.3,
   and a few lines for the run of B in the driver (plan.md: 3.1.2). The additions
   to the fake runner are test infrastructure.
8. **Required tests.** The test of item: 6, for one configuration with at least two cases.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_a_then_b.py`, with the packaging of Step 01. If the
      location of E01.2 gives a marker to the tests that start `gloo` ranks (E01.2.1.6), the test has it.
   2. Checklist:
      1. The test starts real `torchrun` processes with `gloo` and creates no CUDA context.
      2. A and B get the same cases and the same N.
      3. Each check of item: 6.3 is in the test.
      4. No process of the test is alive after the test.
      5. Q40.1 has an answer in item: 5, and the test follows it.
