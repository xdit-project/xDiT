# Step 41: Milestone M2: B on Wan2.2

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `milestone`. M2 shows that the rank program of B works on the real model: each rank of B
   captures its calls, runs its fidelity checks, and replays the inputs of A
   ([plan_step_spike_milestone.md](../plan_step_spike_milestone.md): 3.5.5.2).
2. **Prerequisites.** Step 31 (M1 is passed; the answer to Q31.1, [step_31.md](step_31.md): 8.1) and Step 40. Gate: Step 36 (Q41.1-Q41.6, E36.6). Step 32 for E32.5 and
   E32.6. Step 01 for E01.4 (the location of the milestone driver and of the data of the run). The facts of Step
   04 show if B builds and runs on this machine with the vendor packages blocked.
3. **What runs.**
   1. The real harness code, with the configuration `wan2_2.default.gfx950` of
      [test_definition_2_1.md](../test_definition_2_1.md): 2.1, with the override `num_inference_steps: 5`, on 8
      GPUs.
   2. The milestone driver of Step 29, with the additions of Step 40, starts torchrun directly. The run uses no
      launcher and no pytest. `XDITTEST_RUNNER_FACTORY` is absent from the environment, so the factory is
      `xfuser.runner:xFuserModelRunner` ([instance_a_2_2.md](../instance_a_2_2.md): 2.2.6).
   3. B runs after a complete run of A (answer to Q41.1), for the cases of M1, with the settings of layer 3 of
      Step 33 and the parameters of B of the answer to Q41.4. B gets the cases and the N of A as the locations of
      E32.5 and E32.6 say.
   4. Not in the run, because later steps implement these parts:
      1. the support checks of the rank program (Step 43): the pre-build and post-build checks of
         [instance_a_3_4.md](../instance_a_3_4.md): 3.4, the check of the expected settings with `expected_flags`
         and `expected_fields`, and the checks of [requirements_IB.md](../requirements_IB.md): IB80 of B. Thus no rank writes the instance-level UNSUPPORTED, and
         a configuration that these checks reject runs or crashes;
      2. the handling of [requirements_FD.md](../requirements_FD.md): FD30.5 (Step 44). Thus a call whose inputs have views of one storage with different
         dtypes is UNSUPPORTED, and storages that overlap give no warning ([step_19.md](step_19.md): 6.5 gives this state and an exception);
      3. the warnings of FD30.4 (Step 44);
      4. the dtype audit of IB30 (Step 45);
      5. the deadlines of [requirements_TD.md](../requirements_TD.md): TD100, the records of TD120 and the deletion of TD150 (launcher, Stage 4).
4. **Permission and command rules.**
   1. The agent asks the user for permission for each run. The command is
      `/opt/brr/brr run --gpus 8 -- <the command of the driver>` (plan_step_spike_milestone.md: 3.5.1).
   2. The driver uses a plain timeout (answer to Q41.2), because no launcher enforces the deadlines
      (plan_step_spike_milestone.md: 3.5.2).
   3. The agent does not change xDiT source code. If the run needs such a change, the agent stops and asks the
      user ([requirements_HL.md](../requirements_HL.md): HL90; plan_step_spike_milestone.md: 3.5.4). Step 51 holds such a change.
   4. Each edit of a fact file, of a plan file or of a specification file goes through the modification gate of the
      user, except for the additions to the facts database that plan_step_spike_milestone.md: 3.5.3 permits.
5. **Success criteria.** With the answer to Q41.6 for the statuses that count:
   1. Each rank of B dumps the calls of the cases, reads them back, replays them, and writes a fidelity status
      for each call of its final replay list.
   2. Each rank of B replays the inputs of A for each call of the list of A's calls, to REPLAYED.
   3. Each rank log of B has `finished=true`.
6. **What to record and where.**
   1. The agent tells the user the result of the run with the evidence: the command, the exit code, and the
      records of the rank logs that show each criterion of item: 5.
   2. The agent records the results that other sessions can use in the facts database [_facts/](../_facts/), as
      its `_rules.md` says (plan_step_spike_milestone.md: 3.5.3). The answer to Q41.5 gives the list of the
      results.
   3. When the step is complete, the agent deletes `harness/_temp/data/milestones/`
      ([harness_tests.md](../harness_tests.md): 4.5). After a failed run, it keeps the data.
7. **What to do on failure.**
   1. The agent stops. It changes no code inside the milestone. It shows the user the evidence: the criterion that
      failed, the exit code, the output of the run, and the last records of each rank log.
   2. If the cause needs a change of xDiT source code: item: 4.3 applies.
   3. If the cause contradicts a statement of the specification or an answer of a gate step: this is a change of
      an earlier decision. The agent tells the user the problem and a suggestion, with all effects on the
      requirements, the specification, the plan and the code. The user decides, and one change then updates all of
      them (plan.md: 3.4.2-3.4.3).
   4. If the cause is a defect of the code of an earlier step: the agent tells the user the defect and a
      correction, and it corrects the code only with the approval of the user. Then the run repeats, with a
      permission of its own, after the files of the failed B are out of the configuration directory (harness_tests.md: 7.3.1).
   5. The milestone is not passed until one run meets all criteria of item: 5.
8. **Answers to single-step questions.**
   1. Q41.1: M2 uses the configuration directory of M1. If a new run of A is necessary, the user or the agent deletes this directory first (harness_tests.md: 7.3.1; User's decision).
   2. Q41.2: Yes, 10 minutes, and 13 minutes for the outer `timeout`, or the longer limit of harness_tests.md: 7.3.3 if the grace period is longer than 40 seconds (harness_tests.md: 7.3.2-7.3.3; User's decision).
   3. Q41.3: No ([future_work/index_new.md](../future_work/index_new.md): 8 gives the risk of the option; User's decision).
   4. Q41.4: Yes: `float32`, `sdpa_efficient` and no cross-attention backend (harness_tests.md: 7.3.4.4; User's decision).
   5. Q41.5: The duration of each phase on each rank of B, for the phases with a deadline of TD100.2 against this deadline. For phase=run, the last `duration_excluded` is subtracted before the comparison ([requirements_RL.md](../requirements_RL.md): RL70). Also the longest capture, the longest fidelity check and the longest replay of a call; the number of the calls and their statuses on each rank; the size of the data files; and the proof that B deleted the files of its DUMPED records (RL120). No memory values (User's decision).
   6. Q41.6: No. M2 succeeds only if each rank of B has the 10 calls of M1 and each of them has the statuses ABOUT_TO_START, DUMPED, PRE_FIDELITY, FIDELITY_PASSED, PRE_REPLAY and REPLAYED, in this order. For a missing call, another sequence or a case-level status, item: 7 applies (User's decision).
