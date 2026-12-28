# Step 31: Milestone M1: A on Wan2.2

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `milestone`. Run instance A of the real harness code on the real model, and show that each rank
   dumps the calls, reads them back, replays them, and ends correctly. [index.md](../index.md): 2.1.1 gives the
   reason: version 1 must validate its risky assumptions first.
2. **Prerequisites.** Steps 28, 29 (with the answers to Q29.1-Q29.7) and 30, and Step 23 (gate: Q31.1-Q31.5). Gate entity of an earlier gate: E01.4
   (Step 01; the directory of the data of the milestones). The facts of Step 03 describe a run of this configuration
   without harness code.
3. **What runs.**
   1. The harness code of Steps 14-29, with the configuration `wan2_2.default.gfx950` of
      [test_definition_2_1.md](../test_definition_2_1.md): 2.1, with the override `num_inference_steps: 5`, on 8 GPUs.
      The entry has `ulysses_degree` 8 (index.md: 2.2.3).
   2. The milestone driver of Step 29 starts torchrun directly. The run uses no launcher and no pytest.
   3. `XDITTEST_RUNNER_FACTORY` is absent from the environment, so the factory is `xfuser.runner:xFuserModelRunner`
      ([instance_a_2_2.md](../instance_a_2_2.md): 2.2.6).
   4. Instance A only. The cases and the timeout come from the answers to Q31.1 and Q31.3. The data directory is
      at the location of E01.4, and the answer to Q31.2 says if the configuration directory stays for Step 41.
   5. Not in the run. The code of Steps 14-29 does not have these parts, so the run does not show them:
      1. the support checks and the check of the expected settings (Step 43; [step_28.md](step_28.md): 6.9): no rank writes
         an instance-level UNSUPPORTED;
      2. the handling of [requirements_FD.md](../requirements_FD.md): FD30.5 (Step 44; [step_19.md](step_19.md): 6.5): a call whose inputs have views of one storage with
         different dtypes is UNSUPPORTED (exception: step_19.md: 6.5.2), and storages that overlap give no warning;
      3. the alignment warnings of FD30.4 (Step 44; [step_27.md](step_27.md): 6.3.3);
      4. instance B, with the lists of A, the replays of the inputs of A, and the comparison of A with B (Stage 2;
         Step 41 is the milestone M2);
      5. the launcher: the steps of [requirements_HL.md](../requirements_HL.md): HL120, the checks of the environment, the deadlines of [requirements_TD.md](../requirements_TD.md): TD100, and the statuses
         that the launcher appends to the rank logs (Stage 4). The driver follows the answers to Q29.3, Q29.5 and
         Q29.6 for these points;
      6. the pytest part: the test modules, the fixtures, the resolution of the statuses, the checks and the metrics
         (Stages 5-7).
4. **Permission and command rules.**
   1. The agent asks the user for permission for each run. The command is
      `/opt/brr/brr run --gpus 8 -- <the command of the driver>` ([plan_step_spike_milestone.md](../plan_step_spike_milestone.md): 3.5.1; [harness_tests.md](../harness_tests.md): 4.3.2, 7.3.3), with the command line of the answers to Q29.1 and
      Q29.2.
   2. The driver uses a plain timeout, because no launcher enforces the deadlines (plan_step_spike_milestone.md: 3.5.2).
   3. The agent does not change xDiT source code. If the run needs such a change, the agent stops and asks the user
      (HL90; plan_step_spike_milestone.md: 3.5.4).
   4. Each edit of a fact file, of a plan file or of a specification file goes through the modification gate of the
      user, except for the additions to the facts database that plan_step_spike_milestone.md: 3.5.3 permits.
5. **Success criteria.** With the answer to Q31.4 for the statuses that count:
   1. torchrun ends before the timeout. Its exit code is evidence and not a criterion: a nonzero exit code after
      `finished=true` in all rank logs is a normal end (TD120.3; [instance_a_8.md](../instance_a_8.md): 8.5).
   2. Each of the 8 rank logs `A_rank_<r>.jsonl` has `started=true world_size=8`, the six `phase=` records, and
      `finished=true` as its last record.
   3. Each rank has DUMPED records for the calls of the cases, and the data files of these records exist.
   4. Each rank has PRE_FIDELITY and a status of the fidelity check for each call of its final replay list.
6. **What to record and where.**
   1. The agent records the results that other sessions can use in the facts database
      [_facts/](../_facts/), as its `_rules.md` says (plan_step_spike_milestone.md: 3.5.3). The answer to Q31.5
      gives the list of the results.
   2. The agent tells the user the result of the run with the evidence: the command, the exit code, and the records
      of the rank logs that show each criterion of item: 5.
7. **What to do on failure.**
   1. The agent stops. It shows the user the evidence: the exit code, the output of the run, and the last records of
      each rank log.
   2. If the cause needs a change of xDiT source code: item: 4.3 applies, and Step 51 owns the change.
   3. If the cause contradicts a statement of the specification or an answer of a gate step: this is a change of an
      earlier decision. The agent tells the user the problem and a suggestion, with all effects on the requirements,
      the specification, the plan and the code (plan.md: 3.4.2).
   4. If the cause is a defect of the code of an earlier step: the agent tells the user the defect and a correction,
      and it corrects the code only with the approval of the user. Then the user or the agent deletes the configuration directory of the failed run (harness_tests.md: 7.3.1), and the run repeats, with a permission of its own.
   5. The milestone is not passed until one run meets all criteria of item: 5.
8. **Answers to single-step questions.**
   1. Q31.1: The four cases of harness_tests.md: 7.3.4.2. Each rank then dumps 10 calls: 4, 4, 1 and 1, in the order of the cases, as the call numbers of Spike A show ([wan22-spike-a-results.md](../_facts/wan22-spike-a-results.md)).
   2. Q31.2: Yes. The directory stays until Step 41 is complete (harness_tests.md: 4.5; [step_41.md](step_41.md): 6.3).
   3. Q31.3: 10 minutes in the driver (harness_tests.md: 7.3.2). The outer `timeout` has 13 minutes by default, or the longer limit of harness_tests.md: 7.3.3 if the grace period is longer than 40 seconds.
   4. Q31.4: M1 succeeds only if each selected call of each rank reaches DUMPED and then FIDELITY_PASSED. For a call that does not reach both, and for a case with NOT_REACHED or UNRESOLVABLE_PATH, item: 7 applies: the agent stops and shows the evidence, and the user decides.
      Reason: all 408 replays of Spike A were bitwise equal (_facts/wan22-spike-a-results.md: fact 4), so another status needs an investigation. Spike A replayed the calls in the order of their starts, and the harness replays them in the order of their DUMPED records ([instance_a_5_2.md](../instance_a_5_2.md): 5.2.1.3). Thus Spike A does not prove that the replays in this order are equal.
   5. Q31.5: The duration of each phase on each rank, for the phases with a deadline of TD100.1 against this deadline. For phase=run, the last `duration_excluded` is subtracted before the comparison ([requirements_RL.md](../requirements_RL.md): RL70); the number of the selected calls of each case on each rank, against the numbers in the answer to Q31.1; the size of the data files (about 35 GB for 8 ranks, calculated from Spike A); the statuses of each rank.
