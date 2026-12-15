# Step 61: Milestone M3: the launcher runs A, then B, on Wan2.2

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `milestone`. Show that the launcher (Step 58) runs instance A and then instance B of the real
   model, without pytest, and leaves the rank logs and data files that the requirements define.
2. **Prerequisites.** Steps 41 (M2), 51, 52 (Q61.1-Q61.5, E52.1-E52.4, E52.8), 54, 58, 59, 60. Step 01 (E01.4), if
   the answer of Q61.1 gives M3 a driver file.
3. **What runs.**
   1. The configuration `wan2_2.default.gfx950` ([index.md](../index.md) section 2.2.3) with the override
      `num_inference_steps: 5`, on 8 GPUs, with the cases of M1 and M2 unless the answer of Q61.1 says otherwise.
   2. The launcher of A, and then the launcher of B for the same cases if at least one call on a rank of A has
      DUMPED (TD115). The answers of Q61.1-Q61.3 say which code builds the launcher inputs, starts the launchers and
      applies TD115.
   3. A data directory without rank logs of the configuration, because the launcher fails when a rank log of its
      instance exists (RL10).
   4. No pytest and no configuration fixture.
4. **Permission and command rules.**
   1. Each run needs the permission of the user and uses `/opt/brr/brr run --gpus 8 -- <command>`
      ([plan.md](../plan.md) section 3.5.1).
   2. The command has a plain outer time limit (answer of Q61.5). Reason: the deadlines of the launcher are under
      test in this step.
   3. If a run shows that xDiT source code must change, the agent stops and asks the user (HL90; Step 51).
5. **Success criteria.**
   1. The launcher of A exits with 0 (TD140). Each of the 8 rank logs of A has `finished=true`, the results of M1
      (Step 31), and no record of the launcher (TD120.3).
   2. The launcher of B starts (TD115) and exits with 0. Each of the 8 rank logs of B has `finished=true`, the
      results of M2 (Step 41), and no record of the launcher.
   3. After B, no file of a DUMPED record of B is left, and the files of `file=` of the REPLAYED records exist
      (RL120, TD150).
   4. The world sizes of A and B are 8 (RL10, HL120).
   5. No process of the instances is left after each launcher (TD110, HL130).
   6. The output of the ranks is visible while they run (HL130), if the answer of Q61.2 starts the launcher through
      `run_in_pty()`.
   7. If the answer of Q61.4 adds a run with a fault: the criteria of that answer.
6. **What to record and where.**
   1. In the facts database ([_facts/](../_facts/), by its `_rules.md`), where other sessions can reuse the result:
      the durations of the phases of A and B against the defaults of TD100; if a rank waited longer than 10 minutes
      in a barrier and how the instance ended (E52.8); the time that the GPU processes need to end after SIGTERM, if
      a run shows it (E52.4); the size of the rank input against `MAX_ARG_STRLEN`.
   2. In the report to the user: the commands, the exit codes, and each difference from item 5.
   3. When the step is complete, the agent deletes `harness/_temp/data/m3/` ([harness_tests.md](../harness_tests.md),
      section 4.5). After a failed run, it keeps the data.
7. **What to do on failure.**
   1. A failure of the harness code: report the evidence to the user, and correct the code in the step that owns it,
      with its tests. Then repeat the run with a permission for that run.
   2. A result that contradicts a requirement, the specification or a location of Step 52: stop and report the
      problem with a suggestion and all its effects ([plan.md](../plan.md) section 3.4). The user decides.
   3. A need for an xDiT change: stop and ask the user (HL90).
   4. An end as CRASHED after a wait above 10 minutes in a barrier: handle it as the location of E52.8 says, and
      record it as item 6.1 says.
8. **Answers to single-step questions.**
   1. Q61.1: not answered (asked in Step 52).
   2. Q61.2: not answered (asked in Step 52).
   3. Q61.3: not answered (asked in Step 52).
   4. Q61.4: not answered (asked in Step 52).
   5. Q61.5: not answered (asked in Step 52).
