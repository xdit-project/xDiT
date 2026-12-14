# Step 83: Milestone M4: full pytest run on Wan2.2

Plan rules: [plan.md](../plan.md). Stage overview: [stage_8_wan22_and_closure.md](stage_8_wan22_and_closure.md).

1. **Type and goal.** `milestone`. M4 runs the full pytest session of `test_c_wan22_i2v.py` on the real model, and
   the user sets the tolerances of the module.
2. **Prerequisites.** Step 61 (M3), Steps 74-79 and 81. Gates: Step 46 (E46.5, for item 4.9) and Step 80
   (Q83.1-Q83.5).
3. **What runs.**
   1. A fresh run of pytest on `xDiT/tests/component/test_c_wan22_i2v.py`: the two configurations of
      [index.md](../index.md) section 2.2.3, with 5 steps, on 8 GPUs (`ulysses_degree` 8), and the 8 cases of
      Step 81. Without `--xdit_allow_rerun`, the run is a fresh run (PI40).
   2. The tolerances. The test writes its metric values into the metrics file of each case (TM60), and the user
      sets the tolerances from them ([test_definition.md](../test_definition.md) section 5.1.3). A run with
      `--xdit_allow_rerun` compares the stored data again with the changed tolerances and starts no instance (UC7,
      PI10). The procedure follows the answer of Q83.2, and a change of a flag or a deadline that of Q83.5.
4. **Permission and command rules.**
   1. Ask the user for permission for each `/opt/brr/brr run --gpus 8 -- ...` command, each time
      ([plan.md](../plan.md) section 3.5.1).
   2. Put a plain `timeout` around the pytest command, with the limit of Q83.4. Reason: the launchers bound the
      instances (TD110), and no source defines a limit for the pytest process.
   3. Give the path of the module: `pytest.ini` of xDiT does not collect `tests/component`
      (design basis: [pytest_integration.md](../pytest_integration.md) section 1.4).
   4. Give `--xdit_data_dir` and `--xdit_metrics_dir` as Q83.3 says. The form of the command:
      `/opt/brr/brr run --gpus 8 -- timeout <limit> python -m pytest xDiT/tests/component/test_c_wan22_i2v.py
      --xdit_data_dir <dir> --xdit_metrics_dir <dir>`, started as the packaging of Step 01 defines.
   5. A fresh run deletes the configuration directories of its configurations in `--xdit_data_dir` (PI60.2.3). A
      run with `--xdit_allow_rerun` is a fresh run when each selected case has `pass=true` in all rank logs
      (PI60.2.2), so it can start the instances. Thus each pytest command of this step runs through
      `/opt/brr/brr run --gpus 8` with the permission of the user.
   6. Keep the selection of the cases the same between the fresh run and a rerun (HL15), and change no code or
      configuration that affects a fresh run between them; a change of the tolerances is the use of UC7.
   7. Run no second session with the same directories at the same time (FD10).
   8. If the milestone needs a change of the xDiT source code, stop and ask the user (HL90;
      [plan.md](../plan.md) section 3.5.4).
   9. Before the first request for the permission of item 1, run the tests of the harness on CPU with the command
      that the location of E46.5 gives. All tests must pass. Reason: a defect that a CPU test can show must not cost
      a run on 8 GPUs.
5. **Success criteria.** The criteria of the answer of Q83.1 (item 8). The sources fix only that version 1 runs
   end to end for these configurations ([index.md](../index.md) section 2.1.2).
6. **What to record and where.**
   1. Reusable results go to the facts database (`_specification/_facts`; follow its `_rules.md`;
      [plan.md](../plan.md) section 3.5.3): the run times of the phases of A and B against the deadlines of TD100,
      the size of the data files, and each behavior of the real model that a later step or a later configuration
      can use.
   2. The tolerances, flags and deadlines that the user decides go into `test_c_wan22_i2v.py`. The edit is part of
      a plan that the user approves.
   3. Each wrong report or deviation that the user accepts (HL70) is an input of Step 84.
   4. The report to the user holds the model, the hardware, each command and its result
      ([SKILL.md](../../../../.github/skills/testing/SKILL.md): "record the model, hardware, command, and result in
      the pull request" for a complete model run). The result includes the outcome of each case.
   5. The status of the step in [plan.md](../plan.md) changes with the approval of the user.
7. **What to do on failure.** Stop, and give the user the evidence: the pytest report, the rank logs and the stderr
   reason of the launcher. Do not start another fresh run before the user has the evidence, because a fresh run
   deletes the configuration directories (PI60.2.3). Then:
   1. a defect of the harness: report the step that owns the code, and a suggestion. A change of an earlier decision
      is the decision of the user ([plan.md](../plan.md) section 3.4.2);
   2. a need for an xDiT change: stop and ask the user (HL90; [plan.md](../plan.md) section 3.5.4);
   3. a wrong report that does not stop the tests: propose it to the user as a documented limitation (HL70) for
      Step 84;
   4. a tolerance that the model does not meet: the user decides the value or the outcome.
8. **Answers to single-step questions.**
   1. Q83.1: not answered (asked in Step 80).
   2. Q83.2: not answered (asked in Step 80).
   3. Q83.3: not answered (asked in Step 80).
   4. Q83.4: not answered (asked in Step 80).
   5. Q83.5: not answered (asked in Step 80).
