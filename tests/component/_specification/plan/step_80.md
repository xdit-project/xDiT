# Step 80: Specification gate: Wan2.2 module and closure

Plan rules: [plan.md](../plan.md). Stage overview: [stage_8_wan22_and_closure.md](stage_8_wan22_and_closure.md).

1. **Type and goal.** `gate`. The step gets the answers to the single-step questions of Steps 81-85. It defines
   no shared entity and contains no coding.
2. **Prerequisites.** None for the questions of Steps 81, 82, 84 and 85. The questions Q83.2-Q83.4 use the run
   times and the sizes of the data files that Steps 31, 41 and 61 record; ask them after Step 61.
3. **Shared entities.** This step defines none. Steps 81-85 use these entities of other gate steps:
   1. Step 17: E17.1 (content identifiers; Step 84);
   2. Step 46 ([step_46.md](step_46.md)): E46.2 (list of the tests of the harness;
      Steps 82 and 85) and E46.5 (selection of the tests that need a GPU, and the command of the CPU run; Steps 82,
      83 and 85);
   3. Step 52: E52.8 (the document that tells the user about the 10-minute timeout of the NCCL process group;
      Step 84);
   4. Step 62: E62.4 (how pytest loads the plugin; Step 81);
   5. Step 32: only E32.4.2.4 ([requirements_IB.md](../requirements_IB.md): IB18 with the reference dtype `float16`; Step 84);
   6. Step 42: E42.6 (the rule of the dtype audit, for the entry of the IB30 limitation; Step 84).
4. **Single-step questions.**
   1. Step 81:
      1. **Q81.1.** Which tolerances, fidelity check override flags, deadlines and parameters of B does the module
         have before M4 sets them? Evidence: the values of the example "only show the syntax. They are not tuned
         values" ([test_definition_2_1.md](../test_definition_2_1.md): 2.1.1). Candidates: the defaults
         (`harness.Tolerance()`, no flag, no deadline, no `reference`), with which a case usually fails until the user
         sets the tolerances ([test_definition_5_1.md](../test_definition_5_1.md): 5.1.3), or the values of the
         example.
   2. Step 82:
      1. **Q82.1.** What does the test of the alignment of 512 bytes assert? Evidence:
         [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 21.3 says only "The test of the
         alignment of 512 bytes needs a GPU". Candidates: (a) the data pointers of device tensors of several sizes
         have the remainder 0 modulo `device.alignment()` of their device; (b) inputs with device tensors that go
         through `save_inputs()` and `read_inputs()` give no warning of `alignment_warnings()`, also for a view at a
         storage offset; (c) both.
   3. Step 83:
      1. **Q83.1.** What is the success of M4: each of the 8 cases passed with the tolerances that the user set,
         or each case has an outcome that the user accepts (for example a failure that is a documented limitation,
         [requirements_HL.md](../requirements_HL.md): HL70)? Is a separate run with `--xdit_allow_rerun` part of the success? Evidence:
         [index.md](../index.md): 2.1.2 fixes only that version 1 "must run end to end" for these
         configurations.
      2. **Q83.2.** How are the tolerances set: who proposes the values from the metrics files, with which margin
         above the measured values, how many runs the step can use, and do these runs use `--xdit_no_cache_passed`?
         Evidence: the user sets the tolerances from the metrics that the test reports
         (test_definition_5_1.md: 5.1.3; [requirements_UC.md](../requirements_UC.md): UC6), and a rerun compares the stored data again
         with other tolerances (UC7); no source gives a procedure. Without `--xdit_no_cache_passed`, a passed case
         loses its data files and a rerun skips it ([requirements_PI.md](../requirements_PI.md): PI30).
      3. **Q83.3.** Which `--xdit_data_dir` and `--xdit_metrics_dir` does the run use, and do the metrics files of
         the milestone stay? Evidence: the defaults are `./_data` and `./_metrics` relative to the working directory
         (PI20.2); no source gives the directories of a milestone or the disk space that the data files need.
      4. **Q83.4.** Which time limit does the plain `timeout` of the command have, and do the two configurations
         run in one session or in two? Evidence: the launcher bounds each instance ([requirements_TD.md](../requirements_TD.md): TD100, TD110), and no source
         defines a limit for the pytest process. When `timeout` stops the command, a Python program without a handler for SIGTERM ends at once, and its ranks can still use the GPUs. The grace period is long enough for the normal stop of torchrun, but it does not limit the time that a rank needs to end after SIGKILL
         ([processes_new.md](../processes_new.md): 3; [torchrun-signals-rank-cleanup.md](../_facts/torchrun-signals-rank-cleanup.md): facts 2, 10; [harness_tests.md](../harness_tests.md): 7.2.6). How does the command prevent that it ends while ranks still use the GPUs? The answer to Q61.5 ([step_61.md](step_61.md): 8.5) can apply here too.
      5. **Q83.5.** Who decides a change of a fidelity check override flag or of a deadline of the module when the
         run shows FIDELITY_FAILED or a missed deadline? Evidence: the flags and the deadlines of the example are not
         tuned values (test_definition_2_1.md: 2.1.1); UC10 and TD100 make them
         parameters of the configuration and name no rule for their values.
   4. Step 84:
      1. **Q84.1.** Which file holds the limitations of version 1 and the accepted deviations (HL70), and for which
         reader? Evidence: HL70 requires the documentation and names no file. index.md: 2.3.12
         lists requirement identifiers only, and `future_work/index.md` lists future work. Candidates: a section of
         `index.md`, a file of the specification, or `tests/component/README.md`. E52.8.1.2 (Step 52) asks
         this for one limitation, the 10-minute timeout of the NCCL process group ([known_limitations.md](../known_limitations.md): 28); the two answers must
         agree.
      2. **Q84.2.** Does the document also list the responsibilities of the user that the sources state (for
         example UC7, HL15, TD70, TD200, [requirements_RL.md](../requirements_RL.md): RL80, IB15, [requirements_TM.md](../requirements_TM.md): TM70.2, PI60.2, [requirements_FD.md](../requirements_FD.md): FD10, and
         [test_definition_1.md](../test_definition_1.md): 1.4.3, 1.6.1 and test_definition_5_1.md: 5.1.4)? Evidence: HL70 names
         limitations and deviations only.
      3. **Q84.3.** Is the definition of the content identifiers at the location of E17.1 the documentation that
         TD75.4 requires, or does the user want it in a second place? Evidence: TD75.4 says "consistent and
         documented" and names no place.
      4. **Q84.4.** Who applies the document items of [spec_update.md](../../spec_update.md) that no other step
         owns: Step 84, with the approval of the user for each edit, or the specification sessions of the user? The
         items: [su_index.md](../../su_index.md): 2-3; [su_future_work_index.md](../../su_future_work_index.md): 7 with its two links from
         [instance_a_6_5.md](../instance_a_6_5.md): 6.5, [instance_a_7_8.md](../instance_a_7_8.md): 7.8; [su_processes.md](../../su_processes.md): 21 ("Document it"); and each item of
         a section whose file the plan uses only as an outdated hint, if no gate step resolved it. The document of
         su_processes.md: 20 is E52.8.1.2 (Step 52) and is not asked again here. Evidence:
         [AGENTS.md](../../AGENTS.md) requires that documents stay synchronized with the code, and no source names
         the owner of these edits.
   5. Step 85:
      1. **Q85.1.** Where does the closure check record its result: only in the report to the user, in
         plan.md, or in a file? Evidence: no source defines a record of the closure.
      2. **Q85.2.** Where is a decision of the user recorded that an item of su_harness_tests_new_file.md needs no test? Candidates: [step_85.md](step_85.md): 5, or the
         harness test list of E46.2. Evidence: the gate rules of [plan_step_gate.md](../plan_step_gate.md): 3.3.4 define a place
         only for the locations of the entities and for the answers to single-step questions.
5. **Procedure.** The gate rules of plan_step_gate.md: 3.3.4 apply:
   1. The agent asks the user each question of item: 4 and writes each answer into the step that uses it: [step_81.md](step_81.md): 5, [step_82.md](step_82.md): 5, [step_84.md](step_84.md): 5 and step_85.md: 5 (`code`, `test` and `doc` steps), and [step_83.md](step_83.md): 8 (`milestone` step).
   2. A step is blocked only by the questions and the entities that it uses (plan_step_gate.md: 3.3.5);
      step_81.md: 2, step_82.md: 2, step_83.md: 2, step_84.md: 2 and step_85.md: 2 name them.
   3. If an answer shows an entity that more than one step uses, the specification gets its definition first, and
      item: 6 gets a row for it.
   4. Each edit of a plan document is part of a plan that the user approves (plan.md: 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|

7. **Pass criteria.** step_81.md: 5, step_82.md: 5, step_84.md: 5, step_85.md: 5, and step_83.md: 8, has an answer for each
   question of that step.
