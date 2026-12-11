# Stage 8: Wan2.2 module and closure

Master index: [plan.md](../plan.md). This file holds Steps 80-85. The stage adds the test module of the two Wan2.2
configurations of [index.md](../index.md) section 2.2.3, the GPU test of the alignment, the full pytest run on the
real model (milestone M4) with tolerances that the user sets, the limitations document (HL70) with the documentation
of the content identifiers (TD75.4), and the closure check of the plan.

## Step 80: Specification gate: Wan2.2 module and closure

1. **Type and goal.** `gate`. The step gets the answers to the single-step questions of Steps 81-85. It defines
   no shared entity and contains no coding.
2. **Prerequisites.** None for the questions of Steps 81, 82, 84 and 85. The questions Q83.2-Q83.4 use the run
   times and the sizes of the data files that Steps 31, 41 and 61 record; ask them after Step 61.
3. **Shared entities.** This step defines none. Steps 81-85 use these entities of other gate steps:
   1. Step 17: E17.1 (content identifiers; Step 84);
   2. Step 46 ([stage_3_rank_hardening.md](stage_3_rank_hardening.md)): E46.2 (list of the tests of the harness;
      Steps 82 and 85) and E46.5 (selection of the tests that need a GPU, and the command of the CPU run; Steps 82,
      83 and 85);
   3. Step 52: E52.8 (the document that tells the user about the 10-minute timeout of the NCCL process group;
      Step 84);
   4. Step 62: E62.4 (how pytest loads the plugin; Step 81);
   5. Step 32: only E32.4.2.4 (IB18 with the reference dtype `float16`; Step 84);
   6. Step 42: E42.6 (the rule of the dtype audit, for the entry of the IB30 limitation; Step 84).
4. **Single-step questions.**
   1. Step 81:
      1. **Q81.1.** Which tolerances, fidelity check override flags, deadlines and parameters of B does the module
         have before M4 sets them? Evidence: the values of the example "only show the syntax. They are not tuned
         values" ([test_definition.md](../test_definition.md) section 2.1.1). Candidates: the defaults
         (`harness.Tolerance()`, no flag, no deadline, no `reference`), with which a case usually fails until the user
         sets the tolerances ([test_definition.md](../test_definition.md) section 5.1.3), or the values of the
         example.
   2. Step 82:
      1. **Q82.1.** What does the test of the alignment of 512 bytes assert? Evidence:
         [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 21.3) says only "The test of the
         alignment of 512 bytes needs a GPU". Candidates: (a) the data pointers of device tensors of several sizes
         have the remainder 0 modulo `device.alignment()` of their device; (b) inputs with device tensors that go
         through `save_inputs()` and `read_inputs()` give no warning of `alignment_warnings()`, also for a view at a
         storage offset; (c) both.
   3. Step 83:
      1. **Q83.1.** What is the success of M4: each of the 8 cases passed with the tolerances that the user set,
         or each case has an outcome that the user accepts (for example a failure that is a documented limitation,
         HL70)? Is a separate run with `--xdit_allow_rerun` part of the success? Evidence:
         [index.md](../index.md) section 2.1.2 fixes only that version 1 "must run end to end" for these
         configurations.
      2. **Q83.2.** How are the tolerances set: who proposes the values from the metrics files, with which margin
         above the measured values, how many runs the step can use, and do these runs use `--xdit_no_cache_passed`?
         Evidence: the user sets the tolerances from the metrics that the test reports
         ([test_definition.md](../test_definition.md) section 5.1.3; UC6), and a rerun compares the stored data again
         with other tolerances (UC7); no source gives a procedure. Without `--xdit_no_cache_passed`, a passed case
         loses its data files and a rerun skips it (PI30).
      3. **Q83.3.** Which `--xdit_data_dir` and `--xdit_metrics_dir` does the run use, and do the metrics files of
         the milestone stay? Evidence: the defaults are `./_data` and `./_metrics` relative to the working directory
         (PI20.2); no source gives the directories of a milestone or the disk space that the data files need.
      4. **Q83.4.** Which time limit does the plain `timeout` of the command have, and do the two configurations
         run in one session or in two? Evidence: the launcher bounds each instance (TD100, TD110), and no source
         defines a limit for the pytest process.
      5. **Q83.5.** Who decides a change of a fidelity check override flag or of a deadline of the module when the
         run shows FIDELITY_FAILED or a missed deadline? Evidence: the flags and the deadlines of the example are not
         tuned values ([test_definition.md](../test_definition.md) section 2.1.1); UC10 and TD100 make them
         parameters of the configuration and name no rule for their values.
   4. Step 84:
      1. **Q84.1.** Which file holds the limitations of version 1 and the accepted deviations (HL70), and for which
         reader? Evidence: HL70 requires the documentation and names no file. [index.md](../index.md) section 2.3.12
         lists requirement identifiers only, and `future_work/index.md` lists future work. Candidates: a section of
         `index.md`, a file of the specification, or `tests/component/README.md`. Item 1.2 of E52.8 (Step 52) asks
         for the document of one limitation, the 10-minute timeout of the NCCL process group; the two answers must
         agree.
      2. **Q84.2.** Does the document also list the responsibilities of the user that the sources state (for
         example UC7, HL15, TD70, TD200, RL80, IB15, TM70.2, PI60.2, FD10, and
         [test_definition.md](../test_definition.md) sections 1.4.3, 1.6.1 and 5.1.4)? Evidence: HL70 names
         limitations and deviations only.
      3. **Q84.3.** Is the definition of the content identifiers at the location of E17.1 the documentation that
         TD75.4 requires, or does the user want it in a second place? Evidence: TD75.4 says "consistent and
         documented" and names no place.
      4. **Q84.4.** Who applies the document items of [spec_update.md](../../spec_update.md) that no other step
         owns: Step 84, with the approval of the user for each edit, or the specification sessions of the user? The
         items: `index.md`: 1-3; `harness_tests.md (new file)`: 7; `future_work/index.md`: 7 with its two links from
         [instance_a.md](../instance_a.md) sections 6.5 and 7.8; `processes.md`: 21 ("Document it"); and each item of
         a section whose file the plan uses only as an outdated hint, if no gate step resolved it. The document of
         `processes.md`: 20 is E52.8.1.2 (Step 52) and is not asked again here. Evidence:
         [AGENTS.md](../../AGENTS.md) requires that documents stay synchronized with the code, and no source names
         the owner of these edits.
   5. Step 85:
      1. **Q85.1.** Where does the closure check record its result: only in the report to the user, in
         [plan.md](../plan.md), or in a file? Evidence: no source defines a record of the closure.
      2. **Q85.2.** Where is a decision of the user recorded that an item of the section `harness_tests.md (new
         file)` of [spec_update.md](../../spec_update.md) needs no test? Candidates: Step 85.5, or the
         harness test list of E46.2. Evidence: the gate rules of [plan.md](../plan.md) section 3.3.4 define a place
         only for the locations of the entities and for the answers to single-step questions.
5. **Procedure.** The gate rules of [plan.md](../plan.md) section 3.3.4 apply:
   1. The agent asks the user each question of item 4 and writes each answer into the step that uses it: item 5
      of Steps 81, 82, 84 and 85 (`code`, `test` and `doc` steps), and Step 83.8 (`milestone` step).
   2. A step is blocked only by the questions and the entities that it uses ([plan.md](../plan.md) section 3.3.5);
      item 2 of each of the Steps 81-85 names them.
   3. If an answer shows an entity that more than one step uses, the specification gets its definition first, and
      item 6 gets a row for it.
   4. Each edit of this file is part of a plan that the user approves ([plan.md](../plan.md) section 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|

7. **Pass criteria.** Item 5 of each of the Steps 81, 82, 84 and 85, and Step 83.8, has an answer for each
   question of that step.

## Step 81: Test module `test_c_wan22_i2v.py` and the collect-only check

1. **Type and goal.** `code`. The step adds the test module of the two configurations of
   [index.md](../index.md) section 2.2.3, and it checks the collection of the module.
2. **Prerequisites.** Steps 63 and 64 (`harness.configuration`, `harness.Tolerance`, `harness.Deadlines`,
   `harness.Reference`), Step 74 (plugin) and Step 77 (`test_c` and the fixtures). Gates: Step 62 (E62.4) and Step 80
   (Q81.1).
3. **Target files.**
   1. `xDiT/tests/component/test_c_wan22_i2v.py`. The directory and the pattern `test_c_<model>.py` are mandated
      ([test_definition.md](../test_definition.md) section 1.2); the part `wan22_i2v` is suggested.
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (UC3, UC4, TD10, TD20, TD30, TD60, TD90, PI50, PI60.1).
   2. Up-to-date specification: [index.md](../index.md) section 2.2.3; [test_definition.md](../test_definition.md)
      sections 1.2, 1.5, 1.8, 2.1, 2.2 and 3.3.
   3. Entities: E62.4 (Step 62). The module is collected with the plugin that Step 74 loads as E62.4 defines; the
      module itself has no code for the load.
5. **Answers to single-step questions.**
   1. Q81.1: not answered (asked in Step 80).
6. **Scope and key invariants.**
   1. The module is the example of [test_definition.md](../test_definition.md) section 2.1, which "defines the
      configurations of index.md, section 2.2.3":
      1. the classes `TestWan22Default` with the entry `wan2_2.default.gfx950` and `TestWan22QuantGemmQuantAttn`
         with the entry `wan2_2.quantgemm_quantattn.gfx950`;
      2. `yaml_path` is the CI file of the development machine, `/app/.ci/benchmark_configs/wan2_2.yaml`
         ([test_definition.md](../test_definition.md) section 2.2.1);
      3. `overrides={"args": {"num_inference_steps": 5}}` in both configurations
         ([index.md](../index.md) section 2.2.3; [test_definition.md](../test_definition.md) section 3.3);
      4. the components and their output names: `pipe.transformer` with `[0]`, `pipe.transformer.blocks[0]` with
         `""`, `pipe.transformer_2:5` with `[0]`, and `pipe.vae.decode` with `[0]`
         ([test_definition.md](../test_definition.md) sections 2.1.2, 2.1.3 and 5.2.4);
      5. the two configurations share their values through plain Python values
         ([test_definition.md](../test_definition.md) section 1.6).
   2. The tolerances, the fidelity check override flags, the deadlines and the parameters of B follow the answer of
      Q81.1. Step 83 sets the final values with the user.
   3. The module imports only `harness` and the standard library. The collection builds no model, imports no xDiT
      runtime and starts no GPU work ([test_definition.md](../test_definition.md) section 1.8).
   4. The collection gives 8 cases, with the node IDs `<module path>::<class name>::test_c[<configuration
      name>/<component path>]` ([test_definition.md](../test_definition.md) section 1.5; PI50). The four component
      paths have only characters that PI50.1 keeps unchanged.
   5. **Limits of the step.** The step starts no instance. The collect-only check is a command of item 9 and not a
      test file of the harness, because it needs the CI file of the development machine.
7. **Estimated production code lines.** About 40 lines of the test module; no harness code.
8. **Required tests.** The collect-only check of item 9.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest --collect-only -q xDiT/tests/component/test_c_wan22_i2v.py`, started as the
      packaging of Step 01 defines. Expected: exit code 0 and exactly these 8 test case IDs, 4 in each class:
      `wan2_2.default.gfx950/<path>` and `wan2_2.quantgemm_quantattn.gfx950/<path>` for the paths of item 6.1.4.
   2. Command: the same collection through `pytest.main()` in one fresh interpreter, followed by a check that
      `sys.modules` has no `torch` and no `xfuser` module and none of their submodules. The check holds for the
      imports that this collection causes.
   3. Checklist: the entries, the override, the class names, the component paths and the output names are those of
      [test_definition.md](../test_definition.md) section 2.1; the values of Q81.1 are those of its answer; the
      module has no import of torch or xfuser.

## Step 82: GPU test of the alignment

1. **Type and goal.** `test`. The step adds the test of the alignment of 512 bytes of the device allocator
   (FD30.4), which needs a GPU.
2. **Prerequisites.** Step 16 (`device.alignment()`), Steps 19 and 20 (`save_inputs()`, `read_inputs()`), Step 44
   (`alignment_warnings()`). Gates: Step 01 (E01.2.1.4: the place of the tests that need a GPU), Step 46 (E46.2,
   E46.5) and Step 80 (Q82.1).
3. **Target files.**
   1. `<harness tests>/test_gpu_alignment.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL140, FD30.1, FD30.4).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.8.3.7 and 7.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 16, 21.3).
   4. Entities: E46.2 (its table gives the items 16 and 21.3 to this step) and E46.5 (Step 46).
5. **Answers to single-step questions.**
   1. Q82.1: not answered (asked in Step 80).
6. **Scope and key invariants.**
   1. `device.alignment()` gives 512 bytes for a `cuda` device, from the allocator of torch 2.13 and a probe with
      ROCm ([instance_a.md](../instance_a.md) section 2.8.3.7). The test checks this value against the real
      allocator of the device. Its assertions follow the answer of Q82.1.
   2. The test needs one GPU. Reason for the GPU: the alignment is a property of the device allocator, and the
      tests of the harness run on CPU unless the tested behavior needs a GPU (HL140;
      [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 16).
   3. The module makes no device tensor during the import or the collection, so that a collection without a GPU
      works.
   4. The selection of this test, and its exclusion from the CPU run of the tests of the harness, follow E46.5.
   5. **Limits of the step.** The CPU tests of the alignment warning (other remainders, tensors with 0 elements)
      belong to Step 44. The other GPU-only tests of the data files belong to Step 50.
7. **Estimated production code lines.** 0 (test code only).
8. **Required tests.** The assertions of the answer of Q82.1.
9. **Verification command and reviewer checklist.**
   1. Command: `/opt/brr/brr run --gpus 1 -- python -m pytest <harness tests>/test_gpu_alignment.py`, started as
      the packaging of Step 01 defines, with the selection of E46.5.
   2. Command: the CPU run of the tests of the harness, as E46.5 defines it, does not run this test.
   3. Checklist: the test passed on a GPU and is not counted when it is skipped or deselected; no assertion only
      repeats the constant of `device.alignment()`; the collection works without a GPU.

## Step 83: Milestone M4: full pytest run on Wan2.2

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

## Step 84: Limitations document (HL70) and documentation of the content identifiers (TD75.4)

1. **Type and goal.** `doc`. The step writes the document of the limitations of version 1 and of the accepted
   deviations (HL70), and it makes sure that the content identifiers of the data files are documented (TD75.4).
2. **Prerequisites.** Step 83. Gates: Step 17 (E17.1), Step 32 (only E32.4.2.4), Step 42 (E42.6),
   Step 52 (only E52.8.1.2) and Step 80 (Q84.1-Q84.4). The step reads the answers of Q34.1, Q51.1, Q56.2
   and Q74.1 in the steps that hold them (Steps 34, 51, 56 and 74).
3. **Target files.** The files of the answers of Q84.1, Q84.3 and Q84.4. Each modification of a document needs
   the explicit approval of the user ([AGENTS.md](../../AGENTS.md)).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL70, TD75.4).
   2. Up-to-date specification: [index.md](../index.md) sections 2.1.3 and 2.3; [instance_a.md](../instance_a.md)
      sections 2.3, 3.3.4, 6.5 and 7.8; [component_paths.md](../component_paths.md) section 5.2.6.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`index.md`: 1-3; `instance_b.md`: 6, 15;
      `processes.md`: 20, 21; `files.md`: 12; `unsupported.md`: 11; `future_work/index.md`: 7;
      `harness_tests.md (new file)`: 1, 7).
   4. Design basis: [prototype_changes.md](../prototype_changes.md) section 3.
   5. Entities: E17.1 (Step 17), E32.4 (Step 32), E42.6 (Step 42), E52.8 (Step 52).
   6. Rules for documents: [AGENTS.md](../../AGENTS.md), [_specification/AGENTS.md](../AGENTS.md).
5. **Answers to single-step questions.**
   1. Q84.1: not answered (asked in Step 80).
   2. Q84.2: not answered (asked in Step 80).
   3. Q84.3: not answered (asked in Step 80).
   4. Q84.4: not answered (asked in Step 80).
6. **Scope and key invariants.**
   1. **Limitations.** "A wrong report is acceptable as a documented limitation", and "A deviation from some
      requirements that a working test needs is permitted with a due documentation" (HL70). The document has an entry
      for each of these:
      1. the limitations of version 1 that [index.md](../index.md) section 2.3 names: items 2.3.1-2.3.11, and the
         requirements of item 2.3.12 (HL15, HL50, TD100.3, CP80.5, IB15, IB30, RL70, RL80, RL100, FD30.3, FD30.5 and
         FD30.7);
      2. the limitations that the requirements state in other places: the paragraph "Limitation of version 1" of
         RL65, and pytest 7.0 or later (PI50);
      3. the limitations sections of the up-to-date specification: [instance_a.md](../instance_a.md) sections 6.5
         and 7.8, and [component_paths.md](../component_paths.md) section 5.2.6;
      4. the limitations that [spec_update.md](../../spec_update.md) asks to document: the 10-minute timeout of the
         NCCL process group (`processes.md`: 20), in the document that the location of E52.8 names, and the default
         port 29500 of torchrun, with which two instances on one node at the same time collide (`processes.md`: 21);
      5. the limitations of the prototype that stay ([prototype_changes.md](../prototype_changes.md) section 3);
      6. each limitation that item 6 of a step of this plan names as a limitation that Step 84 documents. The step
         texts name these: a configuration whose unsupported setting comes only from the inside of a `gemm_config`
         file, or that xDiT itself rejects, can end as a crash and not as UNSUPPORTED (Step 43;
         [instance_a.md](../instance_a.md) section 3.3.4.3; [spec_update.md](../../spec_update.md) `unsupported.md`:
         11); in the replay, tensors of different dtypes or of different storages do not share memory (Step 44;
         FD30.5); the warnings of the dtype audit are not recorded, and only B produces them (Step 45; IB30;
         [spec_update.md](../../spec_update.md) `instance_b.md`: 6). The entry for the audit refers to the rule at
         the location of E42.6;
      7. each wrong report and each deviation from a requirement that a step, a spike or a milestone found and that
         the user accepted: the facts that Steps 03, 04, 31, 41, 61 and 83 recorded; each candidate of Step 51 that
         the user closed as a limitation (Q51.1); and each answer of the user to a gate step that accepts a
         limitation. The step texts name these points: Q34.1 (`allow_tf32` during a forward pass of one component;
         [spec_update.md](../../spec_update.md) `instance_b.md`: 15), E32.4.2.4 (IB18 with the reference
         dtype `float16`), Q56.2 (if its answer makes a point a responsibility of the user) and Q74.1 (if its answer
         gives the pytest version only documentation);
      8. the responsibilities of the user, if the answer of Q84.2 includes them.
   2. An entry states the limitation and refers to the requirement or the section that defines it. It holds no
      second definition of a rule. The document describes the current state only.
   3. **Content identifiers** (TD75.4: "consistent and documented"). The content identifiers are in
      `harness/data_files.py` ([instance_a.md](../instance_a.md) section 2.3). The step compares them with the
      definition at the location that the table of Step 17 records for E17.1: the same strings, and for each
      identifier the content of its file ([spec_update.md](../../spec_update.md) `files.md`: 12). A second place of
      documentation follows the answer of Q84.3.
   4. **Document items without another owner.** The items of Q84.4, if its answer gives them to this step.
   5. **Limits of the step.** The step changes no code. If the code and a document disagree, the agent tells the
      user and asks which of the two changes ([AGENTS.md](../../AGENTS.md)).
7. **Estimated production code lines.** 0.
8. **Required tests.** None as code: a test that reads the text of a document is a test of source text, which the
   testing skill excludes ([SKILL.md](../../../../.github/skills/testing/SKILL.md)). The checks of item 9 replace
   it.
9. **Verification command and reviewer checklist.**
   1. Command: none.
   2. Checklist: each item of 6.1.1-6.1.7 has an entry or a recorded decision of the user to leave it out; each
      entry cites its source; each content identifier of `harness/data_files.py` is in the documentation with the
      same string; each edit of a document has the approval of the user; the references follow the format of
      [_specification/AGENTS.md](../AGENTS.md).

## Step 85: Closure check

1. **Type and goal.** `test`. The step checks that the plan is complete: all gate steps are passed, no deferred
   part is open, and each harness-test item of [spec_update.md](../../spec_update.md) has a test or a recorded
   decision of the user.
2. **Prerequisites.** Steps 01-84. Gates: Step 46 (E46.2, E46.5) and Step 80 (Q85.1, Q85.2).
3. **Target files.** None, unless the answer of Q85.1 names a file.
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL90, HL140).
   2. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 1-24).
   3. Plan: [plan.md](../plan.md) (section 3.3: gate rules; section 4: tracker) and the stage files.
   4. Entities: E46.2 (Step 46, the list of the tests of the harness with its table of items and steps) and E46.5
      (Step 46, the command that runs all CPU tests of the harness).
5. **Answers to single-step questions.**
   1. Q85.1: not answered (asked in Step 80).
   2. Q85.2: not answered (asked in Step 80).
6. **Scope and key invariants.**
   1. **Gate steps.** For each step of the type `gate` in the tracker of [plan.md](../plan.md) section 4:
      1. each row of its location table has a file and a section, and the text at that location defines the entity;
      2. each single-step question has its answer in the step that uses it: item 5 of a `code`, `test` or `doc`
         step, item 8 of a `spike` or `milestone` step ([plan.md](../plan.md) section 3.3.4.4). No stage file holds
         the mark of an open question.
   2. **Deferred parts.** For each statement in item 6 of a step that the step does not implement a part and that
      another step does: the named step has the status `done`, and its scope and its tests cover the part. Step 51
      (xDiT changes) is done, or it is closed as not needed with a result that lists each candidate and the decision
      of the user for it (Step 51.6.5). Each stop for an xDiT change (HL90) has a decision of the user.
   3. **Harness-test items.** For each item and sub-item 2-5 and 8-24 of the section `harness_tests.md (new file)`
      of [spec_update.md](../../spec_update.md), the check names one of these: the test (file and test name) that
      covers it; for an item that states a rule for the tests (for example items 5 and 16), the place that meets the
      rule; or the recorded decision of the user (Q85.2). The list of the tests of the harness at the location of
      E46.2, and the table of E46.2 that gives each item to steps, are the start; the check compares them with the
      test code of the named steps. Items 1 and 7 are document items (item 6.4); item 6 needs no action. The check
      looks at these parts with special care, because a test of the item as a whole can leave them out:
      1. 9.3: the limitations of [component_paths.md](../component_paths.md) section 5.2.6; the attribute wrapper
         for a method that a wrapper with `__getattr__` forwards, for a classmethod, and for a bound method stored
         under another name (the interception, not only the path check);
      2. 10: CALL_A_NOT_FOUND for a call that A dumped and that has CASE_CALLS_MISMATCH in A;
      3. 12: no record `exception=` for the end after `finished=true`;
      4. 15: the call-level status for an open call from a caught `BaseException` that is not an `Exception`, after
         a crash or a hang in phase=cleanup;
      5. 16: the list of the tests that need a GPU, with the reason for each (Steps 50 and 82);
      6. 17: in a separate interpreter, `import harness.support` and `import harness.rank_input` load no `pytest`
         module;
      7. 19: an abbreviation of the flag of a forced setting gives UNSUPPORTED; in B, `gemm_quantization` `none`
         and a removed `cross_attention_backend` match, and an `args` key `cross-attention-backend` gives
         UNSUPPORTED;
      8. 21.2: two storages that start at the same address with different dtypes;
      9. 21.4: each kind of value that FD30.3 does not permit gives UNSUPPORTED;
      10. 21.6: two warnings of one call in one record, no warning in the next record of the call, and the warnings
          of PM90 (Steps 66 and 67 hold the parts of the pytest side);
      11. 24.7: a read with `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` in a rank that the test starts directly, without the
          launcher.
   4. **Document items.** Each item that Q84.4 lists is done or has a recorded decision of the user.
   5. **Result.** The check changes no code and no test. For each open point it reports the step that owns it. The
      user decides the next action. The record of the result follows the answer of Q85.1.
7. **Estimated production code lines.** 0.
8. **Required tests.**
   1. The checks of items 6.1-6.4.
   2. The complete test run of the harness on CPU, with the command that the location of E46.5 gives, and the
      GPU-only tests of Steps 50 and 82 through `/opt/brr/brr run --gpus 1`. A skipped or deselected test does not
      count as a test of its item.
9. **Verification command and reviewer checklist.**
   1. Command: `grep -n -E "Q[0-9]+\.[0-9]+: not answered" _specification/plan/stage_*.md`, started in
      `xDiT/tests/component`, finds no line.
   2. Command: the test runs of item 8.2, started as the packaging of Step 01 defines.
   3. Checklist: each gate step has a complete location table; each deferred part names a step with the status
      `done`; each item of 6.3 has a test that ran and passed, or a recorded decision of the user; each item of 6.4
      is done or decided; the report lists every open point with its step.
