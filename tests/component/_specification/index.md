# xDiT component test harness: specification

This specification describes version 1 of a test harness for components of xDiT diffusion models. Start here. The documents in section: 6 give the details.

## 1. Priorities

1. The requirements in the `requirements_<ID>.md` files, indexed by [requirements.md](requirements.md), and their appendix
   [requirements_appendix_a.md](requirements_appendix_a.md) have an absolute priority over any specification text.
   Where this specification conflicts with the requirements, the requirements apply.
2. Up-to-date documents from section: 6.1 have an absolute priority over the outdated documents from section: 6.3.
4. In version 1, the testing skill in [SKILL.md](../../../.github/skills/testing/SKILL.md) does not apply to the
   harness, to its tests, or to the xDiT changes of item: 2.2.4.

## 2. Version 1

### 2.1 Building principle

1. The idea of this harness rests on many risky assumptions. Version 1 must validate these assumptions first.
2. Thus version 1 is the simplest solution that meets the requirements. It must run end to end for the
   configurations of item: 2.2.3. It handles the special cases that the requirements define, and no other
   special cases.
3. Working tests come first ([requirements_HL.md](requirements_HL.md): HL70). Test coverage has priority over correct reports. A wrong report is acceptable as
   a documented limitation.
4. Use this principle for every decision that neither the requirements nor this specification make.
5. Rejected alternatives that are worth an implementation, and the work that removes the limitations of version 1,
   are in [future_work/index_new.md](future_work/index_new.md). Items of [future_work/index.md](future_work/index.md) from outdated specification version might also apply.
6. Future versions of the harness will run dozens of configurations across dozens of models, so all the relevant
   code should be properly modularized to prevent duplication in future.
7. Known limitations that aren't a future work are documented in [known_limitations.md](known_limitations.md)

### 2.2 Scope

1. **Components.** The harness tests the components of xDiT diffusion models that run on all ranks at the same time
   (HL10). It takes each component from the model that the xDiT runner builds (HL20).
2. **Eager mode only.** In A and in B, the harness forces no warmup calls, one iteration and `use_torch_compile` off
   ([requirements_TD.md](requirements_TD.md): TD90).
3. **Few configurations must run end to end in version 1.** It is the entry `wan2_2.default.gfx950` in
   [wan2_2.yaml:23-39](../../../../.ci/benchmark_configs/wan2_2.yaml#L23-L39) and the entry
   `wan2_2.quantgemm_quantattn.gfx950` in
   [wan2_2.yaml:211-229](../../../../.ci/benchmark_configs/wan2_2.yaml#L211-L229) with the override
   `num_inference_steps: 5` (TD30). The entries have:
   1. model `Wan-AI/Wan2.2-I2V-A14B-Diffusers`;
   2. `ulysses_degree` 8 and `use_parallel_vae`;
   3. `attention_backend` `aiter_mxfp6` and `cross_attention_backend` `aiter_bf16`
   in `wan2_2.quantgemm_quantattn.gfx950`; or `attention_backend: aiter_bf16` in `wan2_2.default.gfx950`
   4. `gemm_quantization` `low=fp4,high=fp6` in `wan2_2.quantgemm_quantattn.gfx950`;
   5. 720 × 1280 pixels and 81 frames;
   6. `memory_efficient_replicated_load` in `wan2_2.quantgemm_quantattn.gfx950`.

   The entries also set 40 inference steps, `num_iterations` 1 and `use_torch_compile`. The override sets 5 steps,
   which keeps the run time of A and B low. Its effect on the numerics is expected to be small. TD90 overrides the
   other two settings. HL90 uses the term "a few first tested configurations", and this item defines these.
4. **xDiT changes.** Version 1 changes xDiT only where the configurations of item: 2.2.3 need a change (HL90). See
   [xdit_changes.md](xdit_changes.md).
5. **Other models.** The harness runs other models as they are. It reports their failures. Version 1 does not fix
   them.
6. **One node.** An instance runs on one node with one or more GPUs (HL120).
7. **Hardware.** Version 1 is built on an MI355X machine (gfx950). Later, the harness must also work on at least
   MI300X (gfx942) ([requirements_UC.md](requirements_UC.md): UC11).
8. **One input set.** The run arguments of the configuration are the only input set.
9. **Tests of the harness.** The harness has its own test set (HL140). [harness_tests.md](harness_tests.md) describes
   it.

### 2.3 Not in version 1

1. Compiled mode (UC11, [future_work/compiled_mode.md](future_work/compiled_mode.md)).
2. Instance B1, a reference at world size 1 (UC11, future_work/index.md).
3. Multiple input sets (UC11, [future_work/multiple_input_sets.md](future_work/multiple_input_sets.md)).
4. Hardware other than MI355X (UC11).
5. Benchmark scripts and determinism-check scripts. Version 1 only identifies the harness code that they will use
   (HL100).
6. Components that run on some ranks only (HL10).
7. Runs on several nodes (HL120).
8. Recovery from crashes and hangs. Version 1 detects and attributes them, but it does not recover ([requirements_IA.md](requirements_IA.md): IA80, TD120).
9. The configurations and features in [unsupported.md](unsupported.md) (TD200).
10. The pytest options `--ff` and `--nf`, `pytest-xdist` and plugins that run the tests in random order (TD85).
11. Markers of the component tests, and CI integration.
12. The requirements accept more limitations of version 1, for example in HL15, HL50, TD100.3, [requirements_CP.md](requirements_CP.md): CP80.5,
    [requirements_IB.md](requirements_IB.md): IB15, IB30, [requirements_RL.md](requirements_RL.md): RL10, RL70, RL75, RL80, RL100, [requirements_FD.md](requirements_FD.md): FD30.3, FD30.5 and FD30.7.

## 3. Terms

### 3.1 Model and configuration

1. **Runner model object.** The `xFuserModel` object that `xFuserModelRunner` creates: `runner.model`, set in
   [runner.py:97](../../../xfuser/runner.py#L97-L97). Component paths start at this object (CP10, CP40).
2. **Test module.** One pytest file with one or more configuration classes. By convention, it covers many or all
   configurations of one xDiT model (UC4, [requirements_PI.md](requirements_PI.md): PI60.1).
3. **Configuration call.** One call of the configuration decorator on a test class whose name starts with `Test`
   (TD10).
4. **Configuration.** What one configuration call defines: the merged xDiT settings, the component list with the
   output names and tolerances, the parameters of B, the fidelity check override flags and the deadlines (TD10). The
   decorated class is the configuration class. Each configuration has its own instances A and B.
5. **Merged xDiT settings.** A dictionary with the structure of an entry of a CI benchmark YAML file: the entry that
   `yaml_path` and `entry` select, changed by `overrides` (TD20, TD30). The settings apply to A and to B, and each
   instance adds its own forced settings (TD40, TD90, IB10).
6. **Configuration name.** The `name` field of the merged xDiT settings (TD60). It is unique (TD70) and follows the
   rules of TD80.

### 3.2 Instances and processes

1. **Instance.** N rank processes under torchrun that load and initialize the model once and dump the data of many
   cases (HL110, HL120). Each configuration has two instances:
   1. **instance A** runs the components as production does (IA10);
   2. **instance B** is an eager reference that computes in the reference dtype (IB10).
2. **Rank, worker, N.** A rank is a local rank of an instance. "Worker" is another name for a rank. An instance has
   N ranks with the numbers 0 to N-1. HL120 tells how the launcher gets N.
3. **Reference dtype.** The dtype in which B computes. The default is fp32 (IB10.1). The mantissa rule tells
   which data B casts to it (IB18).
4. **Launcher.** The process that runs one instance with torchrun (TD110). It enforces the deadlines and survives
   crashes and hangs of the ranks. After the instance ends, it appends statuses to the rank logs (TD120).
5. **Phase.** A stage in the life of a rank: initialization, loading, run, after_run, replay or cleanup
   (RL40-RL125). The rank records each change of phase in its rank log (RL20).
6. **Deadline.** A time limit for a phase, for a call, or for the time between two records of a rank log (TD100).
7. **Rank program.** The program that each rank of A and of B runs ([instance_a.md](instance_a.md): 2).
8. **Extension point.** A named step of the rank program where B adds or changes work
   ([instance_a_2_4.md](instance_a_2_4.md): 2.4). In A, an extension point does nothing.
9. **Rank input.** The data that the launcher gives to each rank ([instance_a_2_2.md](instance_a_2_2.md): 2.2).
10. **Runner flags.** The command-line flags of an instance without the torchrun options (TD50, HL120). The launcher
    gives them to each rank in the rank input, and the rank parses them with the parser of the xDiT runner.

### 3.3 Components and calls

1. **Component path.** A string that leads from the runner model object to a callable component or a method, for
   example `pipe.transformer.blocks[0]` (CP10, CP30).
2. **Element.** A name in a component path with all its indexes, for example `blocks[0]` (CP30). A callable element
   holds an object `obj` for which `callable(obj)` is true (CP10).
3. **Tracked element.** A callable element of a listed path. It has a call counter (CP80). The rank intercepts the
   calls of the tracked elements of the paths without a path error (CP85).
4. **Call.** One invocation of a tracked element during the pipeline run, as the object rule or the attribute rule
   defines it (CP15). The code that makes the call does not matter (CP110). A replay is not a call (CP80.1).
5. **Call number.** The number after `:` in a component path. It selects the calls of an element by the value of
   its counter (CP50, CP60, CP90).
6. **Call identifier (`<call_id>`).** The component path with the counter value of each tracked element at the time
   of the call, for example `pipe:1.transformer:3.blocks[0]:1` (CP100).
7. **Case.** One entry of the component list of one configuration. A case is one pytest test (CP20, TD10).
8. **Case identifier (`<case_id>`).** The component path of a case, as the component list gives it (CP20).
9. **Test case ID.** The pytest parametrization ID of a case: `<configuration_name>/<case_part>` (PI50).
10. **Path error.** A component path that does not resolve or breaks a rule of the paths. A path error that needs no
    model is an error during collection. The rank gives the status UNRESOLVABLE_PATH for the other path errors
    (CP140, RL60).
11. **Output name, tolerance.** The name of one output of a component, relative to its return value ([requirements_TM.md](requirements_TM.md): TM40), and the
    absolute and relative tolerances of that output (TM10, TM50).

### 3.4 Capture, replays and checks

1. **Capture.** The rank saves the inputs, the random-number states and the outputs of one call of a case to data
   files during the pipeline run (RL60, CP90, IA20).
2. **Replay list.** The ordered list of the calls that a rank dumped (RL60.5). In phase=after_run, the ranks of an
   instance compare their replay lists (RL80) and build lists that are the same on all ranks of the instance:
   1. **Final replay list.** The calls that the comparison accepts, in the order of the replay lists. The comparison
      gives CASE_CALLS_MISMATCH to each other call of a replay list. The fidelity checks run in the order of this list
      (RL80, RL100).
   2. **List of A's calls.** In B only: the calls of the final replay list of B that all ranks of A dumped, in the
      order of the final replay list of B. B replays the inputs of A in the order of this list (RL80, RL90, RL100).
3. **Replay.** A new execution of a captured call with its saved inputs and random-number states, after the pipeline
   run (RL100). There are two kinds (RL90): the fidelity check replay in A and in B, and the replay of the inputs of
   A in B. A replay gets each tensor of the inputs with the same dtype, device, sizes, strides, storage offset,
   storage size and storage content as in the pipeline run that captured the call. The tensors of the inputs that
   share a storage in that run share one storage, except in the cases of FD30.5 (FD30.1). The data pointer can have
   another alignment (FD30.4), and the sharing with objects that are not inputs is lost (FD30.7). In B, the cast of
   the inputs of A keeps the sizes, the strides, the storage offsets and the storage sharing, counted in elements
   (RL100.2).
4. **Fidelity check.** A bitwise comparison of the output of a replay with the captured output of the same call in
   the same instance (IA40, RL100.6).
5. **Fidelity check override flag.** A flag of one case for one instance. If it is set, the status FIDELITY_FAILED in
   that instance gives a warning instead of a failure (IA50, [requirements_PM.md](requirements_PM.md): PM80). If the flag of B is not set, B uses the flag of
   A.
6. **Audit issue.** An `Exception` in the code of the dtype audit of B (IB30) while it checks an operation (IB35). It is a defect of the harness, not a finding of the audit. It gives UNSUPPORTED to each captured call that is open when it occurs, unless the call raises an exception (RL60), and FIDELITY_EXCEPTION or REPLAY_EXCEPTION to a replay (RL100). Outside of the captured calls of the pipeline run, it gives only a warning (PM95).

### 3.5 Records and files

1. **Rank log.** The log file of one rank, `<instance>_rank_<rank>.jsonl` in the configuration directory (RL10). It
   holds the records of progress, the statuses and the other events of the rank.
2. **Status.** A `status=` record in a rank log. Its scope is a call, a case or an instance ([requirements_HLS.md](requirements_HLS.md): HLS15, HLS30). HLS17
   lists all statuses and their permitted transitions. The last status of a call puts the call into one class: open,
   settled or pending (HLS16).
3. **Data file.** A file with the captured data or the replay outputs of one call on one rank (TD75, FD30).
4. **Configuration directory.** The subdirectory of a configuration in `--xdit_data_dir` and in `--xdit_metrics_dir`.
   Its name is the configuration name (FD20).
5. **Metrics file.** The file that collects the metric records of one case across runs (TM60, PI20.2.2).
6. **Warning of a call.** A text that a rank adds to a call, for example when a replay cannot restore the memory
   layout of the run exactly (FD30.4, FD30.5). The rank writes the warnings of a call into the field `warnings=` of the
   next status record of the call (FD30.6), and the case fixture issues one pytest warning for each call, instance and
   text (PM90).

### 3.6 pytest

1. **Fresh run, rerun, run mode.** A fresh run runs A and B and then the tests. A rerun runs only the tests, with
   the data of an earlier fresh run (PI10). The run mode of a session is fresh run or rerun. A session fixture
   selects it for the whole session (PI60.2).
2. **Configuration fixture.** The class-scoped fixture of a configuration class. It runs the instances and gives
   their results to the case fixtures (TD40).
3. **Case fixture.** The function-scoped fixture of a configuration class. It runs before the test function of each
   case and gives the outcomes error and skipped (TD40, PM20, PM30).
4. **Test function.** The function of a configuration class that checks one case. It gives the outcomes passed and
   failed (PM40, PM50).

## 4. End-to-end flow

1. **Collection.** It builds no model and starts no GPU work.
   1. pytest imports each test module. Each configuration call builds its merged xDiT settings from the YAML entry
      and the overrides (TD20, TD30).
   2. The harness checks the definitions of the configurations, for example the merged xDiT settings (TD20, TD30,
      HL120), the configuration names (TD70, TD80), the path errors that need no model (CP60, CP140) and the lengths of
      the metrics file names (FD40). Each of these errors is an error during collection.
      [test_definition_1.md](test_definition_1.md): 1.9 lists all of them.
   3. The `pytest_generate_tests()` hook of each configuration class makes one case for each component path (PI60.1, PI50).
2. **Session start.** A session fixture resolves `--xdit_data_dir` and `--xdit_metrics_dir` (FD10). It selects the
   run mode for the whole session (PI40, PI60.2). In a fresh run, it then deletes the directories in `--xdit_data_dir`
   of the configurations that have selected cases, before the first configuration fixture runs (PI60.2.3).
3. **Configuration fixture.** The configurations run one after another (TD85). For each configuration with selected
   cases, the configuration fixture does these steps:
   1. It stops a configuration that starts a second time in the session (TD70).
   2. In a fresh run, it creates the configuration directory in `--xdit_data_dir` (PI60.3). Then it runs the
      launcher of A for the selected cases (TD110). If at least one call on any rank of A has the status DUMPED, it
      runs the launcher of B for the same cases (TD115).
   3. In a rerun, it runs no instance (PI10).
   4. It gives its results to the case fixtures (TD40).

   Then the tests of the configuration run. After them, the next configuration starts (PI60.3).
4. **Launcher** of one instance:
   1. It checks that `PYTHONOPTIMIZE` is unset, empty, or parsed by `int()` as 0 ([instance_a_3_3.md](instance_a_3_3.md): 3.3.3.1), checks that `PET_VIRTUAL_LOCAL_RANK` and `PET_MAX_RESTARTS` are unset or parsed by `int()` as 0, checks that `TORCH_FORCE_WEIGHTS_ONLY_LOAD` is not set to a value that torch reads
      as true ([instance_a_7_4.md](instance_a_7_4.md): 7.4.5), checks that the shutdown timeout of torchrun is an integer if a variable sets it ([processes_new.md](processes_new.md): 3.3), checks that no rank log of the instance already exists in
      the configuration directory (RL10, TD140), and sets the environment (TD130). It builds the arguments of `xdit`
      from the xDiT settings of the instance, takes the torchrun options and N out of them as `xdit` does (TD50, HL120),
      and starts torchrun with N ranks. An error in these steps ends the launcher with a nonzero exit code and a reason
      on stderr (TD140).
   2. It reads the rank logs and enforces the deadlines (TD100, TD110, RL70).
   3. After the instance ends, it checks the world sizes and creates the missing rank logs (RL10). If the instance
      was UNSUPPORTED, CRASHED or HANGED, it appends the statuses of TD120. Then it checks that each case is in each
      rank log (TD125). After B, it deletes the remaining dumps of B (TD150).
   4. It exits with 0 when it worked (TD140).
5. **Rank** of an instance:
   1. It writes `started=true` (RL30).
   2. phase=initialization: it runs `process_setup()`, parses the runner flags with the parser of the xDiT runner
      (TD50), runs the pre-build support check (expected settings, explicit IB80 backends and explicit unsupported
      flags), builds the xDiT runner — which builds the model object without its weights (HL20,
      instance_a_3_3.md: 3.3) — and runs the post-build support check on the model-applied
      configuration. If either support check finds that it cannot run the configuration, it writes the instance-level
      status UNSUPPORTED and exits (RL40, TD200, IB80).
   3. phase=loading: it loads the model as the xDiT runner does (HL20). B loads the model with the changes of IB10
      and casts it to the reference dtype (IB20).
   4. phase=run: it checks the paths (RL60, CP140), intercepts the calls of the tracked elements (CP85), runs the
      pipeline once and captures the calls of the cases (RL60). B writes a record if the dtype audit has audit issues outside of the captured calls (IB35.5).
   5. phase=after_run: after a barrier of all ranks at the end of phase=run, it writes `phase=after_run`, gives
      NOT_REACHED to the cases without a path error and without a call, compares the replay lists of all ranks, builds
      the final replay list and gives CASE_CALLS_MISMATCH to its calls that are not in that list (RL80); in B, each
      CASE_CALLS_MISMATCH settles the call and deletes its DUMPED files (RL120). B also builds the list of A's calls
      (excluding calls that any rank of A did not dump or marked CASE_CALLS_MISMATCH), and gives CALL_A_NOT_FOUND to
      the calls that the same rank of A dumped and that have no record on the rank, unless the case has a case-level
      status on the rank (RL80). Before writing `phase=replay`, it waits in a barrier of all ranks (RL80, RL90).
   6. phase=replay: it runs the fidelity check of each call of the final replay list (IA40, RL100). B gives
      CALL_A_NOT_APPROPRIATE to each call that is not in the list of A's calls when its fidelity check ends (RL100) and
      deletes its DUMPED files (RL120). Then B replays the inputs of A for each call of the list of A's calls, cast to
      the reference dtype (IB50, RL90), and deletes the call's DUMPED files when the replay settles the call (RL120).
   7. phase=cleanup: after a barrier of all ranks at the end of phase=replay, it writes `phase=cleanup` and calls
      `cleanup()` of the xDiT runner, as the xDiT runner does at its end (RL125).
   8. It writes `finished=true` (RL130).
6. **Case fixture**, for each selected case: it issues a warning for each accepted fidelity check failure (PM80), a
   warning for each instance with the instance-level CRASHED or HANGED (PM85), one warning for each call,
   instance and text of the warnings of a call (PM90), and a warning for each instance with audit issues outside of the captured calls (PM95). It
   skips a case that passed in an earlier run (PM30) if it works in a rerun mode, and it gives the outcome error to a case without data (PM20).
   Otherwise the test function runs.
7. **Test function**: it checks the records and the statuses of the case on all ranks of A and B, the output names
   and structures, NaN and Inf, and the tolerances (PM40, TM10-TM35). It runs all checks before it fails (PM60), and
   the failure message lists all reasons (PM50, PM70). If it computed at least one metric value, it appends a record
   to the metrics file (TM60, TM70). For a passed case, the harness appends `case=<case_id> pass=true` to each rank
   log and deletes the data files of the case, unless `--xdit_no_cache_passed` is set (PI30).

PM10 gives the order of the rules that select the outcome of a case.

## 5. Conventions in this specification

1. "Must" states a requirement.
2. A requirement ID refers to the file `requirements_<prefix>.md` of its letter prefix, for example TD120 refers to requirements_TD.md. "TD120.2.3" refers to
   item 2.3 of TD120.
3. `name=value` names a field and its value in a rank log record (HLS30). [files_new_2.md](files_new_2.md): 2 defines how the
   records are encoded.
4. Status names are in capital letters. A suffix `_A` or `_B`, for example DUMPED_A, only names the instance of the
   rank that has the status (HLS20). The A in CALL_A_NOT_FOUND and in CALL_A_NOT_APPROPRIATE is not such a suffix (HLS20).
5. Code references are links relative to each document. The line numbers in the files of the xDiT tree apply to
   commit `cfaab4d`.
6. "Not confirmed" marks a statement that the user did not confirm.

## 6. Document map and the state of the specification

### 6.1. Up-to-date files

These files contain binding statements and other up-to-date information.

1. requirements.md: the index of the `requirements_<ID>.md` files, which hold the use cases and the requirements.
   requirements_appendix_a.md: Appendix A, the reference implementation of the names of
   files, directories and test cases.
2. [test_definition.md](test_definition.md): test modules and configuration classes, the configuration call and its
   parameters, the merged xDiT settings, the command-line flags, the forced settings, the parameters of B, the
   fidelity check override flags, output names and tolerances, deadlines, the configuration name, the errors during
   collection.
3. [component_paths.md](component_paths.md): path syntax, elements, calls, interception, counters, call identifiers,
   path errors.
4. instance_a.md: the rank program of A and B: rank input, extension points, CPU mode, phases, the support checks, model
   build, the load dtype of B, capture, replay lists, fidelity checks, the replays of the inputs of A, exceptions, cleanup, the outputs that
   the test compares, the statuses that a rank writes.
5. [prototype_changes_new.md](prototype_changes_new.md): up-to-date statements related to the scope of [prototype_changes.md](prototype_changes.md): how the `pytest_prototype` and the package `harness` exist side by side.
6. harness_tests.md: the tests of the harness: their location, their sessions and commands,
    their helpers, the temporary scripts that build the harness, the start of ranks in the tests, the fake runner, and the direct runs of torchrun.
7. [plan.md](plan.md) and all files in `./plan/` directory: the harness implementation plan
8. [_facts/index.md](_facts/index.md): reports about various experiments clarifying platform and implementation behavior.
9. known_limitations.md: known limitations that aren't a future work
10. future_work/index_new.md and files in `future_work/` directory linked from it are future work items.
11. [files_new.md](files_new.md): the JSON text that the harness writes and reads, the records of the rank logs (keys,
    JSON types and absent fields), and the data files of a call: names, content, and the permitted types of the inputs; the read of the rank logs and the append to them, and the record model of a rank log.
12. processes_new.md: up-to-date statements related to the scope of [processes.md](processes.md): the command that starts the ranks, its print, and the time limits on top of torchrun.
13. [instance_b_new.md](instance_b_new.md): up-to-date statements related to the scope of [instance_b.md](instance_b.md): the xDiT settings that only B gets, the blocked vendor packages and the matrix precision, the field `reference` of the rank input, the mantissa rule in the code, the weight cast, how A and B get the same ranks and the same cases, the cast of the inputs of A, and the deletion of the dumped files.

### 6.3. Outdated files

These files contains no binding statements and serves as a hint and design direction only.

Exception: the files of item: 6.3.4-6.3.5, 6.3.9 are the design basis of the implementation plan. They apply unless they contradict an authoritative document of plan.md: 1.1. For a contradiction, plan.md: 1.2 applies.

1. instance_b.md: what B does differently from A: the changes of the settings, attention backends,
   the casts, the dtype audit, the cast of the inputs of A, the deletion of the dumps of B.
2. [checks.md](checks.md): the checks of the test function and the metric definitions.
3. [statuses.md](statuses.md): the statuses, their classes and transitions, and how the statuses of all ranks give
   the pytest outcome of a case.
4. processes.md: the launcher, torchrun and N, the environment, the enforcement of the deadlines,
   the processing of the rank logs after an instance ends.
5. [pytest_integration.md](pytest_integration.md): command-line options, run modes, collection, fixtures, test case
   IDs, selection, live output.
6. [files.md](files.md): directories, file names, the serialization of data files,
    pass records, the metrics file.
7. unsupported.md: what version 1 does not support and how the harness detects it.
8. xdit_changes.md: the changes that version 1 needs in xDiT, and the xDiT interfaces that the
    harness uses.
9. prototype_changes.md: the changes that the `pytest_integration` prototype needs.

10. future_work/index.md, future_work/compiled_mode.md and future_work/multiple_input_sets.md: future work items.
