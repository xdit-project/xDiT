# Step 23: Specification gate: extension-point contract

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `gate`. This step contains no coding. It makes sure that the specification defines the shared
   entities E23.1-E23.6 before the first step that uses them, and it gets the answers of the user to the single-step
   questions of Steps 24-31.
2. **Prerequisites.** Steps 01, 03 and 04. Step 01 fixes the import mechanism of the ranks (E01.1) and the location of
   the milestone driver and of the data of the milestones (E01.4), which the questions of Steps 29 and 31 use. The
   facts of Steps 03 and 04 give evidence for E23.1 and for the questions of Step 31.
3. **Shared entities.**
   1. **E23.1: the load dtype of B and the extension point of IB20 ([requirements_IB.md](../requirements_IB.md)).**
      1. Fixed by the sources:
         1. IB20: B loads the model in bf16, or in the data type of A if A
            uses a more precise one; after the load, B casts to the reference dtype where the mantissa rule applies,
            and it converts all components at once; it does not load a checkpoint in the reference dtype, unless this
            dtype is the one that A uses.
         2. [instance_a_2_4.md](../instance_a_2_4.md): 2.4.1: the table has ten extension points. `after_load(runner)`
            is at the end of phase=loading, and B casts the model there (IB20). No extension point acts in the load of
            [instance_a_4.md](../instance_a_4.md): 4.2.
         3. [spec_update.md](../../spec_update.md) (`instance_b.md`: 14): B builds and loads the model with the code of
            A, so the weights load in the dtypes that the runner model uses. "instance_a.md has no extension point in
            the load. If IB20 needs another load dtype, add one, and write it into the table of
            instance_a_2_4.md: 2.4."
         4. Facts of Step 04 ([_facts/wan22-spike-b-results.md](../_facts/wan22-spike-b-results.md),
            [_facts/inference-param-cast-outside.md](../_facts/inference-param-cast-outside.md)): after
            `initialize()`, the weights of Wan2.2 are bf16 inference tensors. A cast with `t.data = t.data.to(...)` in
            the inference mode of each tensor converted all components to fp32, and the run and the replays worked. A
            cast of an inference tensor outside inference mode succeeds, but each later forward with it raises.
      2. Undefined:
         1. Is the load dtype that the code of A gives the load dtype that IB20 requires for B, for each configuration
            of [index.md](../index.md): 2.2.3? The facts of Step 04 give the evidence.
         2. If B needs another load dtype: the name, the signature and the place ([instance_a_3.md](../instance_a_3.md): 3, instance_a_4.md: 4) of
            the added extension point, what it does in A and in B, and its row in the table of instance_a_2_4.md: 2.4.1.
         3. If the added extension point needs another argument or result of `build_runner()` or `load_model()` of
            `xdit_runner.py` (Step 21): the changed interface. This is a change of an earlier decision, so
            plan.md: 3.4.2 applies.
      3. Candidate owning file: instance_a_2_4.md: 2.4.1 for the extension point, and `instance_b.md` for the load
         dtype of B (candidate; the user decides).
      4. Used by: Steps 24, 28 and 35. If the definition adds an extension point, Step 24 has its method in
         `ExtensionPoints`, Step 28 has its call, and Step 35 has its method in `InstanceB`. Step 21 only in the case of
         item: 3.1.2.3. The cast of Step 35 runs in the inference mode of each tensor (item: 3.1.1.4).
      5. User decisions: none.
   2. **E23.2: the types in the signatures of the extension points.**
      1. Fixed by the sources:
         1. The signatures of the table of instance_a_2_4.md: 2.4.1: `process_setup()`,
            `pre_build_support_reasons(actual, facts) -> list[str]`, `support_reasons(config, facts) -> list[str]`,
            `after_load(runner)`, `model_execution_context()`, `pause_audit()`,
            `after_run_shared(rank) -> tuple[object, object]`,
            `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases) -> ListsOfA`,
            `dumped_call_settled(call_id: str, paths: tuple[str, ...]) -> None` and
            `cast_inputs_of_a(args, kwargs) -> tuple[tuple, dict]`.
         2. `ExtensionPoints.__init__(self, rank_input: RankInput)` (instance_a_2_4.md: 2.4.1). [instance_a_2_2.md](../instance_a_2_2.md): 2.2.3-2.2.4 define `RankInput` (Step 14).
         3. `ListsOfA` is a dataclass of `replay_lists.py` with the fields `calls: list[str]`, `not_appropriate:
            dict[str, tuple[list[int], list[int]]]` and `not_found: list[tuple[str, str]]` ([instance_a_6_4.md](../instance_a_6_4.md): 6.4.6; Step 07).
         4. `actual` is `vars()` of the parsed flags, `config` is `runner.config`, and `runner` follows the contract of
            the runner factory (instance_a_2_4.md: 2.4.1, [instance_a_3_4.md](../instance_a_3_4.md): 3.4.2.1, instance_a_2_2.md: 2.2.6.1). A fake runner can give `runner`
            and `config`, so these parameters have no class of the harness.
         5. `rank` is `int(LOCAL_RANK)`; `final_replay_list` is `comparison.final`, a `list[str]`; `gathered_shared`
            holds the shared values of all ranks in rank order; `recorded_calls` is the set of the keys of the
            call-to-case map; `case_level_cases` is a set of case identifiers (instance_a_2_4.md: 2.4.1, [instance_a_6_1.md](../instance_a_6_1.md): 6.1.6, [instance_a_6_2.md](../instance_a_6_2.md): 6.2.2.1).
         6. `SupportFacts` is a frozen dataclass of `support.py`. For each selected attention backend (`self` and, if
            set, `cross`) it holds the resolved backend name, the declared `Sparsity` name or `None`, and whether the
            `Spec` declares a fallback (instance_a_3_4.md: 3.4.2.2). `extension_points.py` depends on `support.py`
            for this class, and `support.py` imports no torch, no xfuser, no rank log and no pytest ([instance_a_2_3.md](../instance_a_2_3.md): 2.3).
         7. xDiT reads a backend name as the member name of `AttentionBackendType`, without regard to case
            ([test_definition_4.md](../test_definition_4.md): 4).
      2. Undefined:
         1. The complete definition of the class `SupportFacts`:
            1. the name and the type of each field, and if the data of one backend is a nested object or a group of
               flat fields;
            2. how the class holds a backend that is not set: the `cross` backend, and also the `self` backend. The
               default of the setting `attention_backend` is `None`
               ([args.py:304](../../../../xfuser/config/args.py#L304-L304)), and a fake runner can make `config` with
               `xFuserArgs.from_runner_args(args)`, without the default that the constructor of a model applies
               (instance_a_2_2.md: 2.2.6.1.1, [instance_a_3_3.md](../instance_a_3_3.md): 3.3.2.4). Also: how the class holds a backend name that xDiT does
               not know. xDiT raises `ValueError` for such a name in the build
               ([base_model.py:118-124](../../../../xfuser/model_executor/models/runner_models/base_model.py#L118-L124)).
               Q43.1 and Q43.2 (Step 42) ask what the functions of `xdit_runner.py` do in these two cases;
            3. the form of the resolved backend name: the member name of `AttentionBackendType` or the text of the
               setting;
            4. the form of the `Sparsity` name: the member name (for example `H3`) or the value (`h3`)
               ([spec.py:83-100](../../../../xfuser/core/attention/spec.py#L83-L100));
            5. the type of the value of item: 3.2.5 (`Spec.unavailable()` returns `Optional[str]`,
               [spec.py:358-361](../../../../xfuser/core/attention/spec.py#L358-L361)), also for a backend for
               which `xdit_runner.py` does not call `Spec.unavailable()`;
            6. if the class also holds the result of `Spec.unavailable()` of the backend that the fallback of the `Spec`
               names. xDiT checks that backend too
               ([runtime_state.py:295-304](../../../../xfuser/core/distributed/runtime_state.py#L295-L304)). E42.5 (Step
               42) decides if a check of B needs it.
         2. How Step 24 gets the type before Step 43 delivers the functions of `support.py`. Candidate: Step 24
            creates `harness/support.py` with the dataclass only, and Step 43 adds the functions and does not change
            the class (plan.md: 3.4.1). With this candidate, the definition of item: 3.2.2.1
            must be complete at this gate.
         3. E42.1 (Step 42) holds the questions about the calls of `Spec.unavailable()` in `xdit_runner.py` (when the
            calls run, if they run in A, and if the post-build facts call it again). This entity does not ask them.
         4. No other type of a signature is undefined (item: 3.2.1.2-3.2.1.5).
      3. Candidate owning file: instance_a_3_4.md: 3.4.2.2 (candidate; the user decides).
      4. Used by: Steps 24 (the class and the signatures) and 43 (the functions of `support.py`, the facts functions of
         `xdit_runner.py`, IB80 in `InstanceB`). E42.1 (Step 42) builds on this entity and does not ask the class again.
      5. User decisions: for each selected backend, `SupportFacts` holds the result of `Spec.unavailable()` of xDiT
         (`xfuser/core/attention/spec.py`), not vendor package names. instance_a_3_4.md: 3.4.2.2 has the text "the
         tuple of vendor package names its `Spec` requires", and [spec_update.md](../../spec_update.md)
         (`xdit_changes.md`: 7) has the text "vendor packages". Both texts differ from the decision. The entity is
         defined only when instance_a_3_4.md: 3.4.2.2 states the decision.
   3. **E23.3: the writer in the `__main__` block, and the place where `main()` makes the extension-point object.**
      1. Fixed by the sources:
         1. `instance_rank.py` wraps its entrypoint in `if __name__ == "__main__":` and passes the open `writer`, or
            `None` before its creation, into `end_rank()` and `end_with_exception()`. `main()` returns its exit code
            for the intended ends ([instance_a_2_7.md](../instance_a_2_7.md): 2.7.1).
         2. The ends of the rank use one implementation "without hidden global state" (instance_a_2_7.md: 2.7.2).
         3. `instance_rank.py` makes one object: `ExtensionPoints(rank_input)` in A and `InstanceB(rank_input)` in B
            (instance_a_2_4.md: 2.4.1). `InstanceB.__init__()` validates the inner fields of `reference`
            (instance_a_2_2.md: 2.2.3).
         4. The order of [instance_a_2_6.md](../instance_a_2_6.md): 2.6.1 has no item for the creation of this object.
         5. No module imports `instance_rank.py`, and `instance_b.py` imports no torch and no xfuser at module level
            (instance_a_2_3.md: 2.3.2-2.3.3).
         6. Q15.1 (Step 13) asks the parameters of the constructor of `RankLogWriter` and the members that tell
            `end_rank()` that the writer is open. This entity does not ask them.
      2. Undefined:
         1. How the `__main__` block gets the writer that `main()` creates, while `main()` returns only its exit
            code.
         2. The place in the order of instance_a_2_6.md: 2.6.1 where `main()` makes the extension-point object:
            before the creation of the rank log, or after the records `started=true` and `runner_factory=`.
         3. How an exception of `InstanceB.__init__()` ends the rank: as an error of the rank input (stderr and return
            code 1 before the rank log exists, instance_a_2_2.md: 2.2.4), or as an exception with the record
            `exception=` (instance_a_2_7.md: 2.7.2).
         4. How `instance_rank.py` imports `harness.instance_b`: at module level, or only when the field `instance`
            is `"B"`.
      3. Candidate owning file: instance_a_2_6.md: 2.6.1, instance_a_2_7.md: 2.7.1 (candidate; the user decides).
      4. Used by: Steps 28 and 34.
      5. User decisions: none.
   4. **E23.4: the texts of an exception in the records.**
      1. Fixed by the sources:
         1. `end_with_exception()` of `rank_log.py` formats the exception as `f"{type(e).__name__}: {e}"`, with
            `type(e).__name__` alone if `str(e)` raises, and as `"".join(traceback.format_exception(e))` (instance_a_2_7.md: 2.7.2.1).
         2. CALL_EXCEPTION has `reason=<type>: <message> traceback=<text>` "as in the record `exception=`"
            ([instance_a_5_5.md](../instance_a_5_5.md): 5.5.3). The failure statuses of RL100 ([requirements_RL.md](../requirements_RL.md)) have the same two fields ([instance_a_7_3.md](../instance_a_7_3.md): 7.3.2).
         3. `capture.py` and `replay.py` make these texts inside the `except` clause and keep no exception object
            ([instance_a_5_2.md](../instance_a_5_2.md): 5.2.3.3, [instance_a_7_2.md](../instance_a_7_2.md): 7.2.4;
            [stored-exception-keeps-locals.md](../_facts/stored-exception-keeps-locals.md)).
         4. `capture.py` and `replay.py` depend on `rank_log.py` (instance_a_2_3.md: 2.3).
      2. Undefined:
         1. Does one function give both texts to `rank_log.py`, `capture.py` and `replay.py`? If yes: its module, its
            name and its signature.
         2. Does the rule of item: 3.4.1.1 for a `str(e)` that raises apply to the `reason=` texts of [instance_a_5.md](../instance_a_5.md): 5, [instance_a_7.md](../instance_a_7.md): 7?
      3. Candidate owning file: instance_a_2_3.md: 2.3, instance_a_2_7.md: 2.7.2 (candidate; the user decides).
      4. Used by: Steps 25 and 27. If the definition puts the function into `rank_log.py`, Step 25 adds it there and
         makes `end_with_exception()` call it; the interface of `end_with_exception()` (Step 15) stays.
      5. User decisions: none.
   5. **E23.5: the interfaces of `capture.py` and `after_run.py` that other modules call.**
      1. Fixed by the sources:
         1. `run_phase()` returns the capture, the tracker and the `set[str]` of the case identifiers of the
            UNRESOLVABLE_PATH records ([instance_a_5_1.md](../instance_a_5_1.md): 5.1.5). It uses `runner.model`, the field `cases` of the
            rank input, `points` and `input_args` (instance_a_5_1.md: 5.1.1-5.1.4), and rank 0 prints the CP85.6 ([requirements_CP.md](../requirements_CP.md))
            records (instance_a_5_1.md: 5.1.3).
         2. The capture needs `instance` and the rank number for the basenames, `config_dir` for `dumped_paths()`, and
            the writer (instance_a_5_2.md: 5.2.3.2, [instance_a_5_8.md](../instance_a_5_8.md): 5.8.1.4).
         3. `Capture` is the `CallObserver` of [component_paths_5.md](../component_paths_5.md): 5.5. It keeps the
            unseen cases set, the call-to-case map, the replay list and the basenames of the data files, and gives
            them to phase=after_run and phase=replay; `dumped_paths(call_id) -> tuple[str, ...]` (instance_a_5_2.md: 5.2.1, instance_a_5_8.md: 5.8.1).
         4. `after_run_phase()` gets the capture, the `set[str]` of item: 3.5.1.1, the extension-point object, the
            writer, the rank number and W, and it returns the 3-tuple `(comparison.final, lists.calls,
            lists.not_appropriate)` (instance_a_6_1.md: 6.1, 6.1.8).
         5. `replay_phase(lists, capture, tracker, points, writer, instance, config_dir, rank)` (instance_a_7.md: 7).
      2. Undefined:
         1. The parameter list (names and order) of `run_phase()`.
         2. The parameter list (names and order) of `after_run_phase()`.
         3. The parameters of the constructor of `Capture`.
         4. The names and the types of the attributes or methods through which `Capture` gives the unseen cases set,
            the call-to-case map and the replay list to `after_run.py` and `replay.py`.
      3. Candidate owning file: instance_a_5_1.md: 5.1, instance_a_5_8.md: 5.8, instance_a_6_1.md: 6.1 (candidate; the user decides).
      4. Used by: Steps 25, 26, 27 and 28.
      5. User decisions: none.
   6. **E23.6: the builder of the torchrun command and the printed command.**
      1. Fixed by the sources:
         1. The command is `[sys.executable, "-m", "torch.distributed.run", <the torchrun options as in cli.py:206-210>,
            "-m", "harness.instance_rank", <the $-escaped rank input>]` ([spec_update.md](../../spec_update.md)
            `processes.md`: 11). The torchrun options go to torchrun as `main()` of
            [cli.py:202-213](../../../../xfuser/cli.py#L202-L213) gives them ([spec_update.md](../../spec_update.md)
            `processes.md`: 9.7).
         2. The command escapes every `$` of the serialized rank input to `$$`. `RankInput.to_json()` itself stays
            unescaped (instance_a_2_2.md: 2.2.2; [spec_update.md](../../spec_update.md) `processes.md`: 12;
            [torchrun-macros-substitute.md](../_facts/torchrun-macros-substitute.md)).
         3. "The launcher prints the command" ([spec_update.md](../../spec_update.md) `processes.md`: 11).
         4. The check of the size of the escaped rank input against `MAX_ARG_STRLEN` is a check of the launcher
            (instance_a_2_2.md: 2.2.2; [spec_update.md](../../spec_update.md) `processes.md`: 18). Step 55 implements
            it.
         5. [processes.md](../processes.md) is the file that describes the command ([instance_a_2_1.md](../instance_a_2_1.md): 2.1.1).
      2. Undefined:
         1. The interface of the builder: its name, the form of the torchrun options (the mapping that
            `extract_torchrun_args()` of `xfuser/cli.py` returns, or five values), the form of the rank input (a
            `RankInput` or its JSON text), and its result.
         2. The printed command: its text (for example one line with shell quoting), the stream, and the time of the
            print.
         3. The permanent modules of the harness that hold the code that the milestone driver of Step 29 shares with
            the permanent tests: the code that builds the rank inputs, and the code that runs torchrun with a time
            limit and stops it. Their names and their interfaces. The script `harness/_temp/milestone_driver.py`
            holds only its command-line interface ([harness_tests.md](../harness_tests.md): 4.1-4.2).
      3. Candidate owning file: `processes.md` (candidate; the user decides).
      4. Used by: Steps 29, 30, 40, 47, 48, 49, 55 and 58.
      5. User decisions: the `$` escape of item: 3.6.1.2 ([spec_update.md](../../spec_update.md) `processes.md`: 11,
         "User's decision").
4. **Single-step questions.**
   1. Step 24: none.
   2. Step 25:
      1. **Q25.1.** The form in which rank 0 prints each CP85.6 record to stdout. Evidence:
         component_paths_5.md: 5.6.2 says "Rank 0 also prints the records to the
         console" and refers to `files.md` for the format; `files.md` is an outdated hint.
         [spec_update.md](../../spec_update.md) (`files.md`: 19) gives only the fields of the record in the rank log.
         instance_a_5_1.md: 5.1.3 says only that the rank "also prints each record to stdout".
      2. **Q25.2.** The text of `reason=` of a CALL_EXCEPTION record when RL60.2 found a problem, and the content of
         `traceback=` in this case. Evidence: instance_a_5_5.md: 5.5.3 says "If step 2 found a problem, the reason
         also names it", and RL60 says "its reason then also names that problem". No source gives the joined text or
         the order of its two parts, and no source says if `traceback=` also holds the traceback of a problem of
         RL60.2 that has one (instance_a_5_5.md: 5.5.2).
      3. **Q25.3.** The text of `reason=` of an UNSUPPORTED record from an exception of a save that is not
         `UnsupportedData`. Evidence: instance_a_5_5.md: 5.5.2 says "The reason then has the type and the message
         of the exception". The form `<type>: <message>` is given only for CALL_EXCEPTION (instance_a_5_5.md: 5.5.3), for the
         failure statuses (instance_a_7_3.md: 7.3.2) and for `exception=` (instance_a_2_7.md: 2.7.2.1). Candidate answer: the same form.
   3. Step 26: none.
   4. Step 27:
      1. **Q27.1.** The text of `reason=` of CALL_A_NOT_APPROPRIATE. Evidence: [instance_a_7_1.md](../instance_a_7_1.md): 7.1.1.1.1 gives
         the text only as an example (`RL100: ranks of A without DUMPED: 0, 2; ranks of A with CASE_CALLS_MISMATCH:
         1`, "omitting an empty part"), and RL100 says only that the reason names these ranks. Candidate answer: the
         text of the example is the format, and a record with one part has only that part after `RL100: `.
   5. Step 28:
      1. **Q28.1.** The texts that `main()` prints to stderr, and the text of the `RuntimeError` of instance_a_4.md: 4.3. Evidence: instance_a_2_2.md: 2.2.4, [instance_a_2_5.md](../instance_a_2_5.md): 2.5.1.1 say "prints the reason to stderr", instance_a_2_2.md: 2.2.6.4 says "prints a warning to stderr", and instance_a_4.md: 4.3 says "raising `RuntimeError` with these four
         values". No source gives a text, and no source gives the content of the warning. Questions: can the
         implementing agent select these texts, so that the tests check only their content? Which content must the
         warning of rank 0 have (candidate: the name of the variable and its value)?
   6. Step 29. No specification file describes the milestone driver. plan.md: 3.5.2 says only
      that the run command has a plain timeout, because no launcher enforces the deadlines.
      1. **Q29.1.** How the agent starts the driver: with the path of a script, or as a module with `-m`. E01.4
         (Step 01) gives the directory and the name of the driver and says if it is a module of `harness/`; this
         question does not ask them.
      2. **Q29.2.** The command line of the driver. Which of these values are parameters, and which are fixed: the
         path of the YAML file, the name of the entry, the overrides, the cases, the data directory, the timeout, and
         the instance? Evidence: [test_definition_2_1.md](../test_definition_2_1.md): 2.1 defines the configuration
         only as a configuration call of a test module, and the driver runs no pytest. The command line must let
         Step 40 add the instance B and the parameters of B without a change of the interface for A.
      3. **Q29.3.** How the driver gets N, the torchrun options and the runner flags. Evidence: HL120 ([requirements_HL.md](../requirements_HL.md)) and
         [spec_update.md](../../spec_update.md) (`processes.md`: 9.2-9.5) give these steps to the launcher, and Step 55
         implements them after this step. The entry `wan2_2.default.gfx950` has no field `num_gpus`
         ([wan2_2.yaml:23-39](../../../../../.ci/benchmark_configs/wan2_2.yaml#L23-L39)), so the launcher computes N
         with `get_nproc_per_node()`. Candidate answers: (a) N and the torchrun options are parameters of the driver,
         and all flags of the flag builder go to the ranks, because the entry has no torchrun option in `args`; (b) the
         driver calls the functions of `xfuser/cli.py` in the order of `main()`, with the copy mark of
         [spec_update.md](../../spec_update.md) (`processes.md`: 9.4); (c) the code of Step 55 for these steps comes
         before this step.
      4. **Q29.4.** The configuration directory of the run (`config_dir`, instance_a_2_2.md: 2.2.3). Who creates
         it, and what does the driver do when the directory holds files of an earlier run? Evidence: a rank log that
         exists makes the rank return 1 (instance_a_2_5.md: 2.5.1.1), and a data file that exists makes its call
         UNSUPPORTED ([instance_a_5_3.md](../instance_a_5_3.md): 5.3.8.2).
      5. **Q29.5.** The timeout: its default value, and what the driver does when the timeout ends (which processes it stops, with which signals, and its exit code). Evidence: the deadlines of TD100 ([requirements_TD.md](../requirements_TD.md)) are values of the launcher; no source gives a value or a stop procedure for a direct start. [step_30.md](step_30.md): 6.3, [step_40.md](step_40.md): 6.6 and [step_48.md](step_48.md): 6.2 need the code of E23.6.2.3 to kill the processes of torchrun and of the ranks when this timeout ends.
      6. **Q29.6.** The environment of the ranks. Does the driver set `HSA_DISABLE_COREDUMP_ON_EXCEPTION` (TD130 gives
         this to the launcher)? Does it do the checks of `PYTHONOPTIMIZE`, `PET_VIRTUAL_LOCAL_RANK`, `PET_MAX_RESTARTS`
         and `TORCH_FORCE_WEIGHTS_ONLY_LOAD` ([spec_update.md](../../spec_update.md) `processes.md`: 11.1, 17 and 24;
         Step 55)?
      7. **Q29.7.** The output and the exit code of the driver. Does the driver examine the rank logs for the success
         criteria of Step 31, or does the agent of Step 31 examine them? Evidence: the reader of the rank logs comes
         with Step 37.
      8. **Q29.8.** The tests of the permanent modules of E23.6.2.3. Does a test run them on CPU with the fake runner
         of Step 22? The script `harness/_temp/milestone_driver.py` is deleted with `harness/_temp/`, so the tests
         cover only the permanent modules (harness_tests.md: 4.1-4.2).
   7. Step 30: none. E17.8 (Step 17) gives the rendezvous of the test, and E01.2 (Step 01) gives the place of the
      test file.
   8. Step 31. plan.md: 3.5.5.1 gives the success criteria of M1; the points below are not in
      it.
      1. **Q31.1.** The cases of the run. Evidence: test_definition_2_1.md: 2.1 lists four component paths for
         `wan2_2.default.gfx950`, as the example of a test module. Candidate answer: these four paths.
      2. **Q31.2.** Does the run of M1 leave its configuration directory, with the rank logs and the data files of
         A, in place for Step 41 (Q41.1 uses the answer)? E01.4 (Step 01) gives the directory of the data of the
         milestones and when this data is deleted; this question does not ask them.
      3. **Q31.3.** The value of the timeout for this run. Evidence: TD100.1 gives 5, 10, 2 and 2 minutes for
         phase=loading, phase=run, phase=after_run and phase=cleanup of A, and phase=replay has no phase deadline;
         these are deadlines of the launcher.
      4. **Q31.4.** Does M1 succeed when a rank writes FIDELITY_FAILED or a failure status of the fidelity check for
         a call, or when a call gets UNSUPPORTED or CALL_EXCEPTION in place of DUMPED? Evidence: the success criteria
         name only "a fidelity status". Until Step 44, a call whose inputs have views of one storage with different
         dtypes is UNSUPPORTED ([step_19.md](step_19.md): 6.5), so the answer also decides if M1 succeeds with this state.
      5. **Q31.5.** The results that the agent records as facts. Candidates: the duration of each phase from the
         timestamps of the `phase=` records, against TD100.1; the number of the calls of each case, against
         [test_definition_3_3.md](../test_definition_3_3.md): 3.3.4; the size of the data files; the statuses of each rank.
5. **Procedure** (plan.md: 3.3.4-3.3.6).
   1. The agent that runs this step examines each entity of item: 3 against the sources. It shows the user the exact
      list of what is missing, and stops. The user has the specification updated in a specification session. The steps
      that use an entity are blocked until the entity is defined.
   2. The agent asks the user each question of item: 4. It writes each answer into item 5 of the step that uses it
      ([step_31.md](step_31.md): 8). Each such edit, and each status edit, goes through the modification gate of the user.
   3. When an entity is defined, the agent writes the file and the section of its definition into the table of item: 6.
      This location is authoritative for the later steps, also when the file is otherwise an outdated hint.
   4. This step can run before the code of the earlier steps exists. It needs only the steps of item: 2.
   5. With E23.2, the agent also shows the user Q43.1 and Q43.2, and E42.1 and E42.5 (all in Step 42), because their
      answers can need a field of the class `SupportFacts` (item: 3.2.2.1.2, 3.2.2.1.6, 3.2.2.3). Step 42 stays the
      owner of these questions and entities.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E23.1 | |
   | E23.2 | |
   | E23.3 | |
   | E23.4 | |
   | E23.5 | |
   | E23.6 | |

7. **Pass criteria.**
   1. Each entity E23.1-E23.6 has its location in the table of item: 6, and the specification at that location answers
      each point of the "Undefined" list of the entity.
   2. For E23.2, instance_a_3_4.md: 3.4.2.2 states the user decision of item: 3.2.5.
   3. Each question Q25.1-Q25.3, Q27.1, Q28.1 and Q29.1-Q29.8 has its answer in item 5 of its step, and each
      question Q31.1-Q31.5 has its answer in step_31.md: 8.
