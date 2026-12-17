# Instance A and the rank program

The rank program is the program that each rank of A and of B runs. This document describes the rank program and
instance A. B runs the same program, with its own steps at the extension points of section 2.4.
[instance_b.md](instance_b.md) describes these steps.

## 1. Profile of A

1. A runs the components as production runs them, in eager mode (IA10, TD90).
2. The run arguments of A are the xDiT settings of A: the merged xDiT settings with the forced settings of TD90
   ([test_definition.md](test_definition.md), sections 3.2.1 and 3.2.2). A uses the kernels, the quantization and
   the communication that these settings select.
3. A differs from production in these points:
   1. the overrides of the configuration (TD30) and the forced settings (TD90). Note that forcing `use_torch_compile`
      off also enables AITER `GroupNorm` during `phase=loading` on models where `_compiles_vae_decoder()` is true and
      `use_parallel_vae` is false
      ([base_model.py:536](../../../xfuser/model_executor/models/runner_models/base_model.py#L536-L536),
      [base_model.py:1063-1065](../../../xfuser/model_executor/models/runner_models/base_model.py#L1063-L1065)); this
      does not affect the Wan2.2 configurations of [index.md](index.md), section 2.2.3;
   2. the interception and the capture of the calls of the cases (CP85, RL60). The capture includes the device
      synchronizations before and directly after each captured call (RL65.1, RL65.3), which change the asynchronous
      timing around these calls;
   3. the differences of the rank program from `main()` of the xDiT runner (section 2.1.3);
   4. the barrier before phase=after_run, phase=after_run (with its ending barrier before phase=replay), phase=replay
      and the barrier before phase=cleanup, after the pipeline run (RL80-RL125);
   5. the environment that the launcher sets (TD130).

## 2. The rank program

### 2.1 Overview

1. The launcher starts the ranks of an instance with torchrun. Each rank runs the module `harness.instance_rank` with
   one command-line argument, the rank input (section 2.2). [processes.md](processes.md) describes the command. The
   rank input holds the runner flags: the command-line flags of the instance without the torchrun options
   ([index.md](index.md), section 3.2.10).
2. A rank goes through these phases in this order. All ranks take part in each phase (RL10). A rank that ends early
   ends the instance (section 2.7.4). Each phase starts with the record `phase=<name>` (RL20).

   | Phase | Requirements | What the rank does | Section | Deadline |
   |---|---|---|---|---|
   | before the first `phase=` record | RL10, RL30 | creates its rank log and writes `started=true` | 2.6 | `since_last_record` |
   | initialization | RL40, TD50, TD200, HL120, IB80 | runs `process_setup()`, parses the runner flags, runs the pre-build support check, builds the xDiT runner, runs the post-build support check | 3 | `since_last_record` |
   | loading | RL50, HL20, IB20 | loads the model, checks rank/world size, decides CPU mode, runs `after_load()` | 4 | `loading` |
   | run | RL60, RL65, RL70 | runs the pipeline once and captures the calls of the cases; then waits in the barrier of section 6 | 5, 6 | `run`, and `call` for each call |
   | after_run | RL80 | gives NOT_REACHED, compares the replay lists, and waits in the barrier of section 6.1.8 before phase=replay | 6 | `after_run` |
   | replay | RL90, RL100 | runs the fidelity checks, and in B the replays of the inputs of A; then waits in the barrier of section 8.1 | 7, 8 | `call` for each call, and `since_last_record` between the calls and in the barrier |
   | cleanup | RL125 | releases the resources of the xDiT runner | 8 | `cleanup` |
   | after `finished=true` | RL130 | exits | 8 | `since_last_record` |

   A name in the last column is a field of `harness.Deadlines` ([test_definition.md](test_definition.md), section 6),
   which gives the deadlines of TD100.1-TD100.4. A phase deadline ends at the next `phase=` record or at
   `finished=true` (TD100).
3. **Differences from `main()` of the xDiT runner** ([runner.py:196-214](../../../xfuser/runner.py#L196-L214)). In the
   shared runner lifecycle, the rank calls the same functions of the xDiT runner in the same order, with these
   differences:
   1. It parses the runner flags of the rank input, not `sys.argv` (section 3.2), and can substitute a fake runner via
      `XDITTEST_RUNNER_FACTORY` (section 2.2.6).
   2. It writes the runner flags into its rank log before the parse (section 3.2).
   3. It runs the pre-build support check after the parse, builds the runner in phase=initialization, runs the
      post-build support check, and ends with the instance-level UNSUPPORTED if either check finds a reason (sections
      3.3 and 3.4).
   4. It loads the model in phase=loading, verifies `torch.distributed` rank and world size, decides CPU mode, and
      runs the extension points of B (`process_setup()`, `after_load()`, `model_execution_context()`, and the RL80/RL100
      hooks; sections 2.4 and 4).
   5. It never calls `profile()`. A configuration with `profile` is UNSUPPORTED (TD200, section 3.4).
   6. It calls `run()` once in phase=run (section 5) and calls no saver (`save()`,
      [runner.py:166-193](../../../xfuser/runner.py#L166-L193)). Thus the harness needs no `--output-directory`
      ([test_definition.md](test_definition.md), section 3.1.6.3).
   7. The barrier of section 6, phase=after_run (with its ending barrier), phase=replay and the barrier of section 8.1
      come between `run()` and `cleanup()`.
   8. It ends the process with `os._exit()` (section 2.7).

   Like `main()` ([runner.py:217-219](../../../xfuser/runner.py#L217-L219)), the rank runs inside
   `torch.inference_mode()` (section 2.6.1.4).

### 2.2 Rank input and environment

1. **Owner.** This section owns the interface between the launcher and the rank. The launcher builds the rank input
   from its own input ([processes.md](processes.md)). The configuration fixture makes the fields `expected_flags`,
   `expected_fields` and `reference` ([pytest_integration.md](pytest_integration.md)). `RankInput` of
   `harness/rank_input.py` is the code of this interface (section 2.3). The launcher, the rank and the tests of the
   harness use it, so the field names and the check of item 4 exist once.
2. **Transport.** The rank input is one JSON object encoded with strict JSON (`allow_nan=False`, HL160, no float-string
   decoding; [files.md](files.md)), in one command-line argument. Because `torchrun` runs
   `string.Template.safe_substitute(local_rank=str(local_rank))`
   ([`macros.substitute()`](_facts/torchrun-macros-substitute.md)) on every worker CLI argument before spawning ranks,
   the launcher escapes every `$` in the serialized JSON string to `$$` when building the `torchrun` command line.
   `RankInput.to_json()` itself stays unescaped for direct invocations.
   Linux limits the length of one argument to `MAX_ARG_STRLEN`, which is 32 pages: 128 KiB with pages of 4 KiB. The
   launcher rejects a `$`-escaped rank input whose UTF-8 encoding has `os.sysconf("SC_PAGE_SIZE") * 32` bytes or more,
   as an error of the launcher (TD140, [processes.md](processes.md)). The limit then holds also if the kernel counts
   the terminating NUL byte. The rank inputs of the configurations of [index.md](index.md), section 2.2.3, are much
   smaller.
3. **Fields.**

   | Field | Type | Content |
   |---|---|---|
   | `instance` | `"A"` or `"B"` | The instance of the rank. |
   | `config_dir` | `str` | The absolute path of the configuration directory in `--xdit_data_dir` (FD20). It exists when the rank starts (PI60.3). The rank log and the data files go into it (RL10, TD75). |
   | `flags` | list of `str` | The runner flags: the command-line flags of the instance without the torchrun options (TD50, HL120; [test_definition.md](test_definition.md), section 3.1.6.4). |
   | `expected_flags` | list of `str` | The flags of only the settings that layers 2 and 3 of [test_definition.md](test_definition.md), section 3.2, set, built with the flag builder of [test_definition.md](test_definition.md), section 3.1.6. Thus the first two items are `--model` and the model. The rank parses them for the check of section 3.4.3. |
   | `expected_fields` | list of `str` | The names of the settings that layers 2 and 3 set or remove, as the parser of the xDiT runner names them (the `dest` of the option, for example `use_torch_compile`). Section 3.4.3 checks these fields. |
   | `cases` | list of `str` | The case identifiers of the selected cases, in the order of `components` ([test_definition.md](test_definition.md), section 2.2.4). It is not empty. |
   | `reference` | `dict[str, object] \| None` | In B only: the parameters of B that the rank uses, for example the reference dtype (IB10.1). [instance_b.md](instance_b.md) defines and validates its inner fields in `InstanceB.__init__()`. The JSON object of A has no `"reference"` key, and `RankInput.reference` is `None` in A. |

4. **Check.** `RankInput.__post_init__()` and `RankInput.to_json()` require `reference is None` for `"A"` (omitting
   the `"reference"` key from the serialized JSON) and `isinstance(reference, dict)` for `"B"`. `RankInput.from_json()`
   checks that the decoded JSON root is a `dict` with the exact permitted key set (no unknown keys; `"reference"`
   present if and only if `instance == "B"` and a `dict`), `instance in ("A", "B")`, `config_dir` is a non-empty
   absolute path (`os.path.isabs`), `flags`, `expected_flags`, `expected_fields` and `cases` are `list` objects whose
   elements are all `str`, and `cases` is non-empty with no empty strings and no duplicates. `main()` also checks that
   `len(sys.argv) == 2`, that `LOCAL_RANK` matches `0|[1-9][0-9]*` and `LOCAL_WORLD_SIZE` matches `[1-9][0-9]*`
   (canonical ASCII decimal integers), and that `W >= 1` and `0 <= rank < W` (HL120, RL10, RL30). An error in any of
   these checks is a defect of the harness: `main()` prints the reason to stderr and returns `1` (section 2.7) before
   it creates its rank log. The instance then ends as a crash (TD120.2), and the launcher creates the missing rank log
   (RL10).
5. **Environment.** torchrun sets these variables for each rank:
   1. `LOCAL_RANK`: the rank number in the name of the rank log (RL10);
   2. `LOCAL_WORLD_SIZE`: W of the record `started=true` (RL30);
   3. the variables that `torch.distributed` reads, for example `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and
      `MASTER_PORT`. With `RANK` set, the import of `xfuser.runner` does not change them
      ([runner.py:18-22](../../../xfuser/runner.py#L18-L22)).

   The rank imports `harness` through the `PYTHONPATH` that it inherits through the launcher and torchrun
   ([test_definition.md](test_definition.md), section 1.3.3). The launcher has no code for this.
6. **Runner factory** (HL20, HL140). The environment variable `XDITTEST_RUNNER_FACTORY` names the factory of the
   runner as `<module>:<qualified name>`. When the variable is absent from `os.environ`, the factory is
   `xfuser.runner:xFuserModelRunner`. If the variable is present with an empty string `""`, it is treated as set to an
   invalid specification (not as unset), so the rank logs `runner_factory=""`, warns on rank 0, and fails in
   `load_factory()`. The tests of the harness set the variable to build a fake runner, which HL20 permits for them.
   1. **Contract.** `factory(args)` gets the `dict` of the parsed flags. It returns an object with the attributes
      `config` and `model` and the methods `print_args(args)`, `preprocess_args(args) -> dict`,
      `initialize(input_args)`, `run(input_args)` and `cleanup()`, which have the meaning of the members of
      `xFuserModelRunner` with these names.
      1. `config` has the fields of `xFuserArgs` that the support check reads (section 3.4). A fake runner can make
         it with `xFuserArgs.from_runner_args(args)`
         ([args.py:1806-1810](../../../xfuser/config/args.py#L1806-L1810)), as `xFuserModelRunner` does.
      2. `model` is the runner model object ([index.md](index.md), section 3.1.1).
      3. When `initialize()` returns, the default process group of `torch.distributed` is initialized, because the
         later phases use collectives (RL80, RL100). A runner on a GPU also sets the device of the rank. A runner on
         CPU initializes the default process group with the backend `gloo` and sets no device. The rank program then
         runs in CPU mode (section 2.8).
      4. The flags of a configuration with a fake runner are flags of the xDiT runner, because the launcher parses
         them with the parser of `xdit` before the ranks start (HL120).
   2. **Resolution.** `instance_rank.py` reads the variable only as `os.environ.get("XDITTEST_RUNNER_FACTORY")`
      (section 2.6.1.1). `load_factory(spec: str | None)` of `xdit_runner.py` returns `xFuserModelRunner` from
      `xfuser.runner` when `spec is None`. Otherwise it splits `spec` on exactly one `:`, rejects an empty or relative
      module name or empty qualified name with `ValueError`, imports the module, walks `.split(".")` with `getattr()`,
      and checks `callable(factory)`. The rank calls `load_factory()` after `process_setup()`, because the default
      factory module `xfuser.runner` imports torch (section 2.3.3). `build_runner(namespace, factory=None)` defaults to
      `xFuserModelRunner` when `factory is None` (section 3.3), so the API that benchmarks use (HL100) does not read
      the variable.
   3. **Reason for an environment variable.** It reaches the ranks through pytest, the launcher and torchrun, and the
      configuration call ([test_definition.md](test_definition.md), section 2.2) and the pytest options (PI20) need no
      parameter for it.
   4. **Guard.** A variable that stays set by mistake replaces the xDiT runner in a real run. Thus the rank writes the
      record `runner_factory=<value>` when the variable is present in `os.environ`, and rank 0 (`int(LOCAL_RANK) == 0`)
      prints a warning to stderr (section 2.6.1.3).

### 2.3 Modules

All modules are in the harness package ([test_definition.md](test_definition.md), section 1.3).

| Module | Content | Dependencies |
|---|---|---|
| `harness/instance_rank.py` | The rank program: `main()`, the order of the phases, the read of `XDITTEST_RUNNER_FACTORY` (section 2.2.6.2), and the top level of section 2.7. | All modules of this table, `torch`, and `torch.distributed`. It imports the modules that import torch or xfuser only inside functions, after `process_setup()` (item 3). |
| `harness/rank_input.py` | `RankInput`: the fields of section 2.2, `to_json()` and `from_json()` with strict JSON (`allow_nan=False`, HL160), and the check of section 2.2.4. | The encoding of [files.md](files.md). No torch, no xfuser and no pytest. |
| `harness/extension_points.py` | `ExtensionPoints`: one method for each extension point (section 2.4). | `rank_input.py`, `replay_lists.py` (`ListsOfA`, section 6.4.6), and `support.py` (`SupportFacts`, section 3.4). No torch and no xfuser at module level. |
| `harness/instance_b.py` | `InstanceB(ExtensionPoints)`: the steps of B ([instance_b.md](instance_b.md)). | `rank_input.py`, `extension_points.py`, `replay_lists.py`, `support.py`, the reader of the rank logs ([files.md](files.md)), and `rank_log_name()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) (section 6.4). No torch and no xfuser at module level. |
| `harness/rank_log.py` | The writer of the rank log (section 2.5), `end_rank()` and `end_with_exception()` (section 2.7). | The encoding of [files.md](files.md) and the names of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases). No torch, no xfuser and no pytest. |
| `harness/device.py` | The steps that depend on the device, and CPU mode (section 2.8). | torch. No rank log, no pytest and no xfuser. |
| `harness/xdit_runner.py` | `parse_flags()`, `load_factory()`, `build_runner()`, `support_facts()`, `pre_build_support_facts()` and `load_model()`, and the calls of `setup_logging()` and `print_args()` of the xDiT runner (sections 2.2, 3 and 4). | `xfuser` and `support.py` (`SupportFacts`). It uses neither the rank log nor pytest. |
| `harness/support.py` | `SupportFacts`, `pre_build_unsupported_reasons()` and `unsupported_reasons()`: the pre-build and post-build support checks of section 3.4. Pure functions of parsed flags, `runner.config`, `SupportFacts`, and `expected_fields`. | None: no torch, no xfuser, no rank log and no pytest. |
| `harness/capture.py` | `run_phase()` and `Capture`, the steps of phase=run (section 5). | `call_tracking.py` ([component_paths.md](component_paths.md), section 1.4), `data_files.py`, `device.py`, `extension_points.py`, `rank_log.py` (the writer and `end_with_exception()`), and `data_file_name()` and `check_basename_length()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases). No pytest. |
| `harness/data_files.py` | The data files of a call (FD30): `UnsupportedData`, `ReadInputs`, `save_inputs()` and `save_outputs()` (sections 5.3 and 5.4), `is_supported_tensor()` (section 5.4.1), `read_inputs()` and `read_outputs()` (section 7.4), `alignment_warnings()` (section 7.5), `compare_outputs()` (section 7.7), the walk over the inputs and the outputs, and the content identifiers (TD75.4). [files.md](files.md) gives the format of the files. | torch, `device.py` (the alignments of section 2.8.3.7) and `weights_only_env.py`. No rank log, no pytest and no xfuser. |
| `harness/after_run.py` | `after_run_phase()`, the steps of phase=after_run (section 6.1). | `replay_lists.py`, `capture.py`, `extension_points.py`, `rank_log.py` (the writer) and `torch.distributed`. No pytest. |
| `harness/replay_lists.py` | The pure functions of RL80: `compare_replay_lists()` with `Comparison` and `Mark` (section 6.2), and `calls_of_a()` and `calls_not_found()` with `ListsOfA` (section 6.4). | None: no torch, no xfuser, no rank log and no pytest (section 6.2). |
| `harness/replay.py` | `replay_phase()`, the steps of phase=replay (section 7). | `data_files.py`, `device.py`, `rank_log.py` (the writer and `end_with_exception()`), `extension_points.py`, `capture.py` (the call-to-case map and `dumped_paths()`, section 5.8), `call_tracking.py` (`replay_target()`, [component_paths.md](component_paths.md), section 5.7), `torch.distributed`, and `data_file_name()` of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases). No pytest. |
| `harness/weights_only_env.py` | `forced_weights_only_value()` (section 7.4.5). | None: no torch, no xfuser, no rank log and no pytest. The launcher also uses it ([processes.md](processes.md)). |

1. Only `instance_rank.py` knows the order of the phases. It calls the modules of the phases and gives them their
   inputs.
2. No module imports `instance_rank.py`. Reason: `python -m harness.instance_rank` runs the file as the module
   `__main__`. An import of `harness.instance_rank` would run the file a second time as another module, with other
   class objects. For this reason, the base class of `InstanceB` is in `extension_points.py`.
3. **Imports before `process_setup()`** (IB10.4). The rank program imports no torch and no xfuser before it calls
   `process_setup()`. B's `process_setup()` imports torch itself, after it blocks the vendor packages (IB10.4). Thus `harness/__init__.py`, which the start of `harness.instance_rank` imports first,
   `instance_rank.py`, `rank_input.py`, `extension_points.py`, `instance_b.py`, `rank_log.py`, `support.py`,
   `replay_lists.py`, and the modules that they import at module level do not import torch or xfuser. [test_definition.md](test_definition.md),
   section 1.3, states the rule for `harness/__init__.py`. `xfuser.runner` imports torch at module level
   ([runner.py:3](../../../xfuser/runner.py#L3-L3)), so the rank imports `xdit_runner.py`, `device.py`,
   `call_tracking.py`, `capture.py`, `data_files.py`, `after_run.py` and `replay.py` only after `process_setup()`.
   1. Reason for the rule for torch: `import torch` loads the device backends that installed packages register as
      entry points of the group `torch.backends`
      ([__init__.py:3017-3054](../../../../../venv/lib/python3.12/site-packages/torch/__init__.py#L3017-L3054),
      [__init__.py:3076-3077](../../../../../venv/lib/python3.12/site-packages/torch/__init__.py#L3076-L3077),
      torch 2.13). Thus torch can import other packages before `process_setup()` blocks them.
4. **Benchmarks** (HL100). `xdit_runner.py`, `support.py`, `data_files.py`, `device.py`, and `weights_only_env.py`,
   like `component_paths.py` and `call_tracking.py` ([component_paths.md](component_paths.md), section 1.4), use
   neither the rank log nor pytest. Benchmark scripts can use them. `harness/__init__.py` imports no harness module and
   no pytest at module level ([test_definition.md](test_definition.md), section 1.3), so an import of these modules
   imports no pytest.

### 2.4 Extension points

1. [index.md](index.md), section 3.2.8, defines the extension points. `instance_rank.py` makes
   one object for the instance of the rank: `ExtensionPoints(rank_input)` in A and `InstanceB(rank_input)` in B.
   `ExtensionPoints.__init__(self, rank_input: RankInput)` stores `self._rank_input = rank_input`. `instance_rank.py`
   calls the methods of the table below at their places. Each method of `ExtensionPoints` does what A does, and its
   docstring states the contract for B. Reasons: the shared program has no checks of the instance, and the code of B
   is in one module. The work that only B does in the shared procedures of RL80 and RL100, for example the list of A's
   calls and the replay of the inputs of A, also enters through extension points that do nothing in A (sections 6
   and 7).

   | Extension point | Place | A | B ([instance_b.md](instance_b.md)) |
   |---|---|---|---|
   | `process_setup()` | The first step of phase=initialization (section 3.1). The rank program has imported no torch and no xfuser before it (section 2.3.3). | Nothing. | Blocks the vendor packages (IB10.4) and sets the matmul precision (IB10.1). |
   | `pre_build_support_reasons(actual, facts) -> list[str]` | Directly after `parse_flags()`, before `build_runner()` (section 3.4.1). `actual` is `vars()` of the parsed flags, and `facts` is `pre_build_support_facts(actual)`. | Returns `[]`. | Returns the reasons of IB80 for explicitly selected attention backends before `_validate_config()` runs. |
   | `support_reasons(config, facts) -> list[str]` | After `build_runner()` (section 3.4.2). `facts` is `support_facts(config)`. | Returns `[]`. | Returns the reasons of IB80 using `config` and `facts` (including model-applied defaults). |
   | `after_load(runner)` | The end of phase=loading, after rank/world-size verification and `device.configure_mode()` (section 4). | Nothing. | Casts the model (IB20). |
   | `model_execution_context()` | Returns a context manager. Entered only around `runner.run(input_args)` (section 5.1.4) and around `target(*args, **kwargs)` in RL100.4 (section 7.2.4). | Returns `contextlib.nullcontext()`. | Enables the dtype audit (IB30) for model and component execution only ([reason](_facts/dispatch-mode-harness-ops.md)). |
   | `pause_audit()` | Returns a re-entrant context manager. Entered inside `Capture.call_started()` and `Capture.call_ended()` around harness work (`save_inputs()`, `save_outputs()`, `get_rng_states()`, synchronizations; section 5.2). | Returns `contextlib.nullcontext()`. | Temporarily suspends IB30 warnings while harness capture code runs inside `runner.run()`. |
   | `after_run_shared(rank) -> tuple[object, object]` | Before the gather of RL80 (section 6.1.2). `rank` is `int(LOCAL_RANK)`. Returns `(shared_value, local_state)`. `shared_value` goes into the gather, so pickle must be able to save it; `local_state` is passed directly to `lists_of_a()`. | Returns `(None, None)`. | Reads the rank log of rank `rank` of A, returning `(shared_value, local_state)` where `shared_value` holds the DUMPED and CASE_CALLS_MISMATCH call identifiers of rank `rank` of A and `local_state` holds the `(call_id, case_id)` DUMPED items in file order (section 6.4.1). |
   | `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases) -> ListsOfA` | After the CASE_CALLS_MISMATCH records (section 6.1.6). `gathered_shared` holds the `shared_value` results of all ranks in rank order; `local_state` is the second element returned by `after_run_shared(rank)`. | Returns `ListsOfA([], {}, [])`. | Returns the list of A's calls, the calls for CALL_A_NOT_APPROPRIATE, and the calls for CALL_A_NOT_FOUND (section 6.4.2). |
   | `dumped_call_settled(call_id: str, paths: tuple[str, ...]) -> None` | Directly after CASE_CALLS_MISMATCH (section 6.3), REPLAYED, CALL_A_NOT_APPROPRIATE (section 7.1), and after RL65.2 synchronization on replay failures of A's inputs (section 7.3.3). In B, these are the records that settle a DUMPED call (HLS16). The statuses of the fidelity check, which settle the call in A, are not places of this method. `paths` is a flat tuple of the absolute path strings from the field `files=` of the DUMPED record (section 5.8). No DUMPED call settles in phase=run (HLS17 rows 5 and 20). | Nothing. | Deletes the files of `paths` (RL120). |
   | `cast_inputs_of_a(args, kwargs) -> tuple[tuple, dict]` | RL100.2 of the replay of the inputs of A, after the read (section 7.2.2.2). `args` and `kwargs` are the inputs of A of the read. The replay uses the result. Contract: the method does not mutate `args`, `kwargs` or the objects in them. The result has the structure of `args` and `kwargs`, with one object for each object that they contain several times (FD30.1), and each tensor that the method does not cast stays the same object. Thus `alignment_warnings()` identifies tensors created by the cast by object identity (section 7.5): if the method mutated a container of `args` or `kwargs` in place to hold a cast tensor, `alignment_warnings()` would reach that cast tensor while walking `read.args`/`read.kwargs` and mistakenly check its alignment. | Returns `(args, kwargs)`. A never calls it, because its list of A's calls is empty (section 7.1.4). | Casts the inputs to the reference dtype (IB18) and keeps their layout (FD30.1). |

2. An exception of an extension point ends the rank, as section 2.7 says. One method differs: an `Exception` of
   `cast_inputs_of_a()` gives REPLAY_CAST_FAILED (RL100.2, section 7.3).
3. Reason for the parameters of `dumped_call_settled()`: the rank keeps the paths of the files of each DUMPED call
   (section 5.8), so B needs no second copy of the rules of the file names, and the call identifier lets B name the
   call in a message.

### 2.5 Writer of the rank log

1. **Creation** (RL10). Before starting torchrun, the launcher checks that no rank log of the instance
   (`<instance>_rank_*.jsonl`) already exists in `config_dir` and exits with a nonzero code if any exists (RL10,
   TD140; [processes.md](processes.md) ). As defense in depth (for parallel sessions and direct rank
   invocations), the rank creates its rank log with `open(path, "x", encoding="utf-8")`, where `path` is `config_dir`
   joined with `rank_log_name(instance, rank)` of
   [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) and `rank` is
   `int(LOCAL_RANK)`.
   1. The mode `"x"` fails if the file exists, which RL10 makes an error. The rank then writes nothing into the file,
      prints the reason to stderr and returns `1` (section 2.7). Reason: the file belongs to another writer, and
      without the launcher's pre-launch check a pre-existing rank log containing `finished=true` or an instance-level
      `status=UNSUPPORTED` would trigger TD120.3 or TD120.1 instead of TD120.2. The user is responsible for parallel
      sessions (FD10).
   2. Every other error of `open()` has the same effect.
2. **Records.** The writer has two methods that write a record. `start_phase(name)` validates `name` against the six
   phase names (`initialization`, `loading`, `run`, `after_run`, `replay`, `cleanup`), updates the writer's current
   phase **before** writing (so `phase=run` gets `duration_excluded=0.0` and `phase=after_run` omits it), and writes
   the record `phase=<name>` (RL20). `write(fields)` copies `fields` without mutating the caller's dictionary, rejects
   caller-supplied reserved keys (`timestamp`, `duration_excluded`) via item 6, and writes a record from the fields.
   The writer does not read field values to infer the phase. For each record, the writer:
   1. adds the timestamp in UTC, in the ISO 8601 format `YYYY-MM-DDThh:mm:ssZ` (RL10; 1-second resolution is kept). [files.md](files.md) names the field;
   2. in phase=run, adds `duration_excluded` (item 4);
   3. encodes the record as one line with strict JSON (`allow_nan=False`, HL160; [files.md](files.md)), writes the line
      with its `\n`, and calls `flush()` (RL10).

   The file stays open until the rank ends. The writer never reads, changes or deletes a line (RL10).
3. **No `os.fsync()`.** Reason: the launcher and the pytest part read the file through the same kernel, which shows
   them the flushed data at once. `fsync()` helps only when the machine crashes, and the harness does not handle a
   crash of the machine.
4. **`duration_excluded`** (RL70). The writer keeps the counter in seconds, as a `float` measured with
   `time.monotonic()`.
   1. `start_phase("run")` sets the counter to `0.0`, and its record has `duration_excluded=0.0`.
   2. Each later record of phase=run has the current value. The records of the other phases have no such field.
   3. The context manager `excluded()` of the writer checks `current_phase == "run"` on entry and adds the duration of
      its block to the counter in a `finally` clause, so also when the block raises. Nested blocks count once: only the
      outermost block adds its duration. Outside phase=run, `excluded()` adds nothing. Section 5.7 tells which code
      runs inside `excluded()`.
5. The writer does not check the rules of HLS30. Reason: such a check could raise inside `call_started()`, which must
   not raise ([component_paths.md](component_paths.md), section 5.5). The tests of the harness check the records.
6. **Errors.** The writer uses strict JSON (`allow_nan=False`, HL160, no float-string decoding) and
   accepts only exact built-in field value types (`type(v) in (str, int, float, bool, type(None), list, tuple, dict)`)
   with finite `float` values (`math.isfinite`) and exact `str` keys on all `dict` objects (top-level and nested). If
   validation, encoding (including circular references or reserved keys), `write()`, or `flush()` raises any
   `Exception`, the writer attempts to print the reason to stderr (ignoring any stderr error such as
   `BrokenPipeError`) and unconditionally calls `end_rank(1, self)` (section 2.7) in a `finally` clause, without a
   further record. The top level of section 2.7 prints the traceback of an exception before it writes the record
   `exception=`, so this end does not lose the traceback. The instance ends as a crash (TD120.2). Reasons: a rank log
   that lost a record misleads the launcher and the pytest part, and the writer runs inside `call_started()`, which
   must not raise ([component_paths.md](component_paths.md), section 5.5).

### 2.6 Start, records and end

1. **Order.** `main()` of `instance_rank.py` does these steps:
   1. It validates `sys.argv`, reads the rank input with `RankInput.from_json()`, validates `LOCAL_RANK` and
      `LOCAL_WORLD_SIZE`, and reads `XDITTEST_RUNNER_FACTORY` as `os.environ.get("XDITTEST_RUNNER_FACTORY")` (section
      2.2).
   2. It creates its rank log (section 2.5) and writes `started=true world_size=<W>`, where W is
      `int(LOCAL_WORLD_SIZE)` (RL30).
   3. If `XDITTEST_RUNNER_FACTORY` is present in `os.environ`, it writes `runner_factory=<value>`, and rank 0
      (`int(LOCAL_RANK) == 0`) prints a warning to stderr (section 2.2.6.4).
   4. It runs phase=initialization (section 3). `process_setup()` is the first step of this phase. Directly after
      `process_setup()`, the rank enters `torch.inference_mode()`, as `main()` of the xDiT runner runs inside it
      ([runner.py:217-219](../../../xfuser/runner.py#L217-L219)). The block stays until the rank ends, so the pipeline
      run, the replays with the reads and the casts of RL100.2, and the cleanup run inside it (RL90). Reason: `run()` of the model also runs under
      `torch.inference_mode()`
      ([base_model.py:1434-1435](../../../xfuser/model_executor/models/runner_models/base_model.py#L1434-L1435)), so
      the replays run in the autograd mode in which `run()` starts the pipeline. Code inside `run()` can still change
      the mode around a call, and the rank does not restore such a change in the replay.
   5. It runs phase=loading, phase=run, phase=after_run, phase=replay and phase=cleanup (sections 4-8).
   6. It writes `finished=true` (RL130), and `main()` returns 0 (sections 2.7 and 8).
2. **Records of sections 2-4 and 8.** [files.md](files.md) defines the encoding and the names of the fields.

   | Record | When | Requirement |
   |---|---|---|
   | `started=true world_size=<W>` | The first record. | RL30 |
   | `runner_factory=<value>` | After `started=true`, only with `XDITTEST_RUNNER_FACTORY` (section 2.2.6). | HL80 |
   | `phase=<name>` | The start of each phase, written by `start_phase()` (section 2.5). | RL20 |
   | `flags=<list of str>` | Before the parse (section 3.2). | HL80 |
   | `status=UNSUPPORTED reason=<reasons>` | After the pre-build or post-build support check, if it found a reason (section 3.4). | RL40, TD200, IB80 |
   | `exception=<type>: <message> traceback=<text>` | An exception ends the rank (section 2.7). | HL80, IA80 |
   | `finished=true` | After phase=cleanup (section 8). | RL130 |

### 2.7 End of the rank, exceptions and exit codes

1. **End of the rank.** Every end of the rank goes through `end_rank(code: int, writer: RankLogWriter | None = None)`
   of `rank_log.py`. It closes `writer` if it is not `None` and open, flushes `sys.stdout` and `sys.stderr`, and calls
   `os._exit(code)`. `end_rank()` never raises: it ignores errors of the close and of the flushes, so that `os._exit()`
   always runs. `instance_rank.py` wraps its entrypoint in `if __name__ == "__main__":` (so importing
   `harness.instance_rank` in harness tests does not execute `main()`), passing the open `writer` (or `None` before
   creation) into `end_rank()` and `end_with_exception()`. `main()` returns its exit code for intended ends:
   rank-input/environment/log-open validation errors (sections 2.2.4 and 2.5.1, returning `1` after printing to
   stderr), instance-level UNSUPPORTED (section 3.4, returning `1`), and normal completion after `finished=true`
   (section 8, returning `0`). Other ends call `end_rank(1, writer)` (section 2.5.6) or `end_with_exception(exc,
   writer)` directly (RL65 and capture defects).
   1. Reason for `os._exit()`: it skips Python interpreter shutdown, exit handlers and finalizers. While the process
      group is live and other ranks wait in a collective, normal interpreter shutdown can block (assumption, not
      verified by a run), turning a crash into a hang. Calling `os._exit(0)` after `finished=true` also avoids GPU/ROCm
      atexit destructor hangs before the `since_last_record` timeout. Note that `os._exit()` does not flush C/C++
      `stdio` buffers beyond Python's `sys.stdout`/`sys.stderr` flushes.
2. **Exceptions.** The `if __name__ == "__main__":` block catches every `BaseException` that leaves `main()`, also
   `SystemExit` and `KeyboardInterrupt`, and calls `end_with_exception(exception: BaseException, writer: RankLogWriter
   | None = None)` of `rank_log.py`. `end_with_exception()` never raises:
   1. inside independent `try ... except BaseException:` blocks, it formats `exception` as `f"{type(e).__name__}: {e}"`
      (falling back to `type(e).__name__` if `str(e)` raises) and `"".join(traceback.format_exception(e))` (which
      preserves Python 3.11+ `__notes__`, sections 5.6.2.1 and 7.3.4), prints the traceback to stderr (ignoring stderr
      errors such as `BrokenPipeError`), and, if `writer` is not `None` and open, writes the record
      `exception=<type>: <message> traceback=<text>`, without `case=` and without `status=` (HL80, HLS30);
   2. in a `finally:` block, it unconditionally calls `end_rank(1, writer)`.

   The ends at once of RL65.2 (sections 5 and 7), RL65.3 (section 5), RL65.4 (section 7), and capture defects (section
   5.2.5) all call `end_with_exception(exc, writer)` with the rank's `writer`. Reason: one exception-safe
   implementation for all these ends without hidden global state, and the rank log names the exception that ended the
   rank (HL80).
3. **Exit codes.** The exit code is 0 only after `finished=true`. Every other end of the rank has the exit code 1.
   Examples:
   1. the instance-level UNSUPPORTED (RL40, section 3.4);
   2. an exception that ends the rank, also `SystemExit(0)`. For example, the flag `--help` makes argparse print the
      help and raise `SystemExit(0)`. The launcher parses the flags first and stops on `--help` (HL120), so only a
      rank that gets its flags without the launcher, for example in a test of the harness, sees it;
   3. the ends at once of RL65.2 (sections 5 and 7), RL65.3 (section 5) and RL65.4 (section 7), and the end for a
      defect of the harness in the capture (section 5.2.5);
   4. an error of the rank input (section 2.2.4) or of the rank log (sections 2.5.1 and 2.5.6).
4. When a rank exits with a nonzero code, torchrun stops the other ranks (RL40). The launcher sees only the exit code
   of torchrun ([processes.md](processes.md)). The instance ends as a crash (IA80, TD120.2), unless a rank log has the
   instance-level UNSUPPORTED (TD120.1) or all N rank logs have `finished=true` (TD120.3).
5. **Exceptions of a call.** FIDELITY_EXCEPTION and REPLAY_EXCEPTION (RL100, section 7) stay inside the rank: the rank
   records the status and continues with the next call. CALL_EXCEPTION does not: after the record, RL60 raises the
   same exception again, so that the pipeline handles it as it does without the harness (section 5). If the pipeline
   does not handle it, the exception leaves `runner.run()` and ends the rank through item 2, as a crash (IA80). The
   call keeps its CALL_EXCEPTION, which is settled (HLS16), so TD120.2.2 appends nothing to it.

### 2.8 Device and CPU mode

1. **Rule** (HL140). When the backend of the default process group of `torch.distributed` is `gloo`, the rank runs
   in CPU mode: it uses no device and makes no CUDA call. Otherwise, it runs in GPU mode and records the explicit
   device `torch.device("cuda", torch.cuda.current_device())` set by the runner for the rank. The rank calls
   `device.configure_mode()` once in phase=loading directly after `load_model()` and the rank/world-size check
   (section 4.3), before `after_load()`, and keeps that mode and device until the end.
2. **Reasons for this rule.**
   1. It needs no interface besides the contract of the runner: a fake runner on CPU initializes `gloo`.
   2. torch keeps the tensors of the collectives of `gloo` on the CPU, so the backend already decides where the
      collectives of the rank run (RL80, RL100, section 8).
   3. xDiT initializes the default process group with `gloo` only on Apple MPS
      ([envs.py:142-152](../../../xfuser/envs.py#L142-L152)), which the harness does not support
      ([index.md](index.md), section 2.2.7). xDiT also makes `gloo` subgroups, but the rule reads only the default
      process group.
   4. A CUDA call in CPU mode would create a device context on a GPU of the machine, also in a test that must run on
      CPU only.
   5. Passing the explicit `torch.device("cuda", idx)` captured at `configure_mode()` to `torch.cuda.synchronize()`,
      `torch.cuda.get_rng_state()`, and `torch.cuda.set_rng_state()` prevents operating on the wrong GPU if a component
      mutated `current_device()`, and [avoids calling `current_device()`](_facts/cuda-rng-set-state-host-only.md) during
      `set_rng_state()` cleanup on a broken device.
3. **Public API of `harness/device.py`.** `device.py` keeps module state initialized as unconfigured (`_cpu_mode: bool
   | None = None`, `_cuda_device: torch.device | None = None`). Calling `synchronize()`, `get_rng_states()`, or
   `set_rng_states()` before `configure_mode()` raises `RuntimeError`.
   1. `RngStates = tuple[torch.Tensor, torch.Tensor | None]`: `(cpu_state, cuda_state)` where `cpu_state` is the CPU
      `uint8` tensor from `torch.get_rng_state()` and `cuda_state` is `None` in CPU mode or the CPU `uint8` tensor from
      `torch.cuda.get_rng_state(cuda_device)` in GPU mode.
   2. `configure_mode() -> bool`: reads `torch.distributed.get_backend() == "gloo"`, sets `_cpu_mode` and (in GPU mode)
      `_cuda_device = torch.device("cuda", torch.cuda.current_device())`, and returns `_cpu_mode`.
   3. `is_cpu_mode() -> bool`: returns the configured mode (or raises `RuntimeError` if unconfigured).
   4. `synchronize() -> None`: no-op in CPU mode (HL140); calls `torch.cuda.synchronize(_cuda_device)` in GPU mode.
      Used for RL65.3, RL65.1, RL65.4, and RL65.2.
   5. `get_rng_states() -> RngStates`: returns `(torch.get_rng_state(), None)` in CPU mode, or
      `(torch.get_rng_state(), torch.cuda.get_rng_state(_cuda_device))` in GPU mode (IA20, RL100.4).
   6. `set_rng_states(states: RngStates) -> None`: validates that `states` matches the configured mode (`cuda_state is
      None` in CPU mode, `isinstance(cuda_state, torch.Tensor)` in GPU mode), calls `torch.set_rng_state(cpu_state)`,
      and in GPU mode calls `torch.cuda.set_rng_state(cuda_state, _cuda_device)`.
   7. `alignment(device: torch.device) -> int`: returns the allocator alignment guarantee (FD30.4): `64` bytes for
      `device.type == "cpu"` (`gAlignment` in `c10/core/alignment.h`), `512` bytes for `device.type == "cuda"` (the
      caching allocator rounds each block size up to a multiple of `kMinBlockSize`, 512, in
      `c10/core/AllocatorConfig.h` and `round_size()` in `c10/cuda/CUDACachingAllocator.cpp`, torch 2.13; a probe with
      ROCm found storage data pointers `0 mod 512` before and after `torch.load()`), and raises `ValueError` for any
      other device type. `alignment()` does not depend on `_cpu_mode`.

   `capture.py` and `replay.py` always call `device.synchronize()`, `device.get_rng_states()`, and
   `device.set_rng_states()` unconditionally through the `device` module object (not bound at import and without
   gating on `is_cpu_mode()` at the call site), so the tests of HL140 can monkey-patch them in CPU mode. The barriers
   of RL100 work with `gloo`. The placement of the inputs of a replay on a device needs no step of this module:
   `torch.load()` puts each tensor on the device of the run (FD30.1), and rank r of A and rank r of B use the same
   device, because the xDiT runner selects the device of a rank by its local rank
   ([parallel_state.py:258-271](../../../xfuser/core/distributed/parallel_state.py#L258-L271)).

## 3. phase=initialization

The rank writes `phase=initialization` and does the steps of this section in this order. TD100.4 (the field
`since_last_record`) is the deadline of this phase.

### 3.1 Process setup

1. The rank calls `process_setup()` (section 2.4). Before this call, the rank program has imported no module that
   imports torch or xfuser (section 2.3.3).
2. Then the rank enters `torch.inference_mode()` (section 2.6.1.4). When `XDITTEST_RUNNER_FACTORY` is not set,
   `xdit_runner.py` calls `setup_logging()` of the xDiT runner, as `main()` does
   ([runner.py:197](../../../xfuser/runner.py#L197-L197)); when a custom factory is set, `xdit_runner.py` configures
   `logging.basicConfig(level=logging.INFO)` directly so that fake-runner tests do not unconditionally import
   `xfuser.runner` (which mutates `os.environ` at [runner.py:18-22](../../../xfuser/runner.py#L18-L22) if `RANK` is
   unset).
3. Then it gets the factory of the runner with `load_factory(spec)` of `xdit_runner.py` (section 2.2.6.2).

### 3.2 Flags and parse

1. The rank writes the record `flags=<the runner flags>` (HL80). The record comes before the parse, so the rank log
   shows the input of a parse that fails.
2. `parse_flags()` of `xdit_runner.py` parses the runner flags with the parser of the xDiT runner (TD50,
   [test_definition.md](test_definition.md), section 3.1.7):
   `xFuserArgs.add_runner_args(FlexibleArgumentParser(description="xFuser Arguments")).parse_args(flags)`, as
   `main()` does ([runner.py:198-199](../../../xfuser/runner.py#L198-L199)).
3. On an error, argparse prints its message to stderr and raises `SystemExit(2)`, because
   `FlexibleArgumentParser.parse_args()` calls the method of `argparse.ArgumentParser`
   ([args.py:54-69](../../../xfuser/config/args.py#L54-L69)). The rank ends as section 2.7 says, and the instance
   ends as a crash (IA80). The launcher parses the flags before the ranks start (HL120), so this error is rare.
4. Directly after the parse and before `build_runner()`, the rank runs the **pre-build support check** (section 3.4.1).
   If it finds any reason, the rank writes the instance-level `status=UNSUPPORTED` record (section 3.4.4) and `main()`
   returns `1` without calling `build_runner()`.

### 3.3 Build of the runner

1. `build_runner(namespace, factory=None)` of `xdit_runner.py` defaults `factory` to `xFuserModelRunner` when `factory`
   is `None`, and calls `factory(vars(namespace))` with the factory of section 3.1.3, as `main()` calls
   `xFuserModelRunner(args)` ([runner.py:200-201](../../../xfuser/runner.py#L200-L201)). Then it calls
   `runner.print_args(vars(namespace))`, as `main()` does ([runner.py:202](../../../xfuser/runner.py#L202-L202)).
   `print_args()` logs only from the last rank
   ([runner_utils.py:25-48](../../../xfuser/core/utils/runner_utils.py#L25-L48)).
2. `xFuserModelRunner.__init__()` ([runner.py:85-98](../../../xfuser/runner.py#L85-L98)) does these steps:
   1. it loads the runtime of xDiT (`_model_registry()`);
   2. it makes the `xFuserArgs` object with `from_runner_args()`. `__post_init__()`
      ([args.py:411](../../../xfuser/config/args.py#L411-L411)) sets derived settings, for example `cache_method`
      ([args.py:468-482](../../../xfuser/config/args.py#L468-L482));
   3. it calls `create_config()`, which initializes the distributed environment if it is not initialized, and takes
      the world size from `torch.distributed` ([args.py:1899-1902](../../../xfuser/config/args.py#L1899-L1902));
   4. it builds the runner model object. The constructor applies the defaults of the model to the `xFuserArgs`
      object, for example the default attention backend
      ([base_model.py:456](../../../xfuser/model_executor/models/runner_models/base_model.py#L456-L456),
      [base_model.py:792-803](../../../xfuser/model_executor/models/runner_models/base_model.py#L792-L803)), and
      validates the configuration
      ([base_model.py:457](../../../xfuser/model_executor/models/runner_models/base_model.py#L457-L457)). It does not
      load the weights. `initialize()` loads them (section 4).
3. **N** (HL120). xDiT checks that N matches the parallel degrees. `add_runner_args()` does not expose
   `--dit_parallel_size` (which is registered only in `add_cli_args()`,
   [args.py:766](../../../xfuser/config/args.py#L766-L766)), so `dit_parallel_size` keeps its dataclass default `0`
   ([args.py:258](../../../xfuser/config/args.py#L258-L258)) and `create_config()` sets it to `world_size`
   ([args.py:1904-1905](../../../xfuser/config/args.py#L1904-L1905)). Then the parallel configurations check their
   degrees against it: `DataParallelConfig` ([config.py:140-145](../../../xfuser/config/config.py#L140-L145)),
   `TensorParallelConfig` ([config.py:183](../../../xfuser/config/config.py#L183-L183)), `FullyShardConfig`
   ([config.py:194-196](../../../xfuser/config/config.py#L194-L196)), `PipeFusionParallelConfig`
   ([config.py:217-218](../../../xfuser/config/config.py#L217-L218)), and `ParallelConfig`, which requires that the
   product of the degrees is equal to the world size ([config.py:254-264](../../../xfuser/config/config.py#L254-L264)).
   The `AssertionError` or `ValueError` ends the rank (section 2.7), so the instance ends as a crash (IA80). The
   harness has no check of its own (HL120).
   1. **`PYTHONOPTIMIZE`.** Most of these checks are `assert` statements. Python removes them when `PYTHONOPTIMIZE`
      has a non-empty value other than an integer equal to `0` (`__debug__` stays `True` for `""` and `"0"`). torchrun
      gives the environment to the ranks. Thus the launcher stops with an error of the launcher (TD140) when
      `PYTHONOPTIMIZE` is set to a non-empty value that does not parse as integer `0` (mirroring the `PET_*` and
      `TORCH_FORCE_WEIGHTS_ONLY_LOAD` runtime rules), and the message names the variable and these checks
      ([processes.md](processes.md)). The option `-O` of the launcher needs no check: torchrun starts the ranks
      without it.
4. **Reason for the two-stage support check around the build in phase=initialization**.
   1. **Why a pre-build check is needed before `build_runner()`:** `xFuserModelRunner.__init__()` runs
      `xFuserModel._validate_config()` ([base_model.py:457](../../../xfuser/model_executor/models/runner_models/base_model.py#L457-L458)).
      In instance B, `process_setup()` blocks vendor packages such as `aiter` before `build_runner()`. If a hyphenated
      user key defeats layer 2 or layer 3 (for example `gemm-quantization: low=fp4,high=fp6` or `use-fp8-comms: true`),
      or if the user selects `Reference(self_attention_backend="aiter_fp8")` on MiniMax-H3 (whose `_validate_config()`
      imports `aiter` at [minimax_h3.py:779-784](../../../xfuser/model_executor/models/runner_models/minimax_h3.py#L779-L784)),
      running `build_runner()` first crashes inside `_validate_config()` instead of reporting `UNSUPPORTED` as required
      by [test_definition.md](test_definition.md), section 3.2.4, and IB80. Checking expected settings, explicit IB80
      backends, and explicit unsupported flags right after `parse_flags()` returns `UNSUPPORTED` cleanly and avoids
      loading xDiT's runtime and initializing `torch.distributed` for those configurations.
   2. **Why a post-build check is still needed after `build_runner()`:** Some unsupported conditions depend on defaults
      or derived settings that only `xFuserArgs.__post_init__()` or the model constructor populates (item 2.4) — for
      example `hybrid_gemm_schedule` loaded from a `gemm_config` file
      ([args.py:651-662](../../../xfuser/config/args.py#L651-L662)), FastH3 setting the default attention backend
      `TRITON_VSA_H3` which declares `Sparsity.H3`
      ([minimax_h3.py:1102](../../../xfuser/model_executor/models/runner_models/minimax_h3.py#L1102-L1102)), or a model
      setting `cross_attention_backend` in its constructor. xDiT separates the build
      ([runner.py:85-98](../../../xfuser/runner.py#L85-L98)) from weight loading in `initialize()`
      ([runner.py:107-120](../../../xfuser/runner.py#L107-L120)).
   3. **Remaining build-failure cost:** A configuration whose unsupported setting comes only from inside `gemm_config`
      (or an invalid configuration that xDiT itself rejects in `_validate_config()`) can still fail inside
      `build_runner()`, ending the instance as a crash (IA80) rather than UNSUPPORTED. The user is responsible for a
      configuration that xDiT itself rejects (TD200).

### 3.4 Support check

1. **Pre-build check** (after `parse_flags()`, before `build_runner()`). The rank calls
   `pre_build_support_facts(actual)` of `xdit_runner.py`, then
   `pre_build_unsupported_reasons(actual, pre_facts, expected, expected_fields)` of `support.py`, and appends the
   reasons returned by `points.pre_build_support_reasons(actual, pre_facts)` (section 2.4). `actual` is `vars()` of the
   parse of the runner flags (section 3.2), `expected` is `vars()` of the parse of `expected_flags` (item 3), and
   `expected_fields` comes from the rank input (section 2.2). This stage checks:
   1. expected settings (item 3);
   2. every explicit flag condition in [unsupported.md](unsupported.md) detectable directly from `actual` and
      `pre_facts`: `profile`, step caching (`cache_method`, `use_teacache`, `use_fbcache`), per-step stateful
      schedules/permutations (`use_hybrid_attn_schedule`, `use_hybrid_gemm_schedule`, `solattn_beta_schedule`,
      `use_sparseattn_head_balance`, `use_spargeattn_head_balance`), CPU offload modes unsupported in version 1
      (`enable_group_cpu_offload`, `enable_sequential_cpu_offload`), `pipefusion_parallel_degree > 1`,
      `fully_shard_degree > 1`, and sparsity (`Sparsity.VSA` or `Sparsity.H3`) of any explicitly named attention
      backend;
   3. in B, `pre_build_support_reasons(actual, pre_facts)` for IB80 on any explicitly named attention backend.
2. **Post-build check** (after `build_runner()`). The rank calls `support_facts(runner.config)` of `xdit_runner.py`,
   then `unsupported_reasons(runner.config, facts)` of `support.py`, and appends `points.support_reasons(runner.config,
   facts)` (section 2.4).
   1. The post-build check reads `runner.config`: the `xFuserArgs` object after `__post_init__()`, `create_config()`,
      and the constructor of the model (section 3.3.2), including `_customize_settings()`
      ([base_model.py:454](../../../xfuser/model_executor/models/runner_models/base_model.py#L454-L454)).
   2. **`SupportFacts` contract.** `SupportFacts` is a frozen dataclass of `support.py` that holds the xDiT metadata
      needed by `support.py` and `instance_b.py` without either module importing `xfuser`: for each selected attention
      backend (`self` and, if set, `cross`), its resolved backend name, declared `Sparsity` name (or `None`), whether
      its `Spec` declares a fallback, and the tuple of vendor package names its `Spec` requires. `support_facts(config)`
      and `pre_build_support_facts(actual)` of `xdit_runner.py` read only `config` (or `actual`) and
      `xfuser.core.attention.registry` — they read no private attribute of `xFuserModelRunner`, matching the fake-runner
      contract of section 2.2.6.1.
3. **Expected settings** ([test_definition.md](test_definition.md), section 3.2.4). `parse_flags()` of
   `xdit_runner.py` parses `expected_flags` (section 2.2) with the parser of section 3.2. For each name in
   `expected_fields`, the field with that name in `actual` must be equal (`==`) to the field with that name in
   `expected`. A field that is missing in one of the two parses does not match. The reason names the field and both
   values. Example: the `args` key `use-torch-compile: true` turns on `use_torch_compile` in `actual`, which layer 2
   turns off, so `actual` has `True` and `expected` has `False`.
   1. Reasons for the comparison of two parses:
      1. Both values come from the same parser, so they have the same type. The parser converts some values: for
         example, `--gemm_quantization none` gives a `GemmQuantizationSpec`
         ([args.py:174-175](../../../xfuser/config/args.py#L174-L175), [gemm.py:187-190](../../../xfuser/config/gemm.py#L187-L190)),
         which no value of JSON can be equal to.
      2. A setting that a layer removes gives the default of the parser in both parses.
      3. The check reads the parses, not `runner.config`. Thus a default that the constructor of a model applies
         gives no false mismatch. For example, Prism sets `cross_attention_backend` when `attention_backend` is
         `TRITON_BSA` and the cross-attention backend is not set
         ([prism.py:115-118](../../../xfuser/model_executor/models/runner_models/prism.py#L115-L118)).
      4. The code that makes a layer also makes `expected_flags` and `expected_fields`, so the rank needs no
         constants of TD90 and no code of B for this check.
4. **Record.** If either stage finds at least one reason, the rank writes one instance-level record
   `status=UNSUPPORTED reason=<reasons>`, with all reasons joined by `; `, and `main()` returns 1 (RL40, section 2.7).
   Reasons for one record with all reasons: the user can fix all of them at once, and TD120.1 copies the reason of one
   record to the cases. On homogeneous multi-GPU nodes all ranks have the same settings and write the same record; if
   ranks ever differ (for example heterogeneous per-rank devices or asymmetric fake-runner tests), the launcher selects
   the reason deterministically by lowest rank number ([processes.md](processes.md)).

## 4. phase=loading

1. The rank writes `phase=loading` (RL20). The deadline is `loading` (TD100.1, TD100.2).
2. `load_model()` of `xdit_runner.py` does what `main()` does
   ([runner.py:204-205](../../../xfuser/runner.py#L204-L205)): `input_args = runner.preprocess_args(vars(namespace))`
   and `runner.initialize(input_args)`. `initialize()` ([runner.py:107-120](../../../xfuser/runner.py#L107-L120))
   calls `xFuserModel.initialize()`
   ([base_model.py:518-606](../../../xfuser/model_executor/models/runner_models/base_model.py#L518-L606)), which loads
   the pipeline, initializes runtime state (line 545), materializes replicated/quantized weights (line 547), sets up
   parallel VAE and runtime options (lines 549–553), calibrates FP8 communication if enabled (lines 554–563), and
   prepares SDMA overlap if enabled (lines 584–591). The rank keeps `input_args` for `runner.run(input_args)` in
   phase=run.
   1. **`--use_fp8_comms` calibration pass.** When `--use_fp8_comms` is enabled in A without `--fp8_comms_scale`,
      `setup_fp8_comms()` ([fp8_comms.py:532-556](../../../xfuser/core/distributed/fp8_comms.py#L532-L556)) executes a
      full eager pipeline pass during `phase=loading`, under `Deadlines.loading` (default 5 minutes in A). Such
      configurations should pass `--fp8_comms_scale` or override `Deadlines.loading` accordingly.
3. **Check of the rank numbers, world size, and CPU mode.** Directly after `load_model()` and before `after_load()`,
   the rank checks that `torch.distributed.is_initialized()` is true (raising `RuntimeError` if not), checks that
   `torch.distributed.get_rank()` is equal to `int(LOCAL_RANK)` and that `torch.distributed.get_world_size()` is equal
   to W (section 2.6.1.2, raising `RuntimeError` with these four values on mismatch), and then calls
   `device.configure_mode()` to decide CPU mode vs GPU mode and capture the rank's CUDA device once (section 2.8.1).
   Any `RuntimeError` here ends the rank as a crash (section 2.7.2, IA80).
   1. Reason: the contract of the runner initializes the default process group by the end of `initialize()`
      (section 2.2.6.1.3), and the later phases rely on this identity—in `runner.run()`, in the barrier before
      phase=after_run (section 6), and in the gather of section 6.1.3, where item i comes from rank i of the default
      process group and sections 6.2-6.4 use i as the rank number of the rank logs (in `reason=` of CASE_CALLS_MISMATCH
      and in B to pair rank r of B with rank r of A). Checking here fails fast before `after_load()`, `runner.run()`,
      and any collective of section 6, and prevents silent status corruption.
   2. With the xDiT runner on one node, the check passes. `create_config()` calls `init_distributed_environment()`
      without arguments ([args.py:1901](../../../xfuser/config/args.py#L1901-L1901)), so it uses the defaults
      `world_size=-1`, `rank=-1` and `distributed_init_method="env://"`
      ([parallel_state.py:238-241](../../../xfuser/core/distributed/parallel_state.py#L238-L241)). It gives them to
      `torch.distributed.init_process_group()`
      ([parallel_state.py:278-283](../../../xfuser/core/distributed/parallel_state.py#L278-L283)), so torch takes the
      rank from `RANK` and the world size from `WORLD_SIZE` (`_env_rendezvous_handler()`,
      [rendezvous.py:269-274](../../../../../venv/lib/python3.12/site-packages/torch/distributed/rendezvous.py#L269-L274),
      torch 2.13). torchrun constructs each `Worker` with `global_rank = base_global_rank + local_rank` and
      `world_size = global_world_size`
      ([api.py:681-688](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/api.py#L681-L688),
      torch 2.13), and sets `RANK`, `LOCAL_WORLD_SIZE`, and `WORLD_SIZE` from those fields
      ([local_elastic_agent.py:416](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/local_elastic_agent.py#L416-L416),
      [local_elastic_agent.py:420-421](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/local_elastic_agent.py#L420-L421)).
      `_set_local_rank_env()` sets `LOCAL_RANK` to `str(local_rank)` when `virtual_local_rank` is false, and forces
      `"0"` when `virtual_local_rank` is true
      ([local_elastic_agent.py:484-512](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/local_elastic_agent.py#L484-L512));
      the launcher rejects non-zero `PET_VIRTUAL_LOCAL_RANK` ([processes.md](processes.md)). On one node
      (`--nnodes=1 --node_rank=0`, HL120), `group_world_size` is 1 and `group_rank` is 0, so `base_global_rank` is 0
      ([api.py:621](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/api.py#L621-L621)
      when `TORCH_ELASTIC_WORKER_IDENTICAL=1`;
      [api.py:649](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/api.py#L649-L649)
      otherwise) and `global_world_size` equals `LOCAL_WORLD_SIZE`
      ([api.py:620](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/api.py#L620-L620),
      [api.py:647](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/api.py#L647-L647)).
      Thus only a defect fails the check, for example a fake runner (section 2.2.6) that initializes the default
      process group with other rank numbers or another world size.
4. Then the rank calls `after_load(runner)` (section 2.4).
5. This phase has no statuses (RL50). An exception ends the rank (section 2.7).

## 5. phase=run and the capture

The rank writes `phase=run` with `start_phase("run")` (RL20). The deadlines are `run` (TD100.1, TD100.2) and `call`
for each call (TD100.3). Then `run_phase()` of `harness/capture.py` does the steps of section 5.1.

### 5.1 Steps of the phase

1. **Path checks** (RL60). `run_phase()` calls `resolve_paths(runner.model, cases)` of `call_tracking.py`
   ([component_paths.md](component_paths.md), section 4.1). `cases` is the field `cases` of the rank input: the
   selected cases in the order of `components` (section 2.2.3). For each case of `cases` that has an entry in
   `PathResolution.errors`, in the order of `cases`, the rank writes
   `status=UNRESOLVABLE_PATH case=<case_id> reason=<reason>` (CP140, HLS17 row 18). Such a case gets no interception
   and no NOT_REACHED (RL60), because it is not in the unseen cases set (section 5.2.1.1).
2. **Capture and tracker.** The rank makes the capture (section 5.2) with the cases without a path error and `points`
   (section 2.4). Then it makes `CallTracker(resolution, capture)`, which installs the interceptions
   (component_paths.md section 5.1.1).
3. **Interception records** (CP85.6). For each record of `tracker.interception_records()`, in its order, the rank
   writes `call_rule=<rule> mechanism=<mechanism> element=<element> cases=<list of case identifiers>`, without `case=`
   (component_paths.md section 5.6). The rank with `LOCAL_RANK` 0 also prints each record to stdout
   (component_paths.md section 5.6.2).
4. **Pipeline run** (IA30). The rank calls `runner.run(input_args)` once, inside `with points.model_execution_context():`
   (section 2.4) and `with tracker.counting():`, with the `input_args` of phase=loading (section 4.2).
   Both contexts wrap this call only (component_paths.md section 5.1.3), so path resolution, hook installation, and the
   post-run barrier run outside B's dtype audit (IB30). If every case is in `PathResolution.errors`, `run_phase()` still
   calls `runner.run(input_args)` in version 1 so ranks cannot diverge around collectives. The rank ignores the return
   value `(output, timings)` ([runner.py:122-133](../../../xfuser/runner.py#L122-L133)). `main()` of the xDiT runner
   gives this value only to `save()` ([runner.py:211-212](../../../xfuser/runner.py#L211-L212)), and the rank calls no
   saver (section 2.1.3.6).
5. **After the run.** The capture keeps its state for phase=after_run and phase=replay (section 5.8). The tracker stays
   until the rank ends: section 7 uses `replay_target()`, and the interceptions stay installed (component_paths.md
   section 5.1.4). `run_phase()` returns the capture, the tracker, and the `set[str]` of case identifiers of the
   UNRESOLVABLE_PATH records of item 1. `main()` gives the capture to sections 6 and 7, the `set[str]` of case
   identifiers to section 6, and the tracker to section 7.
6. **Errors.** An exception of items 1-3 ends the rank as section 2.7 says. This is a crash (IA80; component_paths.md
   sections 4.1.6 and 5.1.5). Section 5.5.5 describes an exception that leaves `runner.run()`.

### 5.2 Capture

1. `Capture` of `capture.py` is the observer of the tracker (`CallObserver`, component_paths.md section 5.5). It keeps:
   1. the unseen cases set (RL60): at the start, the cases without a path error, in the order of `cases`;
   2. the call-to-case map (RL60.1): the call identifier and the case identifier of each call for which
      `call_started()` wrote ABOUT_TO_START;
   3. the replay list (RL60.5): the call identifiers of the calls with DUMPED, in the order of their DUMPED records;
   4. the basenames of the data files of each call of the call-to-case map (item 3.2), for `dumped_paths()` (section
      5.8).
2. Only the selected calls reach the capture (component_paths.md sections 5.5.1 and 6.2). The rank writes no record
   for a call that no case selects. Reason: no requirement needs such records. RL60 writes records only for the
   selected calls, and PM40.4 uses only the calls that have records.
3. **`call_started(case_id, call_id, args, kwargs)`** runs its body inside `with points.pause_audit():` (section 2.4,
   so B's IB30 dtype audit does not see harness saves, clones or copies) and does these steps:
   1. It synchronizes the device (RL65.3, section 5.6.2).
   2. RL60.1: it removes the case from the unseen cases set, if the case is in it, and adds the call to the
      call-to-case map. It makes the basenames of the two data files of the call with
      `data_file_name(instance, rank, call_id, content_id)` of
      [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases), with the content
      identifier of the inputs file and of the outputs file ([files.md](files.md)). Then it writes
      `status=ABOUT_TO_START case=<case_id> call=<call_id> files=[[<inputs file>], [<outputs file>]]`, with the form
      of [files.md](files.md) for a call record without warnings.
   3. RL60.2: inside `excluded()` of the writer (section 2.5.4.3), it gets the random-number states from `device.py`
      (section 5.3.1.3) **outside** the call-problem `try ... except` block (so a failure of `device.get_rng_states()`
      reaches item 5.4 and ends the rank via `end_with_exception()`, matching sections 7.3.5 and 7.6.3), then checks
      the basenames (section 5.3.2.1) and saves the inputs with `save_inputs()` (section 5.3). It catches every
      `Exception` of `check_basename_length()` and `save_inputs()` as a problem of the call (section 5.5.2), formats
      the problem as `(reason: str, traceback_text: str | None)` inside the `except` clause, and never stores the
      `Exception` object itself (so `e.__traceback__` cannot keep cloned device storages or input frames alive across
      RL60.3). The rank writes the UNSUPPORTED record of the problem when the call returns (RL60).
   4. It returns a token with the case identifier, the call identifier, the basenames, the formatted step-2 problem
      `(reason, traceback_text)` or `None`, and the list of the warnings of the call (FD30.6).
4. **`call_ended(token, result, exception)`** runs its body inside `with points.pause_audit():` (section 2.4; User's
   decision) and does these steps:
   1. If the call returned (`exception` is `None`), it synchronizes the device (RL60.3, RL65.1, section 5.6.3). An
      exception of this synchronization becomes the exception of the call.
   2. If the call raised, or the synchronization of item 4.1 raised, it writes CALL_EXCEPTION (section 5.5.3) and
      then synchronizes the device (RL65.2, section 5.6.4). It does not do RL60.4 and RL60.5. If the call
      raised, `call_ended()` returns, and the exception of the call goes on to the caller (component_paths.md
      sections 5.2.4, 5.3.4 and 5.4.3). If the synchronization of item 4.1 raised, `call_ended()`
      raises that exception, and the interception raises it to the caller (component_paths.md section 5.5.5).
   3. Otherwise, if item 3.3 found a problem, it writes `status=UNSUPPORTED case=<case_id> call=<call_id>
      reason=<problem>`, with `traceback=` as section 5.5.2 says, and does not save the outputs (RL60).
   4. Otherwise, RL60.4: inside `excluded()`, it saves the outputs (section 5.4). If the save finds a problem,
      it formats `(reason, traceback_text)` inside the `except` clause (never retaining the `Exception` object) and
      writes UNSUPPORTED with that problem. Otherwise, RL60.5: it writes
      `status=DUMPED case=<case_id> call=<call_id> files=<files>`, with the value of `files=` of the ABOUT_TO_START
      record, and appends the call identifier to the replay list.

   The record of items 4.2-4.4 comes after the `excluded()` blocks of the call, so its `duration_excluded` includes the
   saves of the call. The record carries the warnings of the call, and then the list of the warnings is empty (FD30.6).
   [files.md](files.md) gives the form of the field `warnings=`, also for a call without warnings.
5. **Exceptions inside the capture.** `call_started()` must not raise, and `call_ended()` raises only the exception of
   the synchronization of item 4.1 (component_paths.md sections 5.5.4 and 5.5.5). The capture keeps this contract
   as follows:
   1. An error of a write of the rank log ends the rank (section 2.5.6).
   2. An exception of `check_basename_length()` or `save_inputs()` in item 3.3, or of `save_outputs()` in item 4.4, is
      a problem of the call (section 5.5.2).
   3. An exception of the synchronization of RL65.2 or RL65.3 ends the rank (sections 5.6.2 and 5.6.4).
   4. Each other `Exception` of `call_started()` or `call_ended()` is a defect of the harness, for example a
      `ValueError` of `data_file_name()` in item 3.2 or a failure of `device.get_rng_states()` in item 3.3. The capture
      catches it and calls `end_with_exception(exc, writer)` (section 2.7.2), which ends the rank with exit code 1. The
      exception of item 4.1, which `call_ended()` raises at the end of item 4.2, is not such an exception.
   5. Reason for the end at once: an exception of `call_started()` breaks the contract of the tracker, and code of the
      pipeline can catch an exception of `call_ended()`, so that the call stays open without a sign of the defect. The
      record `exception=` names the defect instead (HL80).

### 5.3 Save of the inputs

`save_inputs(path, args, kwargs, rng_states) -> list[str]` of `data_files.py` saves the inputs of the call (RL60.2).
It returns the warnings of FD30.5 and raises `UnsupportedData(reason)` for a problem of the data (section 5.5.2). A
save that raises returns no warnings, so the warnings that it found are lost. Reason: the call then has no inputs file
to which they apply, and its record gives the problem (section 5.5).

1. **One file and one `torch.save()` call.** The file holds the arguments `args` and `kwargs`, the random-number
   states, and the data pointers of item 6. [files.md](files.md) gives the format and the content identifier.
   1. Reason for one `torch.save()` call: `torch.save()` deduplicates the storages with a map that exists only during
      one call (`id_map`,
      [serialization.py:1234](../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1234-L1234),
      torch 2.13). Thus the storage sharing among the inputs (FD30.1) survives only inside one call.
   2. Reason for the random-number states in the same file: RL60.1 lists them with the inputs, as the data that starts
      the call, and one file for this data is the simplest form.
   3. `device.py` gives the random-number states (section 2.8.3.5): the CPU state and, outside CPU mode, the CUDA
      state of the device of the rank (IA20).
2. **Checks before the save.** Each check that fails makes the call UNSUPPORTED (RL60):
   1. The length of the basenames (FD40). `call_started()` calls `check_basename_length()` of
      [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) for both basenames
      of the call before it calls `save_inputs()`. Reason for the check of the outputs file in RL60.2: the two
      basenames differ only in the content identifier, and the check in RL60.2 avoids a save of the inputs that RL60.4
      could not use.
   2. The types of the inputs (FD30.3), cycle absence, and dataclass field readability: the walk of item 7 checks each
      value against the closed deterministic set of permitted types that [files.md](files.md) lists and rejects cyclic
      container references and uninitialized dataclass fields (`AttributeError`) with `UnsupportedData` (User's
      decision).
   3. The dtype of each input tensor (item 3).
   4. **Neg bit**: if `t.is_neg()` is true for any input tensor `t`, `save_inputs()` raises
      `UnsupportedData`. Reason: checking `is_neg()` uniformly on all inputs avoids walk-order-dependent UNSUPPORTED
      outcomes in A and prevents silent sign loss when B's `cast_inputs_of_a()` rebuilds tensors via `Tensor.set_()`.
   5. **Storage divisibility**: if an input tensor `t` has one of the dtypes `torch.float16`, `torch.bfloat16`,
      `torch.float32`, `torch.float64`, `torch.int16`, `torch.int32`, `torch.int64`, `torch.complex64` and
      `torch.complex128`, and `t.untyped_storage().nbytes() % t.element_size() != 0`, `save_inputs()` raises
      `UnsupportedData`. Reason: [the probe](_facts/save-nondivisible-storage.md) showed that `torch.save()` writes
      such a tensor without an error through a `TypedStorage`, and `torch.load()` of the file raises `RuntimeError`.
      Rejecting it here gives UNSUPPORTED in RL60 instead of FIDELITY_READ_FAILED or REPLAY_READ_FAILED in RL100. The
      check skips the other permitted dtypes: `torch.uint16`, `torch.uint32` and `torch.uint64` save through an
      `UntypedStorage` and load correctly, and a dtype with the element size 1 cannot fail the check.
3. **Permitted dtypes** (RL60). An input tensor must have one of these dtypes: `torch.bool`, `torch.uint8`,
   `torch.int8`, `torch.int16`, `torch.int32`, `torch.int64`, `torch.uint16`, `torch.uint32`, `torch.uint64`,
   `torch.float16`, `torch.bfloat16`, `torch.float32`, `torch.float64`, `torch.complex64` and `torch.complex128`
   (User's decision: `torch.complex32` is excluded because IB18 defines no complex promotion target). Each other dtype
   makes the call UNSUPPORTED, for example the `float8` dtypes, `torch.float8_e8m0fnu`, `torch.float4_e2m1fn_x2`,
   `torch.complex32`, the quantized dtypes (`torch.qint8`, `torch.quint8`, `torch.qint32`, `torch.quint4x2`,
   `torch.quint2x4`), the `bits` dtypes, and `torch.int1`-`torch.int7` and `torch.uint1`-`torch.uint7`.
   1. Reasons for a list of the permitted dtypes, and not of the forbidden ones. RL60 makes a quantized tensor
      UNSUPPORTED, because B cannot de-quantize it without special knowledge, for example the scale of `float8` data.
      The dtypes outside the list are such dtypes, or dtypes for which the harness does not define how B uses the
      data, for example `torch.complex32`, the `bits` dtypes and the integer dtypes of less than 8 bits. With a list of
      the permitted dtypes, a new dtype of torch stays UNSUPPORTED until the harness defines how B treats it. A check
      of the kind of the dtype is not enough: a probe with torch 2.13 showed that `is_floating_point` is true for the
      `float8` dtypes, for `torch.float8_e8m0fnu` and for `torch.float4_e2m1fn_x2`.
   2. The rule applies to the inputs only. Reason: RL60 rejects a quantized dtype because B cannot use the data as
      its input. The outputs go to the comparisons of TM10 and TM30 ([checks.md](checks.md)). Section 5.4.1 rejects
      the quantized and sub-byte integer dtypes through `is_supported_tensor()`, and `float4_e2m1fn_x2`/`bits*` in
      `save_outputs()`, because the harness cannot save or compare them.
   3. MX data that is packed into `torch.uint8` has a permitted dtype, so the check does not find it
      ([future_work/index.md](future_work/index.md), section 2.14).
4. **Storages that overlap** (FD30.5).
   1. The check uses the distinct storages of the input tensors of the run, as `torch.save()` counts them: by the
      storage behind the Python object (`storage._cdata`,
      [serialization.py:1234](../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1234-L1234)),
      not by the Python object, because `Tensor.untyped_storage()` returns a new Python object at each call.
   2. For each device, the check sorts the byte ranges `[data_ptr, data_ptr + nbytes)` of these storages by their
      start addresses, and skips the storages of 0 bytes. It goes through the ranges in this order and keeps the
      largest end so far. A range that starts below that end joins the current group, and another range starts a new
      group. A comparison of neighbors only is not enough: for the ranges [0, 100), [10, 20) and [30, 40), it misses
      the overlap of [0, 100) and [30, 40).
   3. For each group of two or more storages, `save_inputs()` adds one warning that names the inputs on these
      storages. The save keeps these storages as separate storages, so they do not share memory in the replay
      (FD30.5).
   4. The check runs before item 5, on the storages of the run, so it also finds the overlap of the storages that
      item 5 clones.
5. **Views of one storage with different dtypes** (FD30.5).
   1. `torch.save()` raises `RuntimeError` "Cannot save multiple tensors or storages that view the same data as
      different types" for them
      ([serialization.py:1224-1232](../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1224-L1232),
      torch 2.13). Its check keys the storages by the data pointer of the storage and skips the data pointer 0 and the
      device `meta`, so it also raises for different storages that start at the same address.
   2. `save_inputs()` groups the input tensors in the same way. In a group with several dtypes, the dtype with the
      largest total distinct-storage `nbytes` (breaking ties by first appearance in walk order) keeps its storages so a
      0-byte slice never forces cloning a large storage. For each other dtype, it clones each distinct storage once,
      keyed by `(dtype, storage._cdata)` (`UntypedStorage.clone()`, which keeps the device,
      [storage.py:253-255](../../../../../venv/lib/python3.12/site-packages/torch/storage.py#L253-L255)), and makes new
      tensors on the clone: `torch.empty(0, dtype=t.dtype, device=t.device).set_(clone, t.storage_offset(), t.size(),
      t.stride())`. Thus the tensors of one dtype keep their storage sharing and storage sizes (FD30.1). The tensor
      that `set_()` makes has no conj bit and has the type `torch.Tensor`, while `torch.save()` keeps these properties
      of a tensor that it saves without a clone. Thus `save_inputs()` handles them for each tensor `t` that gets a
      clone (`requires_grad` on plain `torch.Tensor` and `t.__dict__` are ignored):
      1. If `t.is_conj()`, the new tensor is `.conj()` of the tensor that `set_()` makes. `.conj()` sets the conj bit
         and does not change the data, so the new tensor has the values of `t`.
      2. If `type(t)` is `torch.nn.Parameter`, the new tensor is `torch.nn.Parameter(new, requires_grad=t.requires_grad)`,
         where `new` is the tensor of section 5.3.5.2.1 or the tensor that `set_()` makes. A probe with torch 2.13 on the
         CPU made such a parameter inside `torch.inference_mode()`.
   3. The new tensors replace these tensors in a copy of the input structure that only the save uses. The inputs of
      the call stay unchanged, because the component runs on them in RL60.3. The rebuild memoizes **both** containers
      and tensors by `id()` (FD30.1) and uses exact per-container reconstruction rules for the closed set of permitted
      containers (`tuple`, `list`, `NamedTuple` via `type(obj)(*items)`, `dict`, `OrderedDict`, `defaultdict` preserving
      `default_factory`, and non-mapping dataclasses via `cls(**field_values)`).
   4. `save_inputs()` adds a warning that names both the inputs of the kept dtype and the inputs of each dtype that got
      a clone, so the user sees which inputs lost memory sharing with one another.
   5. If a clone fails, for example for lack of device memory, the call is UNSUPPORTED (section 5.5.1).
   6. A probe with torch 2.13 on the CPU, inside `torch.inference_mode()`, with two `torch.bfloat16` views and one
      `torch.int16` view of one storage, showed the save without an error, and after the read the `torch.bfloat16`
      views on one shared storage and the `torch.int16` view on its own storage, with equal values.
6. **Data pointers** (FD30.4). The file holds the data pointer of each input tensor of the run, taken before the
   clones of item 5, with the name of the input (item 7). The alignment check of section 7 compares them with the data
   pointers after the read.
7. **Walk and names.** One walk over `args` and `kwargs` checks the types of FD30.3 and finds the tensors for items
   2-6. It keeps one object for an object that the inputs contain several times, with a memo keyed by `id()` (FD30.1),
   and tracks active ancestor container `id()`s on the current recursion path to reject cyclic containers with
   `UnsupportedData`. To keep walk order identical across `torch.save()` and `torch.load()` (section
   7.5), [files.md](files.md) defines a closed set of deterministic-order permitted input containers (excluding
   `set`/`frozenset` containing tensors and arbitrary unknown container subclasses, and rejecting `BaseOutput` or
   non-`str` mapping keys if order or naming is not deterministic). It names each value with the syntax of the output
   names of TM40 ([test_definition.md](test_definition.md), section 5.2), relative to the arguments: for example
   `args[0]`, `kwargs["hidden_states"]` or `kwargs["x"][1].hidden` (where `.hidden` is a field of a non-mapping
   dataclass). A reason or a warning names the inputs with these names. Reason: the warnings reach the user through
   PM90, and one syntax for the inputs and the outputs is easier to read.
8. **Write.** `save_inputs()` opens the file with the mode `"xb"` and gives the file object to `torch.save()`. If the
   write raises after `open(path, "xb")` succeeded (never on `FileExistsError`), `save_inputs()` unlinks `path`
   (ignoring `OSError`) so a failed write leaves no truncated file behind.
   1. Reason for `"xb"`: a call identifier is unique in a run (CP100), and a fresh run deletes the configuration
      directory before it starts A (PI60.2.3). Thus an existing file comes from a defect of the harness or from a
      parallel session (FD10), and an overwrite would mix the data of two runs without a sign.
   2. An existing file, a full disk, or another error of the open or of the write makes the call UNSUPPORTED with the
      reason (section 5.5.2).

### 5.4 Save of the outputs

`save_outputs(path, result)` of `data_files.py` saves the return value of the call (RL60.4):

1. It walks the return value with the walk of TM40 ([test_definition.md](test_definition.md), section 5.2), including
   active-ancestor cycle detection and dataclass `AttributeError` handling. A mapping with a key that
   is not a `str`, a cyclic container, an uninitialized dataclass field, or a value that is not a leaf, a `tuple`, a
   `list`, a mapping or a dataclass instance raises `UnsupportedData` with a reason that names the output, so the call
   is UNSUPPORTED (TM40, RL60). An output tensor `t` for which `is_supported_tensor(t)` is false, or whose dtype is
   `torch.float4_e2m1fn_x2` or a `bits` dtype (`torch.bits8`, `torch.bits16`, `torch.bits1x8`, `torch.bits2x4`,
   `torch.bits4x2`), also raises `UnsupportedData` before opening the file. `is_supported_tensor(t)`
   of `data_files.py` is true only when `type(t) in (torch.Tensor, torch.nn.Parameter)`, `t.layout == torch.strided`,
   `not t.is_nested`, `t.device.type in ("cpu", "cuda")`, `not t.is_quantized`, and `t.dtype` is not one of the
   sub-byte integer dtypes `torch.int1`-`torch.int7` and `torch.uint1`-`torch.uint7`. This is the
   tensor definition of FD30.3 with `not t.is_quantized` and the sub-byte integer exclusion, shared by `save_inputs()`,
   `save_outputs()`, and `compare_outputs()` (sections 5.3 and 7.7; [files.md](files.md)).
   1. Reason for the layout, nested and device checks: the comparisons of the outputs cannot use a tensor that fails
      them. [The probe](_facts/non-strided-tensors-compare.md) saved and read sparse, nested and `meta` tensors with
      `torch.save()` and `torch.load()` without an error, but the byte view of section 7.7 raised `RuntimeError` for the
      sparse and nested tensors, and `torch.equal()` raised for all of them. The rank thus cannot process the data of
      the call correctly, which makes the call UNSUPPORTED (RL60).
   2. Reason for the exact-type rule (`type(t) in (torch.Tensor, torch.nn.Parameter)`): although the walk of TM40 treats
      every `isinstance(..., torch.Tensor)` as a leaf ([test_definition.md](test_definition.md), section 5.2.2),
      [the probes](_facts/tensor-subclass-compare.md) showed that `DTensor`, `FakeTensor` and `__torch_dispatch__`
      wrapper subclasses pass the layout, nested, device and quantized checks yet raise in `.view(torch.uint8)` or
      `torch.equal()` (including comparing a `DTensor` with a plain `torch.Tensor`, and unpickling a `DTensor` without
      an initialized process group), and plain `torch.Tensor` subclasses lose extra Python attributes in the byte view.
      Applying the exact-type rule of FD30.3 also to outputs makes other subclasses UNSUPPORTED (RL60).
      `torch.nn.Parameter` is permitted: its byte view is a plain `torch.Tensor` and compares with `torch.equal()`.
   3. Reason for `not t.is_quantized` (for example `torch.qint8` or `torch.quint4x2`): the byte view of section 7.7
      cannot compare quantized tensors. [The probe](_facts/quantized-byte-view-crash.md) showed that the `torch.uint8`
      view of a `torch.qint8` tensor keeps the quantized dispatch key, and that `clone()` and `torch.equal()` of this
      view end the process with a segmentation fault, without a Python exception. For a non-contiguous `torch.quint4x2`
      or `torch.quint2x4` tensor, `torch.save()` works, but the byte view raises `NotImplementedError` ([the
      probe](_facts/dtypes-save-and-byte-view.md)). Also, the integer values of a quantized tensor do not include its
      quantization parameters, for example the scale. RL60 names a tensor with a quantized dtype as an example of data
      that the rank cannot process, and no part of the harness supports quantized tensors (the list of permitted dtypes
      in section 5.3.3 also rejects them for inputs), so `is_supported_tensor()` includes `not t.is_quantized` directly.
      [A search](_facts/xfuser-no-quantized-dtypes.md) of `xfuser/` at commit `cfaab4d` finds no tensor with a quantized
      dtype of torch, so the rule costs no coverage.
   4. Reason for excluding sub-byte integers (`int1`-`int7`, `uint1`-`uint7`) in `is_supported_tensor()` and
      `float4_e2m1fn_x2` / `bits*` in `save_outputs()`: [the probes](_facts/dtypes-save-and-byte-view.md) showed that
      `torch.save()` raises `KeyError` and non-contiguous `.contiguous()` raises `NotImplementedError` for the 14
      sub-byte integer dtypes, and [`.to(torch.float64)`](_facts/save-compare-type-pitfalls.md) (needed by TM30) raises
      `NotImplementedError` for `float4_e2m1fn_x2` and all `bits*` dtypes. Rejecting them before `open(path, "xb")`
      avoids partial files, tracebacks, and crashes in standalone `compare_outputs()` or pytest.
2. **Compaction and write.** Before calling `torch.save()`, `save_outputs()` detaches and moves each output tensor to a
   plain CPU `torch.Tensor` (dropping `torch.nn.Parameter` without allocating extra GPU memory) and clones it on CPU
   whenever its underlying storage is oversized (`storage.nbytes() > t.numel() * t.element_size()`),
   [non-divisible](_facts/save-nondivisible-storage.md) (`storage.nbytes() % t.element_size() != 0`), or shares
   `data_ptr()` with another output tensor of a different dtype (FD30.2 needs only dtype, sizes, and values, not output
   storage sharing). One `torch.save()` call then writes one file opened with `"xb"` (section 5.3.8.1). If the write
   raises after `open(path, "xb")` succeeded (never on `FileExistsError`), `save_outputs()` unlinks `path` (ignoring
   `OSError`) so failed writes do not leave truncated files or cascade `ENOSPC` on later calls. [files.md](files.md)
   gives the format and the content identifier.
3. An exception of the save makes the call UNSUPPORTED with the reason (section 5.5.2).
4. The replay of the inputs of A in B saves its outputs with the same function (RL100.4, section 7.2.4). There,
   each exception of the function, also `UnsupportedData`, gives REPLAY_WRITE_FAILED (section 7.3).

### 5.5 UNSUPPORTED and CALL_EXCEPTION

1. **Conditions of UNSUPPORTED** (RL60, HLS17 row 3).

   | RL60 step | Condition | Section |
   |---|---|---|
   | 2 | A basename of the data files of the call is longer than 255 bytes (FD40). | 5.3.2.1 |
   | 2 | An input has a type that FD30.3 does not permit, a cyclic container, or an uninitialized dataclass field. | 5.3.2.2, 5.3.7 |
   | 2 | An input tensor has a dtype that is not permitted. | 5.3.3 |
   | 2 | An input tensor has the neg bit (`t.is_neg()`). | 5.3.2.4 |
   | 2 | An input tensor of a dtype of section 5.3.2.5 has a storage size that is not divisible by `element_size()`. | 5.3.2.5 |
   | 2 | A clone for the views with different dtypes fails. | 5.3.5.5 |
   | 2 | The open or the write of the inputs file fails, also for an existing file. | 5.3.8.2 |
   | 4 | The walk of TM40 rejects an output (non-`str` mapping key, unsupported value, cyclic container, or uninitialized dataclass field). | 5.4.1 |
   | 4 | An output tensor fails `is_supported_tensor()` or has dtype `torch.float4_e2m1fn_x2` or a `bits` dtype. | 5.4.1 |
   | 4 | The open or the write of the outputs file fails. | 5.4.2, 5.4.3 |

   The rank writes `status=UNSUPPORTED case=<case_id> call=<call_id> reason=<reason>` when the call returns, also for
   a problem of step 2 (RL60). The reason names the problem, and the input or the output if there is one (section
   5.3.7). For an exception that is not a problem of the data, the record also has `traceback=` (item 2). If the call
   raises, CALL_EXCEPTION replaces this record (item 3).
2. **Exceptions of the saves.** `save_inputs()` and `save_outputs()` raise `UnsupportedData` for the problems of the
   data, and `check_basename_length()` raises `ValueError` for a basename that is too long (section 5.3.2.1). The
   capture catches this `ValueError` around the call of `check_basename_length()` only, and the reason is its
   message. `capture.py` turns every other `Exception` of a save into the reason of UNSUPPORTED, also an exception
   that is not `UnsupportedData`, for example an `OSError` or an out-of-memory error. The reason then has the type and
   the message of the exception, and the record also has the field `traceback=` with the formatted traceback of the
   exception, as CALL_EXCEPTION has (item 3). Reasons: HLS17 row 3 covers each call whose data the rank cannot dump,
   and `call_started()` must not raise (component_paths.md section 5.5.4). An exception that is not a problem of the
   data can come from a defect of the harness or from the environment, and the traceback helps to find it (HL80).
3. **CALL_EXCEPTION** (RL60, RL65.1). The record is `status=CALL_EXCEPTION case=<case_id> call=<call_id>
   reason=<type>: <message> traceback=<text>`, with the type and the message of the exception, as in the record
   `exception=` (section 2.6.2). If step 2 found a problem, the reason also names it, and the record replaces
   UNSUPPORTED (RL60). The field `traceback=` has the formatted traceback of the exception. Reason for a separate
   field: the traceback helps to debug the call (HL80), and the reason goes into the message of PM70, where a long
   traceback would make the message hard to read.
4. **Nested calls.** If an exception passes through several open calls of selected cases, each of them gets its own
   `call_ended()` (component_paths.md section 5.5.7), and thus its own CALL_EXCEPTION record and its own
   synchronization of RL65.2 (RL60).
5. **An exception that the pipeline does not handle.** After the record, the exception goes on to the caller, so the
   pipeline handles it as it does without the harness (RL60). If the pipeline does not handle it, the exception
   leaves `runner.run()` and ends the rank through section 2.7.2: the record `exception=`, exit code 1, a crash
   (IA80). The call keeps CALL_EXCEPTION, which is settled (HLS16), so TD120.2.2 appends nothing to it (section
   2.7.5).

### 5.6 Synchronizations of the device (RL65)

1. Each synchronization of this section synchronizes the device through `device.py` (section 2.8.3.4),
   not only the current stream. The rationale of RL65 gives the reason: the work of other streams. In CPU mode, the
   synchronizations do nothing (section 2.8.3). Version-1 limitation (RL65): device synchronization also waits for
   communication kernels (so mismatched point-to-point communication order around a call can hang until a deadline),
   and does not wait for out-of-stream peer copies such as SDMA transport.
2. **Before RL60.1** (RL65.3). `call_started()` synchronizes before it writes ABOUT_TO_START. The synchronization
   waits for the work that the pipeline queued before the call, so the inputs are ready for the save. If it raises,
   the capture adds the note `before the call <call_id> of the case <case_id> (RL65.3)` to the exception with
   `add_note()`, and calls `end_with_exception(exc, writer)` (section 2.7.2), which ends the rank with exit code 1. The
   call has no record, so the launcher does not give it CRASHED (TD120.2.2). It gives CRASHED to the open calls, for
   example to the outer call of a nested component, whose work can be the cause.
   1. Reason for the note: the record `exception=` cannot name the call with `case=` and `call=`, because HLS30
      permits `case=` and `call=` together only with `status=`. The formatted traceback in `traceback=` shows the notes of the
      exception; `<message>` does not.
3. **After a return** (RL65.1). `call_ended()` synchronizes before the save of the outputs. An exception of this
   synchronization is the exception of the call: CALL_EXCEPTION, and the interception raises it to the caller
   (section 5.2.4.2).
4. **After CALL_EXCEPTION** (RL65.2). `call_ended()` synchronizes after the record. If the synchronization raises,
   the rank calls `end_with_exception(exc, writer)`. Reasons for the end at once with `os._exit()` (section 2.7.1):
   code of the pipeline can catch an exception, so an exception does not surely end the rank, and the normal exit path
   can use the broken device again.
5. The deadline `run` applies to a synchronization that hangs. The synchronization of RL65.1 runs while the call is
   open, so the deadline `call` (TD100.3) also applies to it, and the launcher gives HANGED to the open call
   (TD120.2.2).

### 5.7 `duration_excluded` (RL70)

1. Only the saves run inside `excluded()` (section 2.5.4.3): the checks, the clones and the write of section 5.3, with
   the random-number states, and the walk and the write of section 5.4. Besides the synchronizations of section 5.6,
   all torch calls of the capture run inside these blocks.
2. These steps run outside `excluded()`:
   1. the records;
   2. the path checks, the installation of the interceptions and the interception records of section 5.1, which take
      little time compared to the pipeline;
   3. the synchronizations of section 5.6, because they wait for the device work of the pipeline (RL65, rationale).
3. Effects:
   1. The counter grows only when a block ends (section 2.5.4.3). Thus the deadline `run` still applies to a rank
      that hangs inside a block.
   2. ABOUT_TO_START comes before the save of the inputs (RL60), so the launcher sees the duration of this save only
      in the next record of the rank. Until then, it counts the save toward the deadline `run`. A long save near the
      end of this deadline can thus give HANGED. RL70 accepts such imprecise timing of the dumps in progress as a
      limitation of version 1.

### 5.8 State after the run

1. After `runner.run()` returns, the capture gives phase=after_run and phase=replay:
   1. the unseen cases set, in the order of `cases` (RL80);
   2. the call-to-case map (RL60.1);
   3. the replay list (RL60.5, RL80);
   4. `dumped_paths(call_id) -> tuple[str, ...]`: a flat tuple of the absolute path strings of the files in the field
      `files=` of the DUMPED record of the call, that is `config_dir` (section 2.2.3) joined with each basename.
      `dumped_call_settled()` gets them (section 2.4).
2. No DUMPED call settles in phase=run (HLS17 rows 5 and 20), so the rank does not call `dumped_call_settled()` in
   this phase.
3. Failed writes unlink newly created partial files (sections 5.3.8 and 5.4.2). Any remaining files of a call without
   DUMPED (for example an inputs file whose call later raised CALL_EXCEPTION or failed RL60.4) stay until a fresh run
   deletes the configuration directory (PI60.2.3). RL120 and TD150 delete only the files of the DUMPED calls of B.

## 6. phase=after_run

After `run_phase()` returns, `main()` waits in `torch.distributed.barrier()` on the default process group for all ranks
of the instance (RL80). The rank is still in phase=run, so the deadline `run` applies while it waits (subject to the
10-minute default NCCL process-group timeout ceiling of section 6.5.3). Then the rank writes
`phase=after_run` with `start_phase("after_run")` (RL20). The deadline is `after_run` (TD100.1, TD100.2). The records
of this phase have no `duration_excluded` (section 2.5.4.2). Both the barrier and `after_run_phase()` run outside
`model_execution_context()`, so B's dtype audit (IB30) does not see their collectives or tensors.
Then `after_run_phase()` of `harness/after_run.py` does the steps of section 6.1. After `after_run_phase()` returns,
`main()` waits in `torch.distributed.barrier()` on the default process group before writing `phase=replay` (RL80, RL90), so all ranks complete section 6.1 under the deadline `after_run` before any rank enters phase=replay
or opens `PRE_FIDELITY`.

Reason for the pre-`after_run` barrier: ranks can end `runner.run()` at different times. For example, with sequence
parallelism and one data parallel group, only the last rank of the group decodes the video
([pipeline_cogvideox.py:334-343](../../../xfuser/model_executor/pipelines/pipeline_cogvideox.py#L334-L343),
[parallel_state.py:188-195](../../../xfuser/core/distributed/parallel_state.py#L188-L195)), and `run()` ends without a
collective. `run()` gives its output to `_gather_dp_outputs()`
([base_model.py:1494](../../../xfuser/model_executor/models/runner_models/base_model.py#L1494-L1494)), which returns
it without a collective when `data_parallel_degree` is 1 and `_wrapper_parallelizes_vae()` is false
([base_model.py:1919-1920](../../../xfuser/model_executor/models/runner_models/base_model.py#L1919-L1920)).
Without the barrier, a rank that ends early waits for the other ranks in the gather of section 6.1.3 under the deadline
`after_run`, while the other ranks still run the pipeline under the deadline `run`. A slow decode could then end the
instance as a hang, and the reason of HANGED would name the deadline `after_run` of a rank that did nothing wrong.

### 6.1 Steps of the phase

`after_run_phase()` gets the capture with its state after the run (section 5.8), the `set[str]` of case identifiers of
the UNRESOLVABLE_PATH records (section 5.1.5), the object of the extension points (section 2.4), the writer of the rank
log (section 2.5), the rank number `int(LOCAL_RANK)`, and W (section 2.6.1.2). It does these steps in this order:

1. **NOT_REACHED** (RL80, IA30, HLS17 row 19). For each case of the unseen cases set (section 5.8.1.1), in the order
   of `cases`, the rank writes `status=NOT_REACHED case=<case_id>`. A case with UNRESOLVABLE_PATH is not in this set
   (section 5.1.1), so it gets no NOT_REACHED (RL60).
2. **What the rank shares.** `replay_items` is the replay list (section 5.8.1.3) as a list of `(call_id, case_id)`
   tuples, with the case identifier from the call-to-case map (RL60.1, RL80). `local_shared, local_state =
   points.after_run_shared(rank)` (section 2.4): `(None, None)` in A, and in B the DUMPED/CASE_CALLS_MISMATCH data of
   section 6.4.1.
3. **Gather** (RL80). The rank calls `torch.distributed.all_gather_object(gathered, (replay_items, local_shared))` once,
   with the default process group (whose rank numbers and world size W were verified in section 4.3). `gathered` is a
   list of W items `None`. After the call, `gathered[i]` is the pair of rank i.
   1. Reason for one pair: RL80 requires one `all_gather_object()` call, also in B.
   2. Reason for the default process group: the contract of the runner initializes it, and it holds all ranks of the
      instance (section 2.2.6.1.3). xDiT also makes other groups (section 2.8.2.3), but a fake runner has only the
      default group.
   3. `all_gather_object()`
      ([distributed_c10d.py:3439](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L3439-L3439),
      torch 2.13) chooses the tensor device with `_get_object_coll_device(group)`
      ([distributed_c10d.py:3500-3501](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L3500-L3501),
      [distributed_c10d.py:865-928](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L865-L928))
      and packs each object into a `uint8` payload tensor and an `int64` size tensor with pickle in
      `_object_to_tensor()`
      ([distributed_c10d.py:3402-3421](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L3402-L3421)),
      moving both tensors to that device
      ([distributed_c10d.py:3410](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L3410-L3410),
      [distributed_c10d.py:3420](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L3420-L3420)).
      For a single-backend NCCL group, `_get_object_coll_device()` returns `"cuda"`
      ([distributed_c10d.py:913-915](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L913-L915)),
      so the tensors go to `torch.cuda.current_device()`, which the runner sets by the end of `initialize()`
      (section 2.2.6.1.3; the xDiT runner sets it at
      [parallel_state.py:271](../../../xfuser/core/distributed/parallel_state.py#L271-L271)). For `gloo` (or when `cpu`
      is among multiple backends,
      [distributed_c10d.py:921-925](../../../../../venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L921-L925)),
      it returns `"cpu"`, so the tensors stay on the CPU (section 2.8.2.2). A probe with torch 2.13, `gloo` and 2 ranks
      on the CPU, inside `torch.inference_mode()`, gathered lists of tuples of `str`, and the tuples stayed tuples.
4. **Comparison.** `comparison = compare_replay_lists([pair[0] for pair in gathered])` (section 6.2).
5. **CASE_CALLS_MISMATCH.** For each `mark` of `comparison.marks[rank]`, in order, the rank writes the record of
   section 6.3 and then calls `dumped_call_settled(mark.call_id, capture.dumped_paths(mark.call_id))` (sections 2.4 and
   5.8).
6. **Lists of A.** The rank calls `lists = points.lists_of_a(comparison.final, [pair[1] for pair in gathered],
   local_state, recorded_calls, case_level_cases)` (section 2.4):
   1. `recorded_calls` is the set of the keys of the call-to-case map (section 5.8.1.2);
   2. `case_level_cases` is the set of the case identifiers of the UNRESOLVABLE_PATH and NOT_REACHED records of the
      rank (section 6.4.3.2).

   In A, `lists` is `ListsOfA([], {}, [])`. Section 6.4.2 gives the result in B.
7. **CALL_A_NOT_FOUND** (RL80, HLS17 row 26). For each `(call_id, case_id)` of `lists.not_found`, in its order, the
   rank writes `status=CALL_A_NOT_FOUND case=<case_id> call=<call_id>`. These are the last records of the phase
   (RL80). These calls have no DUMPED in B, so the rank calls no `dumped_call_settled()` for them.
8. **Result.** `after_run_phase()` returns the 3-tuple `(comparison.final, lists.calls, lists.not_appropriate)`, and
   `main()` waits in the end-of-`after_run` barrier before writing `phase=replay` and giving the tuple to section 7.
   `lists.not_found` was already consumed in item 7, so it is not passed to section 7. Section 7.1 runs the fidelity
   checks over `comparison.final` (RL90, RL100), replays the inputs of A over `lists.calls`, and writes
   CALL_A_NOT_APPROPRIATE for the keys of `lists.not_appropriate`, not for the calls that are missing in `lists.calls`.
   Thus A, with the empty `ListsOfA` of item 6 (`[]` and `{}`), replays no inputs of A and writes no
   CALL_A_NOT_APPROPRIATE, without a check of the instance (section 2.4.1).
9. **Warnings.** None of the records of this phase carry warnings:
   1. `NOT_REACHED` is a case-level status, so it has no `warnings=` field (FD30.6 defines `warnings=` only on
      call-level status records).
   2. `CASE_CALLS_MISMATCH` carries no warnings because the call's warning list was emptied after its `DUMPED` record
      (section 5.2.4, FD30.6) and this phase adds no warning.
   3. `CALL_A_NOT_FOUND` carries no warnings because the call never ran in B and thus collected no warnings.

   For `CASE_CALLS_MISMATCH` and `CALL_A_NOT_FOUND`, [files.md](files.md) gives the form of the field `warnings=` for a
   call record without warnings.
10. **Errors.** An exception of these steps ends the rank as a crash (sections 2.4.2 and 2.7.2, IA80), for example an
    exception of the gather, of the read of section 6.4.1 or of `dumped_call_settled()`. A rank that hangs, for
    example in the gather or in the end-of-`after_run` barrier, misses the deadline `after_run`, and the instance ends
    as a hang (TD120.2). Because the end-of-`after_run` barrier prevents any rank from entering phase=replay before all
    ranks finish section 6.1, no rank opens `PRE_FIDELITY` while another rank is still in phase=after_run: a call can
    be open only from phase=run in the case of section 8.4.2 (a non-`Exception` `BaseException` caught by the
    pipeline). Thus the launcher gives CRASHED or HANGED only to such a call (TD120.2.2), and FAILED_TO_START to the
    cases of TD120.2.3, for example a case with a DUMPED call without CASE_CALLS_MISMATCH, or an unseen case without a
    record when the rank ends before its NOT_REACHED record.

### 6.2 Comparison of the replay lists

`compare_replay_lists(lists: list[list[tuple[str, str]]]) -> Comparison` of `harness/replay_lists.py` is a pure
function: it uses only its argument, and it uses no torch, no rank log and no process group.

1. **Input.** `lists` must have at least one rank (`len(lists) >= 1`; reason: `N >= 1` per HL120, and guarding empty
   `lists` prevents vacuous-truth bugs in `all(...)`) and each `lists[i]` must contain no duplicate `call_id`;
   violating either rule raises `ValueError`. `lists[i]` is the list of the `(call_id, case_id)` items of rank i, in
   the order of its replay list.
2. **Output.** `Comparison` and `Mark` are dataclasses of `harness/replay_lists.py`. `Comparison(final, marks)` has:
   1. `final: list[str]`: the final replay list ([index.md](index.md), section 3.4.2.1), as call identifiers in the
      order in which the steps of item 3 add them. On each rank, the case of a call of `final` comes from the
      call-to-case map of the rank (section 5.8.1.2).
   2. `marks: list[list[Mark]]`: for each rank i, the CASE_CALLS_MISMATCH marks of the calls of `lists[i]`, in the
      order in which rank i writes them (section 6.3). `Mark` has the fields `call_id: str`, `case_id: str`, and
      `reason: str | None`.
3. **Steps** (RL80). The function runs the steps of RL80 on the lists of all ranks. At the start of each step, the
   current call of rank i is the first item of `lists[i]` that is not in `final` and has no mark (if no such item
   exists, rank i has no current call). If no rank has a current call, the steps end and the function returns.
   Otherwise:
   1. If each rank has a current call and all current calls have the same call identifier, the function appends this
      call identifier to `final`.
   2. Otherwise, for each rank i, the function marks the current call of rank i, if it exists, with the reason of
      item 4. Then it marks, without a reason, each other item of `lists[i]` that is not in `final`, has no mark, and
      has the case identifier of the current call of some rank, in the order of `lists[i]`.

   Item 3.1 compares only the call identifiers (RL80). The case identifiers select the items that item 3.2 marks. When
   every list in `lists` is empty, the loop ends immediately before item 3.1 and returns
   `Comparison([], [[] for _ in lists])`.
4. **Reason.** `RL80: the current calls of the ranks differ: rank 0: <call_id>; rank 1: no current call; ...`, with
   one part for each rank, in the order of the ranks (RL80). All marks with a reason in one step have the same text. A
   call identifier contains no space and no `;` (CP30, CP100), so the separators and the text `no current call` cannot
   be part of a call identifier.
5. **Properties.** The implementation and its tests rely on them:
   1. Each rank gets the same `final` and the same `marks`, because the function uses only the gathered lists (RL80).
   2. Each item of each list ends either in `final` or with exactly one mark. A call identifier occurs at most once
      in a list (CP100), so `final` gets no call identifier twice.
   3. Each step appends a call to `final` or marks at least one item, so the function ends after at most as many
      steps as the lists have items in total.
   4. A step of item 3.2 marks, on all ranks, each item of the cases of its current calls that is not in `final`.
      Thus the current calls of a later step belong to other cases, and each case takes part in at most one step of
      item 3.2.
   5. Because item 3.2 marks a rank's non-current items of the step's cases in the order of `lists[i]`, an
      implementation that indexes each rank's items by case identifier must emit those items in ascending index order
      within `lists[i]` (for example, by merging or sorting the index lists of the step's cases for that rank), not
      case by case: walking a per-case index case by case emits marks grouped by case when multiple cases interleave
      in `lists[i]`. With one advancing position per list and a per-rank case index, each case enters at most one
      mismatch step and each item is marked at most once, so total work (including inspecting all W ranks and
      constructing the `reason` string in each mismatch step) is bounded by `O(W * (C + 1) + M * (1 + log W))` when
      merging per-case index lists, or `O(W * (C + 1) + M * (1 + log M))` when sorting them, where W is the number of
      ranks, M is the total number of items across all lists, and C is the number of distinct cases.
   6. The first mark of a rank has a reason. In a step of item 3.2, a rank without a current call has no item that is
      not in `final` and has no mark, so the step marks no item of that rank. In a step that marks items of a rank,
      the mark of its current call comes first. Thus the first CASE_CALLS_MISMATCH record of a rank names the first
      call of the rank that differed (RL80).
6. **Reason for a pure function.** The comparison has many edge cases, and a pure function lets the tests of the
   harness check them without ranks and without `torch.distributed`. For the same reason, `replay_lists.py` holds
   only pure functions, and the steps with the gather and the records are in `after_run.py`.

### 6.3 CASE_CALLS_MISMATCH records

1. For each mark of `comparison.marks[rank]`, in order, the rank writes
   `status=CASE_CALLS_MISMATCH case=<case_id> call=<call_id>`, adding `reason=<reason>` when `mark.reason is not None`
   and omitting the `reason=` field (not writing `reason=null`) when `mark.reason is None` (RL80, HLS17 row 20). A rank
   writes only the marks of its own calls (RL80).
2. In each step of section 6.2.3.2, the mark of the current call of the rank comes first, with the reason. The other
   marks of the step follow without a reason, in the order of the replay list of the rank.
3. Each marked call has DUMPED, because it is in the replay list (section 5.2.4.4). After each record, the rank calls
   `dumped_call_settled()` (section 6.1.5). In B, this deletes the data files of the call (RL120).
4. CASE_CALLS_MISMATCH settles the call in A and in B (HLS16, HLS17 row 20). The call gets no fidelity check and, in
   B, no replay of the inputs of A. Its case cannot pass.

### 6.4 Variant of B

`InstanceB` of `harness/instance_b.py` does the work of B in RL80 at two extension points (section 2.4).
Reasons for two extension points: RL80 requires one gather, so B needs one place before the gather, for the data that
it shares, and one place after it, for the lists that it computes from the gathered data. A has no data of its own
for these places, so its methods return `(None, None)` and an empty `ListsOfA`.

1. **`after_run_shared(rank) -> tuple[object, object]`.** B reads the rank log of rank `rank` of A with the reader of
   the rank logs of [files.md](files.md). The path of the file is `config_dir` joined with `rank_log_name("A", rank)`
   of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases).
   1. B filters the records with `record.get("status") == "DUMPED"` and validates that `"call"` and `"case"` are `str`
      with no duplicate `call_id`, collecting `(record["call"], record["case"])` pairs in file order as `local_state`
      (so rank `rank`'s log of A is read once and `case_id` stays local instead of going into the gather). It also
      collects the `record["call"]` values of records with `record.get("status") == "CASE_CALLS_MISMATCH"`. The method
      returns `((dumped_call_ids, mismatched_call_ids), dumped_pairs)` as `(shared_value, local_state)`.
   2. This step relies on the rank-log reader of [files.md](files.md) tolerating and skipping a launcher-terminated
      truncated line left if A was killed mid-write after dumping one or more calls (TD115, [processes.md](processes.md)),
      while still raising on missing files, I/O errors, or unexpected corrupt records. If the read fails, the method
      raises, and the rank ends as a crash (section 2.4.2). A and B have the same N (IB10, HL120), and the launcher of
      A creates each rank log of A that a rank of A did not create (RL10). Thus the file of rank `rank` of A exists.
2. **`lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases)`.** B calls two
   pure functions of `replay_lists.py` and returns `ListsOfA(calls, not_appropriate, not_found)`:
   1. `calls_of_a(final_replay_list: list[str], a_rank_calls: list[tuple[list[str], list[str]]]) -> tuple[list[str], dict[str, tuple[list[int], list[int]]]]`,
      with `gathered_shared` as `a_rank_calls`: `a_rank_calls` must have at least one rank (`len(a_rank_calls) >= 1`;
      reason: `N >= 1` per HL120, avoiding vacuous truth in `all(...)`); if empty, the function raises `ValueError`.
      `a_rank_calls[r]` is `(dumped_ids, mismatched_ids)` of rank r of A; the function converts each rank's lists to
      `set`s, so that each membership check takes constant time. The first result is the list of A's calls: the calls of `final_replay_list` that are in
      `dumped_ids` and not in `mismatched_ids` for every rank r of A, in the order of `final_replay_list` (RL80;
      [index.md](index.md), section 3.4.2.2). The second result maps each other call of
      `final_replay_list`, in its order, to `(missing_dumped_ranks, mismatched_ranks)` — the ranks of A without DUMPED
      for the call and the ranks of A with CASE_CALLS_MISMATCH for the call, each in ascending order. Section 7 writes
      CALL_A_NOT_APPROPRIATE for these calls, and its `reason=` names these ranks (RL100, HLS17 row 27).
   2. `calls_not_found(dumped_of_a: list[tuple[str, str]], recorded_calls: set[str], case_level_cases: set[str]) -> list[tuple[str, str]]`,
      with `local_state` as `dumped_of_a` (validating unique `call_id`s with `ValueError`). The result is the items of
      `dumped_of_a` whose call identifier is not in `recorded_calls` and whose case identifier is not in
      `case_level_cases`, in the order of `dumped_of_a`. This checks all DUMPED records of rank `rank` of A regardless
      of whether A later marked a call CASE_CALLS_MISMATCH. The case identifier comes from the DUMPED
      record of A, because the call-to-case map of B has no entry for such a call (RL80).
3. **Inputs of item 2.2.**
   1. A call without a record in the rank log of B is a call identifier that is not a key of the call-to-case map:
      the rank adds each call to the map before it writes its ABOUT_TO_START (section 5.2.3.2), and each other record
      of a call follows ABOUT_TO_START (HLS17). Thus a call that stays open in B (section 8.4.2) has a record and gets
      no CALL_A_NOT_FOUND.
   2. When the rank is in phase=after_run, the case-level statuses in its rank log are UNRESOLVABLE_PATH and
      NOT_REACHED (HLS15.2). The launcher writes FAILED_TO_START and the case-level UNSUPPORTED only after the
      instance ends (TD120; HLS17 rows 21 and 22).
4. The list of A's calls is the same on all ranks of B, because `final_replay_list` and `gathered_shared` are the same
   on all ranks (RL80).
5. Calls that any rank of A marked with CASE_CALLS_MISMATCH are excluded from the list of A's calls, so B does not
   replay potentially divergent cross-rank inputs from A through collectives and risk crashing or hanging subsequent
   healthy cases. When such a call is in B's final replay list, it receives CALL_A_NOT_APPROPRIATE
   after its fidelity check (section 7.1.1.1).
6. `ListsOfA` is a dataclass of `replay_lists.py` with the fields `calls: list[str]`, `not_appropriate: dict[str,
   tuple[list[int], list[int]]]` and `not_found: list[tuple[str, str]]`. `extension_points.py` uses it in the signature
   of `lists_of_a()`, and the rank imports `extension_points.py` before `process_setup()` (section 2.3.3). Thus
   `replay_lists.py` imports no torch.
7. Reason for three pure functions and not one function with the inputs of B: A has no value for the inputs that
   only B has, for example the DUMPED records of A. Each function has one task, so its tests stay small.

### 6.5 Limitations

1. The same final replay list on all ranks does not guarantee that the same code runs in the calls (RL80).
2. A case can get CASE_CALLS_MISMATCH only because, in the same step, another rank has a call of another case as its
   current call, for example when one rank misses a call (RL80, HL50). Example: the replay list of rank 0 is
   `[a1, a2, b1]`, and the replay list of rank 1 is `[a1, b1]`, where a1 and a2 are calls of case a, and b1 is a call
   of case b. Step 1 appends a1 to the final replay list. In step 2, the current calls are a2 and b1, so rank 0 marks
   a2 with the reason and b1 without it, and rank 1 marks b1 with the reason. Case b cannot pass, although it has no
   problem of its own.
3. **Default 10-minute NCCL process-group timeout**. xDiT initializes the default NCCL process group
   without passing `timeout=` ([parallel_state.py:278-283](../../../xfuser/core/distributed/parallel_state.py#L278-L283)),
   so PyTorch uses `default_pg_nccl_timeout` (10 minutes in torch 2.13), and `ProcessGroupNCCL::barrier()`
   [ignores `BarrierOptions.timeout`](_facts/torch-nccl-barrier-timeout.md). Therefore, if ranks wait in the
   pre-`after_run` barrier longer than 10 minutes (possible in B under its 20-minute `run` deadline, or in A when
   `duration_excluded` extends wall-clock run time past 10 minutes), the NCCL watchdog aborts waiting ranks as a crash
   before `Deadlines.run` expires. Addressing this is future work ([future_work/index.md](future_work/index.md)).

## 7. phase=replay

After `after_run_phase()` returns and all ranks pass the end-of-`after_run` barrier (section 6, RL80, RL90), the rank
writes `phase=replay` with `start_phase("replay")` (RL20). Then
`replay_phase(lists, capture, tracker, points, writer, instance, config_dir, rank)` of `harness/replay.py` does the
steps of section 7.1:

1. `lists` is the 3-tuple `(final, calls, not_appropriate)` of section 6.1.8: the final replay list, the list of A's
   calls, and the map from each call for CALL_A_NOT_APPROPRIATE to `(missing_dumped_ranks, mismatched_ranks)` (section
   6.4.2.1);
2. `capture` is the capture with its state after the run (section 5.8);
3. `tracker` is the `CallTracker` that `run_phase()` returns (section 5.1.5);
4. `points` is the object of the extension points (section 2.4), and `writer` is the writer of the rank log (section
   2.5);
5. `instance` and `config_dir` are fields of the rank input (section 2.2.3), and `rank` is `int(LOCAL_RANK)`.

The rank is still inside the `torch.inference_mode()` block of section 2.6.1.4, so the replays, with the reads and the casts of RL100.2, run under `torch.inference_mode()` (RL90). Only the call `target(*args, **kwargs)` in RL100.4 enters `points.model_execution_context()` (section 7.2.4), so B's dtype audit (IB30) checks component execution without seeing harness data-file reads, casts, barriers, saves, or comparisons. When `replay_phase()` returns, the rank continues with section 8.1.

**Deadlines.** phase=replay has no phase deadline (TD100.1, TD100.2). The deadline `call` (TD100.3) runs from
PRE_FIDELITY or PRE_REPLAY to the record that ends the procedure of the call (section 7.2.8): FIDELITY_PASSED,
FIDELITY_FAILED, REPLAYED or a failure status (section 7.3). TD100.4 (`since_last_record`) applies to all other steps,
for example to the synchronization of RL65.2 and to the synchronizations and the barriers of RL100.3 and RL100.5 after
a failure status, to CALL_A_NOT_APPROPRIATE, and to the deletions of RL120. Do not configure `since_last_record` smaller
than `call` ([test_definition.md](test_definition.md), section 6.4), or a rank waiting under `since_last_record` can
time out while peer ranks legitimately execute under `call`. The records of this phase have no `duration_excluded`
(section 2.5.4.2).

### 7.1 Steps of the phase

`replay_phase()` does these steps in this order. The case of each call comes from the call-to-case map (section
5.8.1.2): each call of `final` is in the replay list of the rank (section 6.2.2.1), and `calls` is a part of `final`
(section 6.4.2.1).

1. **Fidelity checks** (RL90, IA40). For each call of `final`, in its order, the rank runs the procedure of section 7.2
   as a fidelity check.
   1. **CALL_A_NOT_APPROPRIATE** (RL100, HLS17 row 27). If the call is a key of `not_appropriate`,
      directly after the procedure and before the procedure of the next call:
      1. the rank writes `status=CALL_A_NOT_APPROPRIATE case=<case_id> call=<call_id> reason=<reason>`. The procedure
         ends with the status of step 6, or with the barrier of step 5 when a failure status replaced step 6 (section
         7.3.3.4), so the record comes at the place that RL100 gives. `<reason>` names the ranks of A without DUMPED
         and/or with CASE_CALLS_MISMATCH from `not_appropriate[call_id]`, for example
         `RL100: ranks of A without DUMPED: 0, 2; ranks of A with CASE_CALLS_MISMATCH: 1` (omitting an empty part);
      2. then the rank calls `dumped_call_settled(call_id, capture.dumped_paths(call_id))` (section 2.4).
2. **Replays of the inputs of A** (RL90). Then, for each call of `calls`, in its order, the rank runs the procedure of
   section 7.2 as a replay of the inputs of A. The record that ends the procedure, REPLAYED or a failure status, settles
   the call (HLS17 rows 11-15). The rank calls `dumped_call_settled(call_id, capture.dumped_paths(call_id))` directly
   after REPLAYED (section 7.2.7), or after RL65.2 synchronization (and RNG restoration in step 4) on a failure status
   (sections 7.2.4 and 7.3.3.3).
3. **Lock step** (RL100). All ranks run the same procedures in the same order. `final` (section 6.2.5.1), `calls`
   (section 6.4.4) and `not_appropriate` come from the data that all ranks gather in section 6.1.3, so they are the same
   on all ranks. Thus all ranks run the same barriers of steps 3 and 5.
4. **A.** In A, `calls` is `[]` and `not_appropriate` is `{}` (section 6.1.6), so A runs only the fidelity checks,
   without a check of the instance (section 2.4.1).
5. **The fidelity check override flag** (IA50). The rank does not read the flag. The flag changes only the outcome,
   which the pytest part gives (PM40, PM80). B replays the inputs of A also for a call whose fidelity check gave
   FIDELITY_FAILED or a failure status, because the result of the fidelity check does not decide which calls a rank
   replays (RL90).
6. **The data files of B.** The fidelity check of a call in B reads the files of the DUMPED record of the call. They
   stay until the call settles (RL120): a call of `calls` settles in its replay of the inputs of A, and a key of
   `not_appropriate` settles with CALL_A_NOT_APPROPRIATE, both after its fidelity check.

### 7.2 Procedure for one call

The procedure gets the call identifier, the case identifier and the kind of the replay: a fidelity check or a replay of
the inputs of A. It does the steps of RL100 in this order. Section 7.3 gives the failures and the steps after them.

1. **Step 1: the start.** In a fidelity check, the rank writes `status=PRE_FIDELITY case=<case_id> call=<call_id>`. In
   a replay of the inputs of A, it writes `status=PRE_REPLAY case=<case_id> call=<call_id> file=<basename>`.
   `<basename>` is `data_file_name(instance, rank, call_id, content_id)` of
   [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases), with the content
   identifier of the outputs of a replay of the inputs of A ([files.md](files.md)). The rank does not check the length
   of this basename: its content identifier is not longer than the one of the outputs file ([files.md](files.md)), and
   RL60.2 checked the basename of the outputs file of the same call of B (section 5.3.2.1).
2. **Step 2: the read.**
   1. In a fidelity check, the rank reads the data of its own capture: `read_inputs()` and `read_outputs()` (section
      7.4) of the paths `config_dir` joined with `data_file_name(instance, rank, call_id, content_id)`, with the content
      identifiers of the inputs file and of the outputs file (section 5.2.3.2).
   2. In a replay of the inputs of A, the rank reads the inputs of A: `read_inputs()` of the path `config_dir` joined
      with `data_file_name("A", rank, call_id, content_id)`, with the content identifier of the inputs file. Rank
      `rank` of A dumped the call without CASE_CALLS_MISMATCH, because the call is in the list of A's calls (section
      6.4.2.1), and A deletes no data file (RL120). Then the rank calls `points.cast_inputs_of_a(read.args,
      read.kwargs)` (section 2.4), and the replay uses the arguments that it returns.
   3. Then `alignment_warnings()` (section 7.5) checks the arguments of the replay, and the rank appends its warnings
      to the list of the warnings of the call (FD30.6).
   4. Reason for the paths from `data_file_name()`: the capture makes the basenames with the same function (section
      5.2.3.2), so the rank needs no second copy of the rules of the file names, and section 6.4.1 does not keep the
      field `files=` of the DUMPED records of A.
3. **Step 3.** The rank synchronizes the device (section 2.8.3.4) and calls `torch.distributed.barrier()` with the
   default process group.
4. **Step 4: the call.** The rank gets `target = tracker.replay_target(case_id)`
   ([component_paths.md](component_paths.md), section 5.7). Counting is off, so the interceptions only call the
   original and report nothing to the capture ([component_paths.md](component_paths.md), section 5.1.3; CP80.1). Then
   it does these steps:

   ```python
   saved = device.get_rng_states()                 # section 7.6
   failure = None
   try:
       device.set_rng_states(rng_states)
       try:
           with points.model_execution_context():  # IB30 audit wraps component call only
               result = target(*args, **kwargs)
           device.synchronize()                    # RL65.1
       except Exception as e:
           failure = (<FIDELITY_EXCEPTION or REPLAY_EXCEPTION>, <the texts of e>)
       else:
           if <a replay of the inputs of A>:
               try:
                   save_outputs(path, result)      # section 5.4
               except Exception as e:
                   failure = (REPLAY_WRITE_FAILED, <the texts of e>)
       if failure is not None:
           <write the failure record>              # section 7.3.3.1
           <device.synchronize(); on error call end_with_exception(err, writer)>  # RL65.2, section 7.3.3.2
   finally:
       device.set_rng_states(saved)                # RL100.4
   if failure is not None and <a replay of the inputs of A>:
       points.dumped_call_settled(call_id, capture.dumped_paths(call_id))  # RL120, section 7.3.3.3
   ```

   `args` and `kwargs` are the arguments of step 2: of the read in a fidelity check, and of the cast in a replay of the
   inputs of A. `rng_states` is `read.rng_states` of step 2 (item 9). `path` is `config_dir` joined with the basename
   of step 1. The failure record and the RL65.2 synchronization come before the restore of the states (RL100, RL65.2):
   on a healthy device `finally` restores the states and then `dumped_call_settled()` deletes B's DUMPED files, while on
   a broken device `end_with_exception()` ends the rank at once before touching the device again (and TD150 deletes B's
   remaining DUMPED files after B ends). `<the texts of e>` are the values of `reason=` and `traceback=` of section
   7.3.2: `failure` keeps these texts and not the exception. Reason: the traceback of the exception refers to the frame
   of the procedure, which refers to `failure`. [This reference cycle](_facts/stored-exception-keeps-locals.md) would
   keep the inputs, the result and the frames of the component in memory until the garbage collector of Python runs
   (item 9).
5. **Step 5.** As step 3.
6. **Step 6: the comparison** (fidelity check only). `differences = compare_outputs(expected, result)` (section 7.7),
   where `expected` is the result of `read_outputs()` of step 2. If `differences` is empty, the rank writes
   `status=FIDELITY_PASSED case=<case_id> call=<call_id>`. Otherwise, it writes
   `status=FIDELITY_FAILED case=<case_id> call=<call_id> reason=<differences>`, with the items of `differences` joined
   by `; `.
7. **Step 7: the end** (replay of the inputs of A only). The rank writes
   `status=REPLAYED case=<case_id> call=<call_id> file=<basename>`, with the basename of step 1, and then calls
   `dumped_call_settled()` (section 7.1.2).
8. **The record that ends the procedure** is the status of step 6 or 7, or the failure status of section 7.3. It
   carries the warnings of the call in the field `warnings=`, and then the list of the warnings is empty (FD30.6). The
   list is empty at step 1, because the DUMPED record of the call, or the record that ended its fidelity check, carried
   the earlier warnings. Thus PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE have the form of [files.md](files.md)
   for a record without warnings.
9. **Memory.** After the alignment check of step 2, the procedure keeps of the result of `read_inputs()` only the
   arguments of the replay and `read.rng_states`. Thus, in a replay of the inputs of A, the tensors that the cast
   replaced are free before the call. On a failure in step 2, the procedure clears `read`, `expected`, `args`, and
   `kwargs` and stores only exception text (never the exception object) before entering steps 3 and 5. The procedure
   keeps no reference to the inputs, to the outputs of the read or to the result after it ends, also not through an
   exception object: the traceback of an exception refers to the frames with their local variables (step 4). Thus the
   memory of one call is free before the procedure of the next call starts.

### 7.3 Failures and the lock step

1. **Failure statuses** (RL100). An `Exception` of these steps gives a failure status in place of the status of step 6
   or 7:

   | RL100 step | Failure | Fidelity check | Replay of the inputs of A |
   |---|---|---|---|
   | 2 | An exception of `read_inputs()` or `read_outputs()` (including validation of `data_ptrs`, `rng_states`, and output leaves; section 7.4), for example for a missing or corrupt file or a file that `torch.load()` rejects. | FIDELITY_READ_FAILED | REPLAY_READ_FAILED |
   | 2 | An exception of `cast_inputs_of_a()` (section 2.4). | - | REPLAY_CAST_FAILED |
   | 4 | An exception of the call or of the synchronization directly after it (RL65.1). | FIDELITY_EXCEPTION | REPLAY_EXCEPTION |
   | 4 | An exception of `save_outputs()`, also `UnsupportedData` (section 5.4.4). Newly created partial files are unlinked (section 5.4.2). | - | REPLAY_WRITE_FAILED |

2. **Record.** The rank writes `status=<failure> case=<case_id> call=<call_id> reason=<type>: <message>
   traceback=<text>` when the failure occurs (RL100). `<type>` and `<message>` are the type and the message of the
   exception, and `traceback=` has its formatted traceback, as CALL_EXCEPTION has, with the same reasons (section
   5.5.3).
3. **Order after a failure.**
   1. The record comes first. In step 4, it comes before the restore of the random-number states (section 7.2.4).
   2. Directly after the record, the rank synchronizes the device (RL65.2). If this synchronization raises, the rank
      calls `end_with_exception(err, writer)` with its exception (section 2.7.2), which ends the rank with exit code 1.
      Reason for the record before the synchronization: a synchronization on a broken device can also hang, and the
      record must exist also then (RL65, rationale).
   3. In a replay of the inputs of A, once RL65.2 confirms the device is healthy (and after RNG restoration in step 4),
      the rank calls `dumped_call_settled()` (section 2.4). If RL65.2 ended the rank on a broken device, TD150 deletes
      B's remaining DUMPED files after B ends.
   4. Then the procedure continues. After a failure in step 2, it skips step 4 and runs steps 3 and 5. After a failure
      in step 4, it runs step 5. It does not run steps 6 and 7. Thus all ranks keep the lock step (RL100).
4. **The synchronizations of steps 3 and 5** (RL65.4). If one of them raises, the rank adds the note
   `in step <3 or 5> of the <fidelity check or replay of the inputs of A> of the call <call_id> of the case <case_id> (RL65.4)`
   to the exception with `add_note()`, and calls `end_with_exception(err, writer)` (section 2.7.2). Reason for the note:
   as in section 5.6.2.1. If the call has no failure status, it is open, so the launcher gives it CRASHED (TD120.2.2).
   The rationale of RL65 requires this for an asynchronous error of the reads or the cast of step 2.
5. **Defects.** Each other exception of section 7 ends the rank through the top level of section 2.7.2, with the record
   `exception=` and exit code 1, and the launcher gives CRASHED to the open call, if there is one (TD120.2.2). Examples:
   an exception of a barrier, of the get or the set of the random-number states (section 7.6), of `replay_target()`, of
   `data_file_name()`, of `alignment_warnings()` (after `read_inputs()` validated `data_ptrs`, indicating a
   `cast_inputs_of_a()` contract defect), of `dumped_call_settled()` (section 2.4.2) or of `compare_outputs()`, and each
   `BaseException` that is not an `Exception`. An error of a write of the rank log ends the rank at once (section
   2.5.6). Reason: RL100 gives failure statuses only to the read, the cast, the call and the save. The other steps run no
   code of the component, so their exceptions come from a defect of the harness or from the environment (IA80).

### 7.4 Reads of the data files

`data_files.py` has two reads. Each read makes new tensors and new objects, so a replay never fills the tensors of the
run or of an earlier replay. Reason: `MaskMetaCache` of xDiT matches its entries by the identity of the mask tensor
([attention_mask.py:75](../../../xfuser/model_executor/layers/attention_mask.py#L75-L75)), so a tensor that changes in
place can give stale metadata.

1. **`read_inputs(path, *, cpu_mode: bool | None = None) -> ReadInputs`.** `ReadInputs` is a dataclass of
   `data_files.py` with the fields `args: tuple`, `kwargs: dict`, `rng_states: RngStates` (section 2.8.3.1) and
   `data_ptrs: dict[str, int]` (the data pointers of the input tensors in the run, with the names of the inputs,
   section 5.3.6). The read gives no `map_location` to `torch.load()`, so each tensor gets the device that it had in the
   run (FD30.1, section 2.8.3). Before returning, `read_inputs()` validates:
   1. `data_ptrs` has an `int` entry for every input tensor name produced by walking `args` and `kwargs` (section 5.3.7);
   2. `rng_states` is a 2-tuple `(cpu_state, cuda_state)` whose CPU state is a 1-D CPU `uint8` tensor of valid size and, when `cpu_mode` is provided (from `device.is_cpu_mode()` in RL100.2), whose `cuda_state` is `None` in CPU mode or a 1-D CPU `uint8` tensor in GPU mode. Any validation failure raises so RL100.2 records FIDELITY_READ_FAILED or REPLAY_READ_FAILED instead of crashing in RL100.4 or wasting GPU memory in `cast_inputs_of_a()`.
2. **`read_outputs(path) -> dict[str, object]`.** The result maps the output names of TM40 ([test_definition.md](test_definition.md), section 5.2) to the leaves, whatever form of the outputs file [files.md](files.md) defines. The read gives `map_location="cpu"` to `torch.load()`. Before returning, `read_outputs()` validates that every key is a `str`, every tensor leaf satisfies `is_supported_tensor()` (section 5.4.1), and every other leaf is a permitted TM40 leaf type (`float`, `int`, `bool`, `str`, or `None`); a corrupt file thus raises in RL100.2 (FIDELITY_READ_FAILED) instead of crashing the rank in RL100.6. Reasons for `map_location="cpu"`: the comparison of section 7.7 runs on the CPU, the outputs of the read then use no device memory during the replay, and FD30.2 does not keep the device of an output. The pytest part reads the outputs with the same function (section 9).
3. **`torch.load()`.** Both reads go through one helper of `data_files.py`, which opens `path` with `open(path, "rb")`
   and passes the file object to `torch.load(file, weights_only=False)` (FD30: the data files are not a security
   boundary). A missing file thus raises `FileNotFoundError` directly, before `torch.load()`. A file that does not have
   the form of [files.md](files.md) makes the read raise.
4. **`TORCH_FORCE_WEIGHTS_ONLY_LOAD`.** When this environment variable has a value that torch reads as true,
   `torch.load()` uses `weights_only=True` also for a call with `weights_only=False`
   ([serialization.py:1479-1494](../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1479-L1494),
   torch 2.13). Its unpickler then [rejects the types](_facts/weights-only-env-override.md) of the data files that it
   does not know, for example a `torch.Generator`, and its error does not name the variable. Thus, when `torch.load()`
   raises an `Exception` and `forced_weights_only_value(os.environ)` (item 5) returns a value, the helper raises
   `RuntimeError` with a message that names the variable and its value and ends with the type and the message of the
   exception of `torch.load()`, with that exception as its cause (`raise ... from`).
   1. Reason for a new exception and not a note: the field `reason=` has only `<type>: <message>`, which shows no note
      (section 5.6.2.1). The message keeps the type and the message of the exception of `torch.load()`, because the
      read can also fail for another reason while the variable is set, for example for a corrupt file.
   2. The launcher fails when the variable has such a value ([processes.md](processes.md)). Thus this message serves
      the reads without the launcher, for example the reads of the pytest part in a rerun, or a rank that a test of the
      harness starts directly.
5. **`harness/weights_only_env.py`.** `forced_weights_only_value(environ: Mapping[str, str]) -> str | None` returns the
   value of `TORCH_FORCE_WEIGHTS_ONLY_LOAD` in `environ` when torch reads it as true, and `None` otherwise. The rule is a
   copy of the rule of torch 2.13: `value.lower()` is one of `"1"`, `"y"`, `"yes"` and `"true"`
   ([serialization.py:1479-1483](../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1479-L1483)).
   A comment in the code marks the copy with this link. The module imports no torch, so the launcher can use it without
   an import of torch ([processes.md](processes.md)).

### 7.5 Alignment check (FD30.4)

`alignment_warnings(read, args, kwargs) -> list[str]` of `data_files.py` returns the warnings of FD30.4 for the
arguments of a replay. `read` is the `ReadInputs` of step 2. `args` and `kwargs` are the arguments of the replay:
`read.args` and `read.kwargs` in a fidelity check, and the result of `cast_inputs_of_a()` in a replay of the inputs of
A.

1. The function walks `args` and `kwargs` with the walk of section 5.3.7, so the tensors get the names of the save. It
   checks each tensor object once, with the name of its first place in the walk.
2. It checks only a tensor `t` that has at least one element and that is an object of the read: the walk of
   `read.args` and `read.kwargs` reaches the same object. Thus it skips:
   1. a tensor with 0 elements, because a kernel reads no memory through it;
   2. a tensor that the cast of B made, because the cast changes the element size (FD30.4). The contract of
      `cast_inputs_of_a()` (section 2.4) keeps each tensor that the method does not cast as the same object, so the
      test of the identity finds exactly the tensors of the cast, without a second copy of the mantissa rule of IB18.
3. For a checked tensor, `a` is `device.alignment(t.device)` (section 2.8.3.7), `r_run` is `read.data_ptrs[name] % a`,
   and `r_replay` is `t.data_ptr() % a`. If they differ, the function adds a warning that names the input, both
   remainders and `a`, for example
   `FD30.4: the input args[0] has the remainder 0 of its data pointer modulo 512 in the run and 256 in the replay`.
4. Because `read_inputs()` already validated `read.data_ptrs` (section 7.4.1), a missing name here indicates a
   `cast_inputs_of_a()` contract defect and ends the rank via section 7.3.5.

### 7.6 Random-number states

1. The states are those of section 2.8.3.1: the CPU state and, outside CPU mode, the CUDA state of the explicit device
   captured by `device.configure_mode()`. `device.get_rng_states()` and `device.set_rng_states()` get and set them
   (sections 2.8.3.5 and 2.8.3.6). In CPU mode, only the CPU state exists (HL140).
2. Step 4 saves the current states, sets the states of the read, and sets the saved states again in a `finally`
   clause, also after a failure (RL100.4, section 7.2.4). In a replay of the inputs of A, the states of the read
   come from the inputs file of A.
3. An exception of the get or of the set ends the rank (section 7.3.5).

### 7.7 Comparison of the outputs

`compare_outputs(expected, result) -> list[str]` of `data_files.py` compares the outputs of the read (`expected`, the
result of `read_outputs()`) with the return value of the replay (`result`) for RL100.6. It returns one text for
each difference, and an empty list when the outputs are bitwise equal.

1. **Up-front validation and names.** First, the function validates every entry of `expected` up front (all keys are
   `str`, every tensor satisfies `is_supported_tensor()`, every other value is a permitted TM40 leaf type), raising
   `UnsupportedData` if any entry is invalid (guarding standalone HL100 callers even when key sets differ; User's
   decision). Next, it flattens `result` with the walk of TM40 ([test_definition.md](test_definition.md), section 5.2)
   into a `dict` from the output names to the leaves, as `read_outputs()` gives `expected`. If the walk rejects a value
   of `result` (including a cyclic container or an uninitialized dataclass field), the function returns
   one difference that names the output path of that value (for a mapping with a key that is not a `str`, the output
   path of the mapping and the offending key).
2. **Deterministic order and leaves.** Differences are emitted in deterministic order: first iterate `expected` in
   insertion order (emitting a missing-in-replay difference if the name is absent from `result`, or comparing the two
   leaves below), then iterate `result` in insertion order (emitting an extra-in-replay difference for each name absent
   from `expected`). For each name that both have:
   1. Both leaves must be tensors (`isinstance()` of `torch.Tensor`), or both must be other leaves of the same type
      (`type(a) is type(b)`). Otherwise, the leaves differ.
   2. The function checks `is_supported_tensor()` (section 5.4.1) on the tensor of `result` (`expected` was already
      validated in item 1). If the tensor of `result` fails `is_supported_tensor()`, it is a difference. Reason: its
      byte view or `torch.equal()` can raise or end the process (section 5.4.1), and the outputs file of the capture
      cannot hold such a tensor.
   3. Two tensors are equal when they have the same dtype, the same sizes and the same byte view. The function
      compares these properties in this order, and it builds the byte views only when the dtypes and the sizes are
      equal. The byte view of a tensor `t` is `t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)`:
      its values as bytes, in the order of the elements. The function makes each byte view on the CPU (copying from the
      device with `.cpu()` when needed, so a tensor already on the CPU is not copied and a device tensor in `expected`
      from a standalone HL100 caller is moved to the CPU), and compares the two byte views with `torch.equal()`. Reason
      for the order: a tensor that already differs in dtype or sizes needs no copy to the CPU. Because items 1 and 2.2
      check `is_supported_tensor()` on both tensors, neither tensor is quantized, sparse, nested, `meta`, a sub-byte
      integer dtype, or a subclass other than `torch.nn.Parameter`.
   4. If `isinstance(a, float)` (covering Python `float` and subclasses such as
      [`numpy.float64`](_facts/save-compare-type-pitfalls.md)), the two leaves are equal when `struct.pack("<d", a) ==
      struct.pack("<d", b)`. Two other leaves are equal when `a == b`.
3. **Properties that the function does not compare:** the strides, the memory format, the storage offset, the device,
   the conj and neg bits, whether a tensor is a plain `torch.Tensor` or a `torch.nn.Parameter`, `requires_grad`, the
   order of the items of a mapping, the types of the containers (for example a `tuple` and a `list`, a named tuple and
   a `tuple`, or a `dict` and an `OrderedDict`), and empty containers (for example `(tensor, [])` vs `(tensor,)`, or
   `()` vs `{}`), which produce no keys under leaf-only TM40 flattening. Reasons: RL100.6 compares each of the
   elements of the output, and FD30.2 keeps only the dtype, the sizes and the values of an output. The structure of the
   output that RL100.6 compares is the set of the output names of TM40, which do not tell these containers apart.
4. **Reason for the bytes.** RL100.6 requires a bitwise comparison. [The probe](_facts/torch-bitwise-equality.md) showed
   that `torch.equal()` gives false for two tensors with the same NaN, and true for 0.0 and -0.0, while their byte views
   are equal for the same NaN and differ for 0.0 and -0.0. The bytes of a `float` give the same result for the `float`
   leaves.
5. **Text of a difference.** Each text starts with `output <name>: `, where `<name>` is `repr()` of the output name,
   and then names the first property that differs (item 1 or item 2), with its values in the run and in the replay
   where they exist. When two `float` leaves have different bytes and the same `repr()` (for example
   [distinct NaN payloads](_facts/torch-byte-view-edge-cases.md), whose `repr()` values are both `'nan'`), the text also
   gives their bytes in hexadecimal. Examples: `output '[0]': the dtype differs: torch.float32 in the run,
   torch.bfloat16 in the replay`; `output '': the bytes differ`; `output '[1]': missing in the replay`.
6. **Memory.** The function copies any device tensors to the CPU one at a time, and keeps no copy after its
   comparison.
7. The function uses no rank log, so the scripts of HL100 can use it (section 2.3.4).

### 7.8 Limitations

1. If a failure occurs on some ranks only and the call uses collectives, the other ranks wait in a collective of the
   call until the deadline `call` ends the instance as HANGED (RL100).
2. A replay does not restore the storage sharing between the inputs and objects that are not inputs, for example the
   parameters, the buffers or the caches of the model. A replay that depends on such sharing can give FIDELITY_FAILED
   (FD30.7).
3. A fault that silently damages memory and shows only in a later call gives a status to that later call (RL100,
   rationale).
4. Code inside `run()` can change the autograd mode around a call, and the replay does not restore such a change
   (section 2.6.1.4). Moreover, tensors loaded via `torch.load()` inside `torch.inference_mode()` [are inference
   tensors](_facts/save-compare-type-pitfalls.md) (`is_inference() == True`), so even a component that enters
   `torch.inference_mode(False)` internally cannot mutate them in place or enable `requires_grad` on them during replay.

## 8. phase=cleanup and the end of the rank

1. **Barrier.** After its last record of phase=replay (and in B also after the deletions of RL120), the rank waits in
   `torch.distributed.barrier()` on the default process group for all ranks of the instance (RL125). The rank is still
   in phase=replay, so TD100.4 (`since_last_record`) applies while it waits. Then it writes `phase=cleanup` (RL125).
   The deadline is `cleanup` (TD100.1, TD100.2).
   1. Reason for the barrier: without it, a crash or an exit of one rank in the cleanup can make torchrun stop
      another rank before that rank logs its last status of phase=replay. RL100.5 is the last barrier of a call,
      and the statuses of steps 6 and 7 and CALL_A_NOT_APPROPRIATE come after it. The call of the stopped rank would
      then get CRASHED, or its case FAILED_TO_START (TD120.2), although the call did nothing wrong.
   2. Reason for the barrier before `phase=cleanup`: if a rank hangs in its last step of phase=replay, the other ranks
      wait under TD100.4. The launcher then gives HANGED to any open call of the rank that hangs (or FAILED_TO_START to
      a case with a pending call, for example if the hang occurs before CALL_A_NOT_APPROPRIATE), and the reason of the
      instance-level HANGED does not name the deadline `cleanup`.
   3. The barrier runs outside `model_execution_context()`, so the dtype audit of B (IB30) does not see the tensors of
      the barrier.
2. The rank calls `runner.cleanup()`, as `main()` does at its end
   ([runner.py:214](../../../xfuser/runner.py#L214-L214)). `cleanup()` resets the compiler, synchronizes the device,
   deletes the reference of the runner to the pipeline, releases the device caches, and destroys the distributed
   state ([runner.py:154-164](../../../xfuser/runner.py#L154-L164)). The modules of the pipeline stay in memory,
   because the tables of the rank keep strong references to the objects of the listed paths, and the interceptions
   stay installed until the rank ends ([component_paths.md](component_paths.md), sections 3.3 and 5.1). This is
   harmless, because the process ends next.
3. Then the rank writes `finished=true` (RL130), and `main()` returns 0. `end_rank(0, writer)` closes the rank log and
   ends the process (section 2.7).
4. **A crash or a hang in the cleanup.** The barrier of item 1 makes sure that each rank has written all its records
   of phase=replay before any rank starts the cleanup. At that time, no call of a rank is pending, and the rank has
   no open call from the rank program:
   1. each call that a rank dumped gets a settled status in phase=after_run or in phase=replay: CASE_CALLS_MISMATCH
      (RL80), or a status of the fidelity check in A, or in B a status of the replay of the inputs of A or
      CALL_A_NOT_APPROPRIATE (RL100);
   2. a call can stay open only when an exception that is not an `Exception`, for example `KeyboardInterrupt`, passes
      the interception without `call_ended()`, and code of the pipeline catches it
      ([component_paths.md](component_paths.md), section 5.5.6). Its ABOUT_TO_START is then the last status, and
      the case cannot pass anyway (HLS17 row 1).

   Thus after a crash or a hang in the cleanup, the launcher appends the instance-level CRASHED or HANGED (TD120.2),
   which gives no outcome by itself (HLS15.3), and appends a call-level status only to an open call of item 4.2. The
   case fixtures issue the warning of PM85 for the instance-level status (RL125).
5. **After `finished=true`.** Only the end of the Python process is left. A phase deadline ends at `finished=true`,
   so only TD100.4 applies (TD100). If a rank does not exit, the launcher kills it after this deadline. A nonzero exit
   code or a kill after `finished=true` in all N rank logs is a normal end (TD120.3).

## 9. The outputs that the test compares

For each call and each rank r, the test function compares the outputs of A with the outputs of B (TM10, PM60):

1. the outputs of A: the outputs file of the capture of rank r of A (section 5.4). Its basename is the item of the
   second list of `files=` of the DUMPED record of the call in the rank log of rank r of A (section 5.2.4.4);
2. the outputs of B: the outputs file of the replay of the inputs of A on rank r of B (section 7.2.4). Its basename is
   the field `file=` of the REPLAYED record of the call in the rank log of rank r of B.

The test function reads both files with `read_outputs()` (section 7.4.2), so it gets them on the CPU, as a `dict` from
the output names of TM40 to the leaves (note that empty containers produce no keys under leaf-only TM40 flattening, as
in section 7.7.3). The pairs of ranks follow PM20: DUMPED in A and REPLAYED in B. [checks.md](checks.md) describes the
checks.

Reasons:

1. A saves no outputs of its replay. FIDELITY_PASSED shows that the replay of A gives bitwise the outputs of the
   capture (section 7.7). When the fidelity check override flag of A is set (IA50), the outputs of the capture are what
   production computed, also when the replay differs.
2. The outputs of the capture of B come from the inputs of B, which differ from the inputs of A (IB40). The replay of
   the inputs of A gives the outputs of B for the inputs of A (RL90).
3. RL120 deletes the outputs file of the capture of B when the call settles. The outputs file of the replay is not a
   file of the DUMPED record, so RL120 and TD150 do not delete it.

## 10. Statuses that a rank writes

A rank writes the statuses of these rows of HLS17. [statuses.md](statuses.md) describes all statuses.

| HLS17 row | Status | Section |
|---|---|---|
| 1 | ABOUT_TO_START | 5.2.3.2 |
| 2 | DUMPED | 5.2.4.4 |
| 3 | UNSUPPORTED of a call | 5.2.4.3, 5.2.4.4 and 5.5.1 |
| 4 | CALL_EXCEPTION | 5.2.4.2 and 5.5.3 |
| 5 | PRE_FIDELITY | 7.2.1 |
| 6 | FIDELITY_PASSED | 7.2.6 |
| 7 | FIDELITY_FAILED | 7.2.6 |
| 8 | FIDELITY_READ_FAILED | 7.3.1 |
| 9 | FIDELITY_EXCEPTION | 7.3.1 |
| 10 | PRE_REPLAY | 7.2.1 |
| 11 | REPLAY_READ_FAILED | 7.3.1 |
| 12 | REPLAY_CAST_FAILED | 7.3.1 |
| 13 | REPLAY_EXCEPTION | 7.3.1 |
| 14 | REPLAY_WRITE_FAILED | 7.3.1 |
| 15 | REPLAYED | 7.2.7 |
| 18 | UNRESOLVABLE_PATH | 5.1.1 |
| 19 | NOT_REACHED | 6.1.1 |
| 20 | CASE_CALLS_MISMATCH | 6.3 |
| 23 | UNSUPPORTED of the instance | 3.4.4 |
| 26 | CALL_A_NOT_FOUND | 6.1.7 |
| 27 | CALL_A_NOT_APPROPRIATE | 7.1.1.1 |

1. Only B writes rows 10-15, 26 and 27, because only B has a list of A's calls, calls for CALL_A_NOT_APPROPRIATE and
   calls for CALL_A_NOT_FOUND (sections 6.1.6 and 7.1.4). The shared rank program has no check of the instance for them
   (section 2.4.1).
2. The launcher writes rows 16, 17, 21, 22, 24 and 25 ([processes.md](processes.md)).
3. The record `exception=` of section 2.7.2 has no status (HLS30).
