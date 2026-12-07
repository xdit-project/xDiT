# Instance A and the rank program

The rank program is the program that each rank of A and of B runs. This document describes the rank program and
instance A. B runs the same program, with its own steps at the extension points of section 2.4.
[instance_b.md](instance_b.md) describes these steps.

## 1. Profile of A

1. A runs the components as production runs them, in eager mode (IA10, TD90).
2. The run arguments of A are the xDiT settings of A: the merged xDiT settings with the forced settings of TD90
   ([test_definition.md](test_definition.md), section 3.2, layers 1 and 2). A uses the kernels, the quantization and
   the communication that these settings select.
3. A differs from production only in these points:
   1. the overrides of the configuration (TD30) and the forced settings (TD90);
   2. the interception and the capture of the calls of the cases (CP85, RL60);
   3. the rank calls `run()` of the xDiT runner once and calls no saver of the xDiT runner (section 2.1, item 3);
   4. phase=after_run and phase=replay, after the pipeline run (RL80-RL100).

## 2. The rank program

### 2.1 Overview

1. The launcher starts the ranks of an instance with torchrun. Each rank runs the module `harness.instance_rank` with
   one command-line argument, the rank input (section 2.2). [processes.md](processes.md) describes the command.
2. A rank goes through these phases in this order. All ranks go through all phases (RL10). Each phase starts with the
   record `phase=<name>` (RL20).

   | Phase | Requirements | What the rank does | Section | Deadline |
   |---|---|---|---|---|
   | before the first `phase=` record | RL10, RL30 | creates its rank log and writes `started=true` | 2.6 | TD100.4 |
   | initialization | RL40, TD50, TD200, HL120 | parses the runner flags, builds the xDiT runner, checks the support | 3 | TD100.4 |
   | loading | RL50, HL20 | loads the model | 4 | `loading` |
   | run | RL60, RL65, RL70 | runs the pipeline once and captures the calls of the cases | 5 | `run`, and `call` for each call |
   | after_run | RL80 | gives NOT_REACHED and compares the replay lists | 6 | `after_run` |
   | replay | RL90, RL100 | runs the fidelity checks, and in B the replays of the inputs of A | 7 | `call` for each call, and TD100.4 between the calls |
   | cleanup | RL125 | releases the resources of the xDiT runner | 8 | `cleanup` |
   | after `finished=true` | RL130 | exits | 8 | TD100.4 |

   A name in the last column is a field of `harness.Deadlines` ([test_definition.md](test_definition.md), section 6),
   which gives the deadlines of TD100.1-TD100.3.
3. **Differences from `main()` of the xDiT runner** ([runner.py:196-214](../../../xfuser/runner.py#L196-L214)). The
   rank calls the same functions of the xDiT runner in the same order, with these differences:
   1. It parses the runner flags of the rank input, not `sys.argv` (section 3.2).
   2. It writes the flags into its rank log and does not call `print_args()` (section 3.2).
   3. It builds the runner in phase=initialization and loads the model in phase=loading (sections 3.3 and 4).
   4. It never calls `profile()`. A configuration with `profile` is UNSUPPORTED (TD200, section 3.4).
   5. It calls `run()` once in phase=run (section 5) and calls no saver (`save()`,
      [runner.py:166-193](../../../xfuser/runner.py#L166-L193)). Thus the harness needs no `--output-directory`
      ([test_definition.md](test_definition.md), section 3.1, item 6.3).
   6. phase=after_run and phase=replay come between `run()` and `cleanup()`.

   Like `main()` ([runner.py:217-219](../../../xfuser/runner.py#L217-L219)), the rank runs inside
   `torch.inference_mode()` (section 2.6, item 1.5).

### 2.2 Rank input and environment

1. **Owner.** This section owns the interface between the launcher and the rank. The launcher builds the rank input
   from its own input ([processes.md](processes.md)). The configuration fixture makes the field `expected_settings`
   ([pytest_integration.md](pytest_integration.md)).
2. **Transport.** The rank input is one JSON object with the encoding of HL160 ([files.md](files.md)), in one
   command-line argument. Linux accepts at most 128 KiB in one argument, including its terminating NUL byte
   (`MAX_ARG_STRLEN`). The rank inputs of the configurations of [index.md](index.md), section 2.2.3, are much smaller.
3. **Fields.**

   | Field | Type | Content |
   |---|---|---|
   | `instance` | `"A"` or `"B"` | The instance of the rank. |
   | `config_dir` | `str` | The absolute path of the configuration directory in `--xdit_data_dir` (FD20). It exists when the rank starts (PI60.3). The rank log and the data files go into it (RL10, TD75). |
   | `flags` | list of `str` | The runner flags: the command-line flags of the instance without the torchrun options (TD50, HL120; [test_definition.md](test_definition.md), section 3.1, item 6.4). |
   | `expected_settings` | object | For each setting that layers 2 and 3 of [test_definition.md](test_definition.md), section 3.2, set or remove: the name of the field of `xFuserArgs` and the value that the parse must give (section 3.4, item 3). |
   | `cases` | list of `str` | The case identifiers of the selected cases, in the order of `components` ([test_definition.md](test_definition.md), section 2.2, item 4). It is not empty. |
   | `reference` | object | In B only: the parameters of B. [instance_b.md](instance_b.md) defines its fields. They include the reference dtype (IB10.1). The rank input of A has no such field. |

4. **Check.** The rank checks the types of the fields, the value of `instance`, and that `cases` is not empty. An
   error is a defect of the harness. The rank prints it to stderr and exits with code 1 before it creates its rank
   log. The instance then ends as a crash (TD120.2), and the launcher creates the missing rank log (RL10).
5. **Environment.** torchrun sets these variables for each rank:
   1. `LOCAL_RANK`: the rank number in the name of the rank log (RL10);
   2. `LOCAL_WORLD_SIZE`: W of the record `started=true` (RL30);
   3. the variables that `torch.distributed` reads, for example `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and
      `MASTER_PORT`. With `RANK` set, the import of `xfuser.runner` does not change them
      ([runner.py:18-22](../../../xfuser/runner.py#L18-L22)).
6. **Runner factory** (HL20, HL140). The environment variable `XDITTEST_RUNNER_FACTORY` names the factory of the
   runner as `<module>:<qualified name>`. Without the variable, the factory is `xfuser.runner:xFuserModelRunner`. The
   tests of the harness set the variable to build a fake runner, which HL20 permits for them.
   1. **Contract.** `factory(args)` gets the `dict` of the parsed flags. It returns an object with the attributes
      `config` and `model` and the methods `preprocess_args(args) -> dict`, `initialize(input_args)`,
      `run(input_args)` and `cleanup()`, which have the meaning of the members of `xFuserModelRunner` with these
      names. `config` has the fields that the support check reads (section 3.4). `model` is the runner model object
      ([index.md](index.md), section 3.1). When `initialize()` returns, the default process group of
      `torch.distributed` is initialized and the device of the rank is set, because the later phases use collectives
      (RL80, RL100).
   2. **Reason for an environment variable.** It reaches the ranks through pytest, the launcher and torchrun, and the
      configuration call ([test_definition.md](test_definition.md), section 2.2) and the pytest options (PI20) need no
      parameter for it.
   3. **Guard.** A variable that stays set by mistake replaces the xDiT runner in a real run. Thus the rank writes the
      record `runner_factory=<value>` when the variable is set, and rank 0 prints a warning to stderr.

### 2.3 Modules

All modules are in the harness package ([test_definition.md](test_definition.md), section 1.3).

| Module | Content | Dependencies |
|---|---|---|
| `harness/instance_rank.py` | The rank program: `main()`, `RankInput`, the order of the phases, the runner factory, and the top level of section 2.7. | All modules of this table. It imports the modules that import torch or xfuser only inside functions, after `process_setup()` (item 3). |
| `harness/extension_points.py` | `ExtensionPoints`: one method for each extension point (section 2.4). | No torch and no xfuser at module level. |
| `harness/instance_b.py` | `InstanceB(ExtensionPoints)`: the steps of B ([instance_b.md](instance_b.md)). | `extension_points.py`. No torch and no xfuser at module level. |
| `harness/rank_log.py` | The writer of the rank log (section 2.5). | The encoding of [files.md](files.md) and the names of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases). |
| `harness/xdit_runner.py` | `parse_flags()`, `build_runner()` and `load_model()` (sections 3.2, 3.3 and 4). | `xfuser`. It uses neither the rank log nor pytest. |
| `harness/support.py` | `unsupported_reasons()`: the support check of section 3.4, a pure function. | None. |
| `harness/capture.py` | The capture (section 5). | Section 5 gives them. |
| `harness/replay_lists.py` | The comparison of the replay lists, a pure function (section 6). | Section 6 gives them. |
| `harness/replay.py` | The replays (section 7). | Section 7 gives them. |

1. Only `instance_rank.py` knows the order of the phases. It calls the modules of the phases and gives them their
   inputs.
2. No module imports `instance_rank.py`. Reason: `python -m harness.instance_rank` runs the file as the module
   `__main__`. An import of `harness.instance_rank` would run the file a second time as another module, with other
   class objects. For this reason, the base class of `InstanceB` is in `extension_points.py`.
3. **Imports before `process_setup()`** (IB10.4). The rank program imports no torch and no xfuser before
   `process_setup()` returns. Thus `harness/__init__.py`, which the start of `harness.instance_rank` imports first,
   `instance_rank.py`, `extension_points.py`, `instance_b.py`, `rank_log.py`, `support.py`, and the modules that they
   import at module level do not import torch or xfuser. `xfuser.runner` imports torch at module level
   ([runner.py:3](../../../xfuser/runner.py#L3-L3)), so the rank imports `xdit_runner.py` only after
   `process_setup()`.
4. **Benchmarks** (HL100). `xdit_runner.py` and `support.py`, like `component_paths.py` and `call_tracking.py`
   ([component_paths.md](component_paths.md), section 1.4), use neither the rank log nor pytest. Benchmark scripts can
   use them.

### 2.4 Extension points

1. An extension point is a named place in the rank program where B adds or changes a step. `instance_rank.py` makes
   one object for the instance of the rank: `ExtensionPoints(rank_input)` in A and `InstanceB(rank_input)` in B. It
   calls the methods of the table below at their places. Each method of `ExtensionPoints` does what A does, and its
   docstring states the contract for B. Reasons: the shared program has no checks of the instance, and the code of B
   is in one module.

   | Extension point | Place | A | B ([instance_b.md](instance_b.md)) |
   |---|---|---|---|
   | `process_setup()` | The first step of phase=initialization (section 3.1). The rank program has imported no torch and no xfuser before it (section 2.3, item 3). | Nothing. | Blocks the vendor packages (IB10.4) and sets the matmul precision (IB10.1). |
   | `support_reasons(config) -> list[str]` | The support check (section 3.4). | Returns `[]`. | Returns the reasons of IB80. |
   | `after_load(runner)` | The end of phase=loading (section 4). | Nothing. | Casts the model (IB20). |
   | `run_to_replay_context()` | Returns a context manager. The rank enters it directly after the record `phase=run`, and leaves it after the last record of phase=replay, before the record `phase=cleanup`. | Returns `contextlib.nullcontext()`. | The dtype audit (IB30). |

2. An exception of an extension point ends the rank, as section 2.7 says.

### 2.5 Writer of the rank log

1. **Creation** (RL10). The rank creates its rank log with `open(path, "x", encoding="utf-8")`. `path` is
   `config_dir` joined with `rank_log_name(instance, rank)` of
   [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases), where `rank` is
   `int(LOCAL_RANK)`.
   1. The mode `"x"` fails if the file exists, which RL10 makes an error. The rank then writes nothing into the file,
      prints the reason to stderr and exits with code 1. The instance ends as a crash (TD120.2). Reason: the file
      belongs to another writer. PI60.2.3 deletes the configuration directory before a fresh run, so only a parallel
      session (FD10) or a defect of the harness can leave the file. The launcher then appends its records of TD120 to
      that file. The user is responsible for parallel sessions (FD10).
   2. Every other error of `open()` has the same effect.
2. **Records.** The writer writes one record from the fields that it gets:
   1. it adds the timestamp in UTC, in the ISO 8601 format `YYYY-MM-DDThh:mm:ssZ` (RL10). [files.md](files.md) names
      the field;
   2. in phase=run, it adds `duration_excluded` (item 4);
   3. it encodes the record as one line with the encoding of [files.md](files.md), writes the line with its `\n`, and
      calls `flush()` (RL10).

   The file stays open until the rank ends. The writer never reads, changes or deletes a line (RL10).
3. **No `os.fsync()`.** Reason: the launcher and the pytest part read the file through the same kernel, which shows
   them the flushed data at once. `fsync()` helps only when the machine crashes, and the harness does not handle a
   crash of the machine.
4. **`duration_excluded`** (RL70). The writer keeps the counter in seconds, as a `float` measured with
   `time.monotonic()`.
   1. The record `phase=run` sets the counter to 0 and has `duration_excluded=0`.
   2. Each later record of phase=run has the current value. The records of the other phases have no such field.
   3. The context manager `excluded()` of the writer adds the duration of its block to the counter. Nested blocks
      count once: only the outermost block adds its duration. Section 5 tells which code runs inside `excluded()`.
5. The writer does not check the rules of HLS30. Reason: such a check could raise inside `call_started()`, which must
   not raise ([component_paths.md](component_paths.md), section 5.5). The tests of the harness check the records.

### 2.6 Start, records and end

1. **Order.** `main()` of `instance_rank.py` does these steps:
   1. It reads the rank input and the environment (section 2.2).
   2. It creates its rank log (section 2.5) and writes `started=true world_size=<W>`, where W is
      `int(LOCAL_WORLD_SIZE)` (RL30).
   3. If `XDITTEST_RUNNER_FACTORY` is set, it writes `runner_factory=<value>` (section 2.2, item 6).
   4. It runs phase=initialization (section 3). `process_setup()` is the first step of this phase.
   5. Directly after `process_setup()`, it enters `torch.inference_mode()`, as `main()` of the xDiT runner runs
      inside it ([runner.py:217-219](../../../xfuser/runner.py#L217-L219)). The block stays until the rank exits, so
      the pipeline run, the replays and the cleanup run inside it. Reason: the replays then run in the same autograd
      mode as the calls of the pipeline run. `run()` of the model also runs under `torch.inference_mode()`
      ([base_model.py:1434-1435](../../../xfuser/model_executor/models/runner_models/base_model.py#L1434-L1435)).
   6. It runs phase=loading, phase=run, phase=after_run, phase=replay and phase=cleanup (sections 4-8).
   7. It writes `finished=true` (RL130) and exits with code 0 (section 8).
2. **Records of sections 2-4 and 8.** [files.md](files.md) defines the encoding and the names of the fields.

   | Record | When | Requirement |
   |---|---|---|
   | `started=true world_size=<W>` | The first record. | RL30 |
   | `runner_factory=<value>` | After `started=true`, only with `XDITTEST_RUNNER_FACTORY` (section 2.2, item 6). | HL80 |
   | `phase=<name>` | The start of each phase. | RL20 |
   | `flags=<list of str>` | Before the parse (section 3.2). | HL80 |
   | `status=UNSUPPORTED reason=<reasons>` | The end of the support check, if it found a reason (section 3.4). | RL40, TD200 |
   | `exception=<type>: <message> traceback=<text>` | An exception ends the rank (section 2.7). | HL80, IA80 |
   | `finished=true` | After phase=cleanup (section 8). | RL130 |

### 2.7 Exceptions and exit codes

1. The top level of `main()` catches every `BaseException`, also `SystemExit` and `KeyboardInterrupt`. If the rank log
   is open, the rank writes the record `exception=<type>: <message> traceback=<text>`, without `case=` and without
   `status=` (HL80, HLS30). It prints the traceback to stderr and exits with code 1. If it cannot write the record,
   it only prints to stderr.
2. The exit code is 0 only after `finished=true`. Every other end of the rank has the exit code 1. Examples:
   1. the instance-level UNSUPPORTED (RL40, section 3.4);
   2. an exception that ends the rank, also `SystemExit(0)`. For example, an `args` key `help: true` gives the flag
      `--help`, and argparse prints the help and raises `SystemExit(0)`;
   3. the end at once of RL65.2 (sections 5 and 7).
3. When a rank exits with a nonzero code, torchrun stops the other ranks (RL40). The launcher sees only the exit code
   of torchrun ([processes.md](processes.md)). The instance ends as a crash (IA80, TD120.2), unless a rank log has the
   instance-level UNSUPPORTED (TD120.1) or all N rank logs have `finished=true` (TD120.3).
4. The exceptions that the requirements make statuses of a call do not reach the top level: CALL_EXCEPTION (RL60,
   section 5), FIDELITY_EXCEPTION and REPLAY_EXCEPTION (RL100, section 7).

## 3. phase=initialization

The rank writes `phase=initialization` and does the steps of this section in this order. TD100.4 is the deadline of
this phase.

### 3.1 Process setup

1. The rank calls `process_setup()` (section 2.4). Before this call, the rank program has imported no module that
   imports torch or xfuser (section 2.3, item 3).
2. Then the rank enters `torch.inference_mode()` (section 2.6, item 1.5) and calls `setup_logging()` of the xDiT
   runner, as `main()` does ([runner.py:197](../../../xfuser/runner.py#L197-L197)).

### 3.2 Flags and parse

1. The rank writes the record `flags=<the runner flags>` (HL80). The record comes before the parse, so the rank log
   shows the input of a parse that fails.
2. `parse_flags()` of `xdit_runner.py` parses the runner flags with the parser of the xDiT runner (TD50,
   [test_definition.md](test_definition.md), section 3.1, item 7):
   `xFuserArgs.add_runner_args(FlexibleArgumentParser(description="xFuser Arguments")).parse_args(flags)`, as
   `main()` does ([runner.py:198-199](../../../xfuser/runner.py#L198-L199)).
3. On an error, argparse prints its message to stderr and raises `SystemExit(2)`, because
   `FlexibleArgumentParser.parse_args()` calls the method of `argparse.ArgumentParser`
   ([args.py:54-69](../../../xfuser/config/args.py#L54-L69)). The rank ends as section 2.7 says, and the instance
   ends as a crash (IA80). The launcher parses the flags before the ranks start (HL120), so this error is rare.
4. The rank does not call `print_args()` ([runner.py:148-152](../../../xfuser/runner.py#L148-L152)). The record
   `flags=` holds the same information, and `print_args()` would print it once for each rank on the same console.

### 3.3 Build of the runner

1. `build_runner()` of `xdit_runner.py` calls `factory(vars(namespace))` with the factory of section 2.2, item 6, as
   `main()` calls `xFuserModelRunner(args)` ([runner.py:200-201](../../../xfuser/runner.py#L200-L201)).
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
3. **N** (HL120). xDiT checks that N matches the parallel degrees. `create_config()` asserts that the numbers of the
   DiT ranks and of the VAE ranks sum to the world size
   ([args.py:1906-1908](../../../xfuser/config/args.py#L1906-L1908)), and `ParallelConfig` asserts that the product of
   the degrees is equal to it ([config.py:262-264](../../../xfuser/config/config.py#L262-L264)). The `AssertionError`
   ends the rank (section 2.7), so the instance ends as a crash (IA80). The harness has no check of its own (HL120).
   Python with `-O` removes `assert` statements, so the launcher must not run Python with `-O` or with
   `PYTHONOPTIMIZE` ([processes.md](processes.md)).
4. **Reason for the build in phase=initialization.** TD200 requires the support check after xDiT "applies all its
   defaults", and some defaults exist only after the build (item 2.4). Example: FastH3 sets the default attention
   backend `TRITON_VSA_H3`
   ([minimax_h3.py:1102](../../../xfuser/model_executor/models/runner_models/minimax_h3.py#L1102-L1102)). xDiT also
   separates the build, which validates the configuration and initializes the distributed state, from
   `initialize()`, which loads the weights ([runner.py:78-83](../../../xfuser/runner.py#L78-L83)). Cost: a
   configuration that is UNSUPPORTED also loads the runtime and initializes the distributed environment.

### 3.4 Support check

1. After the build, the rank calls `unsupported_reasons(runner.config, expected_settings)` of `support.py`. Then it
   adds the reasons that `support_reasons(runner.config)` returns (section 2.4).
2. **Conditions.** [unsupported.md](unsupported.md) lists the conditions and the fields of `runner.config` that show
   them: the conditions of TD200 (step caching, hybrid schedules and `profile`), and the other conditions of version
   1. The check reads `runner.config`, the `xFuserArgs` object after `__post_init__()` and after the constructor of
   the model (section 3.3, item 2).
3. **Expected settings** ([test_definition.md](test_definition.md), section 3.2, item 4). For each item of
   `expected_settings` (section 2.2), the field of `runner.config` with that name must exist and be equal to the
   value. A `bool` is equal only to a `bool`, so `1` does not match `True`. A missing field does not match. The reason
   names the field, the expected value and the value of `runner.config`. Example: the `args` key
   `use-torch-compile: true` turns on `use_torch_compile`, which layer 2 turns off.
   1. Reason for the field `expected_settings`: the code that makes a layer also states what the parse must give.
      Thus the rank needs no constants of TD90 and no code of B for this check.
4. **Record.** If the check found at least one reason, the rank writes one instance-level record
   `status=UNSUPPORTED reason=<reasons>`, with all reasons joined by `; `, and exits with code 1 (RL40, section 2.7).
   Reasons for one record with all reasons: the user can fix all of them at once, and TD120.1 copies the reason of one
   record to the cases. All ranks have the same settings, so each rank that gets this far writes the same record.

## 4. phase=loading

1. The rank writes `phase=loading` (RL20). The deadline is `loading` (TD100.1, TD100.2).
2. `load_model()` of `xdit_runner.py` does what `main()` does
   ([runner.py:204-205](../../../xfuser/runner.py#L204-L205)): `input_args = runner.preprocess_args(vars(namespace))`
   and `runner.initialize(input_args)`. `initialize()` loads the weights
   ([runner.py:107-120](../../../xfuser/runner.py#L107-L120)). The rank keeps `input_args` for `runner.run(input_args)`
   in phase=run.
3. Then the rank calls `after_load(runner)` (section 2.4).
4. This phase has no statuses (RL50). An exception ends the rank (section 2.7).

## 5. phase=run and the capture

Outdated: session S2 rewrites this section (spec_update.md, instance_a.md section).

### Old section 2, items 3-5

3. **Resolve paths.** The worker resolves the paths of the selected cases
   ([component_paths.md](component_paths.md), section 3).
4. **Install hooks** ([component_paths.md](component_paths.md), section 4).
5. **Pipeline run.** The worker calls `runner.run(input_args)` one time. The hooks capture each selected call
   (section 3).

### Old section 3. Capture

1. The capture saves each selected call at once. Call numbers are non-negative, so the hooks know at once whether
   a call is selected. Several cases can list the same object with entries that do not overlap
   ([component_paths.md](component_paths.md), section 3, item 4). The capture saves a call of such an object into
   the case whose selection contains the address of the call. At most one case matches.
2. For each call and rank, the capture saves:
   1. the positional and keyword arguments, before the component runs;
   2. the CPU and CUDA random number generator states, before the component runs;
   3. the output, after the component runs.
3. The capture copies tensors to the host and writes them with the serializer ([files.md](files.md), section 7).
4. If a call has an argument that the serializer does not support, or an fp8 or MX-format tensor argument, the
   case gets UNSUPPORTED with a message that names the argument. The capture stops for that case. The other cases
   continue.
5. The capture records the address of every call of a listed component, also of calls that the selection does not
   include. The test function needs these addresses to report calls that did not occur.

## 6. phase=after_run

Outdated: session S3 rewrites this section (spec_update.md, instance_a.md section).

## 7. phase=replay

Outdated: session S4 rewrites this section (spec_update.md, instance_a.md section).

### Old section 2, items 6-7

6. **Replays.** For each selected case and each captured call, the worker replays the call and does the fidelity
   and determinism checks (section 4).
7. **End of each case.** After the replays of one case, the worker calls `torch.cuda.synchronize()` and a barrier.
   Then it writes a progress record. An asynchronous GPU fault thus shows up inside the case that caused it.

### Old section 4. Replays, fidelity and determinism

#### Old section 4.1 One replay

1. The worker loads the inputs from disk into new tensors on the device. It must not refill old tensors in place.
   The reason: `MaskMetaCache` in xDiT matches entries by tensor identity
   ([attention_mask.py:75](../../../xfuser/model_executor/layers/attention_mask.py#L75-L75)). A tensor that changes in
   place can thus return stale metadata.
2. The worker restores the captured random number generator states.
3. The worker calls the component directly, with the capture hooks disabled:
   1. a module: `module(*args, **kwargs)`;
   2. a method: the original bound method, without the wrapper of the harness.
4. Each replay writes a progress record before it starts. The launcher uses these records for the per-call deadline
   ([processes.md](processes.md), section 4).

#### Old section 4.2 Bitwise comparison

1. Two outputs are bitwise equal if the structure, the non-tensor values, and each tensor leaf are equal.
2. Two tensor leaves are equal if they have the same dtype and shape, and the same bytes in a contiguous layout.
3. The comparison uses the bytes, not `torch.equal`. Reason: `torch.equal` treats NaN as unequal to NaN, so equal
   outputs with NaN would not compare as equal.

#### Old section 4.3 Algorithm for one captured call

1. Replay the call one time. Compare the replay output with the captured output.
2. If they are equal, the fidelity check passes.
3. If they are not equal, replay the call a second time. Compare the two replay outputs.
   1. If the two replays differ, the status is NON_DETERMINISTIC_A.
      1. If the determinism policy of the case for A requires determinism ([checks.md](checks.md), section 3), the
         case fails at once.
      2. If the policy permits nondeterminism, the case continues with a warning. The warning also says that the
         fidelity of this call is unknown. Two different replays cannot show whether hidden state is also missing.
   2. If the two replays are equal, but differ from the capture, the status is REPLAY_MISMATCH_A. The case fails at
      once. The determinism policy does not change this.
4. Edge case: if the nondeterminism of a component is rare, two replays can be equal by chance. The result is then a
   REPLAY_MISMATCH_A that is really nondeterminism. The error is a false failure, never a hidden failure.

#### Old section 4.4 Meaning of REPLAY_MISMATCH

1. The component is deterministic in the replay, but the replay does not reproduce the captured call.
2. The usual cause is hidden state that the replay does not restore, for example a global step counter or a cache.
3. Then the replays do not test the production behavior, so the test cannot trust any comparison of this call.

## 8. phase=cleanup and the end of the rank

1. After the last record of phase=replay, the rank leaves the context manager of `run_to_replay_context()`
   (section 2.4) and writes `phase=cleanup` (RL125). The deadline is `cleanup` (TD100.1, TD100.2).
2. The rank calls `runner.cleanup()`, as `main()` does at its end
   ([runner.py:214](../../../xfuser/runner.py#L214-L214)). `cleanup()` resets the compiler, synchronizes the device,
   releases the pipeline and the device caches, and destroys the distributed state
   ([runner.py:154-164](../../../xfuser/runner.py#L154-L164)).
3. Then the rank writes `finished=true` (RL130), closes its rank log and exits with code 0.
4. **A crash or a hang in the cleanup.** When phase=replay ends, no call of the rank is open or pending (HLS16). Each
   call that A dumped gets a settled status in phase=after_run or in phase=replay (RL80, RL100). In B, each call of
   the final replay list also gets a settled status after its fidelity check: a status of the replay of the inputs of
   A, or CALL_A_NOT_DUMPED (RL100). Thus after a crash or a hang in the cleanup, the launcher appends only the
   instance-level CRASHED or HANGED (TD120.2), which gives no outcome by itself (HLS15.3).
5. **After `finished=true`.** Only the end of the Python process is left. If a rank does not exit, the launcher kills
   it after the deadline TD100.4. A nonzero exit code or a kill after `finished=true` in all N rank logs is a normal
   end (TD120.3).

## 9. The outputs that the test compares

Outdated: session S4 rewrites this section (spec_update.md, instance_a.md section).

### Old section 5. The output that the test compares

The test compares the captured output of A with the output of B. When the fidelity check passes, the replay output
of A is bitwise equal to the captured output. If the determinism policy of the case for A permits nondeterminism,
the captured output is what production actually computed.

## 10. Statuses that a rank writes

Outdated: session S4 rewrites this section (spec_update.md, instance_a.md section).

### Old section 6. Statuses that A can set

1. UNSUPPORTED, for the configuration or for one case.
2. FAILED_TO_START, for a path error, or for every case without data after a failure outside the replays.
3. NON_DETERMINISTIC_A and REPLAY_MISMATCH_A, for one call of a case.
4. CRASHED_A, HUNG_A and ERROR_A, for the case whose replay was running.
5. For a case whose capture and replays finished, A records that its data is complete. The case gets
   DATA_COMPLETE only when B also finishes it.

[statuses.md](statuses.md) lists all statuses. [processes.md](processes.md), section 5 tells how the launcher
attributes crashes and hangs.
