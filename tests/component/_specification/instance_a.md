# Instance A and the rank program

The rank program is the program that each rank of A and of B runs. This document describes the rank program and
instance A. B runs the same program, with its own steps at the extension points of section 2.4.
[instance_b.md](instance_b.md) describes these steps.

## 1. Profile of A

1. A runs the components as production runs them, in eager mode (IA10, TD90).
2. The run arguments of A are the xDiT settings of A: the merged xDiT settings with the forced settings of TD90
   ([test_definition.md](test_definition.md), section 3.2, layers 1 and 2). A uses the kernels, the quantization and
   the communication that these settings select.
3. A differs from production in these points:
   1. the overrides of the configuration (TD30) and the forced settings (TD90);
   2. the interception and the capture of the calls of the cases (CP85, RL60). The capture includes the stream
      synchronization directly after each captured call (RL60.3, RL65.1), which changes the asynchronous timing
      around these calls;
   3. the differences of the rank program from `main()` of the xDiT runner (section 2.1.3);
   4. phase=after_run, phase=replay and the barrier before phase=cleanup, after the pipeline run (RL80-RL125);
   5. the environment that the launcher sets (TD130).

## 2. The rank program

### 2.1 Overview

1. The launcher starts the ranks of an instance with torchrun. Each rank runs the module `harness.instance_rank` with
   one command-line argument, the rank input (section 2.2). [processes.md](processes.md) describes the command. The
   rank input holds the runner flags: the command-line flags of the instance without the torchrun options
   ([index.md](index.md), section 3.2).
2. A rank goes through these phases in this order. All ranks take part in each phase (RL10). A rank that ends early
   ends the instance (section 2.7.4). Each phase starts with the record `phase=<name>` (RL20).

   | Phase | Requirements | What the rank does | Section | Deadline |
   |---|---|---|---|---|
   | before the first `phase=` record | RL10, RL30 | creates its rank log and writes `started=true` | 2.6 | `since_last_record` |
   | initialization | RL40, TD50, TD200, HL120 | parses the runner flags, builds the xDiT runner, checks the support | 3 | `since_last_record` |
   | loading | RL50, HL20 | loads the model | 4 | `loading` |
   | run | RL60, RL65, RL70 | runs the pipeline once and captures the calls of the cases | 5 | `run`, and `call` for each call |
   | after_run | RL80 | gives NOT_REACHED and compares the replay lists | 6 | `after_run` |
   | replay | RL90, RL100 | runs the fidelity checks, and in B the replays of the inputs of A; then waits in the barrier of section 8.1 | 7, 8 | `call` for each call, and `since_last_record` between the calls and in the barrier |
   | cleanup | RL125 | releases the resources of the xDiT runner | 8 | `cleanup` |
   | after `finished=true` | RL130 | exits | 8 | `since_last_record` |

   A name in the last column is a field of `harness.Deadlines` ([test_definition.md](test_definition.md), section 6),
   which gives the deadlines of TD100.1-TD100.4. A phase deadline ends at the next `phase=` record or at
   `finished=true` (TD100).
3. **Differences from `main()` of the xDiT runner** ([runner.py:196-214](../../../xfuser/runner.py#L196-L214)). The
   rank calls the same functions of the xDiT runner in the same order, with these differences:
   1. It parses the runner flags of the rank input, not `sys.argv` (section 3.2).
   2. It writes the runner flags into its rank log before the parse (section 3.2).
   3. It builds the runner in phase=initialization and loads the model in phase=loading (sections 3.3 and 4).
   4. After the build, it runs the support check, and it ends with the instance-level UNSUPPORTED if the check finds
      a reason (section 3.4).
   5. It never calls `profile()`. A configuration with `profile` is UNSUPPORTED (TD200, section 3.4).
   6. It calls `run()` once in phase=run (section 5) and calls no saver (`save()`,
      [runner.py:166-193](../../../xfuser/runner.py#L166-L193)). Thus the harness needs no `--output-directory`
      ([test_definition.md](test_definition.md), section 3.1.6.3).
   7. phase=after_run, phase=replay and the barrier of section 8.1, come between `run()` and `cleanup()`.
   8. It ends the process with `os._exit()` (section 2.7).

   Like `main()` ([runner.py:217-219](../../../xfuser/runner.py#L217-L219)), the rank runs inside
   `torch.inference_mode()` (section 2.6.1.4).

### 2.2 Rank input and environment

1. **Owner.** This section owns the interface between the launcher and the rank. The launcher builds the rank input
   from its own input ([processes.md](processes.md)). The configuration fixture makes the fields `expected_flags`,
   `expected_fields` and `reference` ([pytest_integration.md](pytest_integration.md)). `RankInput` of
   `harness/rank_input.py` is the code of this interface (section 2.3). The launcher, the rank and the tests of the
   harness use it, so the field names and the check of item 4 exist once.
2. **Transport.** The rank input is one JSON object with the encoding of HL160 ([files.md](files.md)), in one
   command-line argument. Linux limits the length of one argument to `MAX_ARG_STRLEN`, which is 32 pages: 128 KiB
   with pages of 4 KiB. The launcher rejects a rank input whose UTF-8 encoding has `os.sysconf("SC_PAGE_SIZE") * 32`
   bytes or more, as an error of the launcher (TD140, [processes.md](processes.md)). The limit then holds also if the
   kernel counts the terminating NUL byte. The rank inputs of the configurations of [index.md](index.md), section
   2.2.3, are much smaller.
3. **Fields.**

   | Field | Type | Content |
   |---|---|---|
   | `instance` | `"A"` or `"B"` | The instance of the rank. |
   | `config_dir` | `str` | The absolute path of the configuration directory in `--xdit_data_dir` (FD20). It exists when the rank starts (PI60.3). The rank log and the data files go into it (RL10, TD75). |
   | `flags` | list of `str` | The runner flags: the command-line flags of the instance without the torchrun options (TD50, HL120; [test_definition.md](test_definition.md), section 3.1.6.4). |
   | `expected_flags` | list of `str` | The flags of only the settings that layers 2 and 3 of [test_definition.md](test_definition.md), section 3.2, set, built with the flag builder of [test_definition.md](test_definition.md), section 3.1.6. Thus the first two items are `--model` and the model. The rank parses them for the check of section 3.4.3. |
   | `expected_fields` | list of `str` | The names of the settings that layers 2 and 3 set or remove, as the parser of the xDiT runner names them (the `dest` of the option, for example `use_torch_compile`). Section 3.4.3 checks these fields. |
   | `cases` | list of `str` | The case identifiers of the selected cases, in the order of `components` ([test_definition.md](test_definition.md), section 2.2.4). It is not empty. |
   | `reference` | object | In B only: the parameters of B that the rank uses, for example the reference dtype (IB10.1). [instance_b.md](instance_b.md) defines its fields. The rank input of A has no such field. |

4. **Check.** `RankInput.from_json()` checks the types of the fields, the value of `instance`, that `cases` is not
   empty, and that `reference` is present in B and absent in A. An error is a defect of the harness. The rank prints
   it to stderr and ends with code 1 (section 2.7) before it creates its rank log. A missing or non-integer `LOCAL_RANK` or
   `LOCAL_WORLD_SIZE` (item 5) has the same effect. The instance then ends as a crash (TD120.2), and the launcher
   creates the missing rank log (RL10).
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
      `config` and `model` and the methods `print_args(args)`, `preprocess_args(args) -> dict`,
      `initialize(input_args)`, `run(input_args)` and `cleanup()`, which have the meaning of the members of
      `xFuserModelRunner` with these names.
      1. `config` has the fields of `xFuserArgs` that the support check reads (section 3.4). A fake runner can make
         it with `xFuserArgs.from_runner_args(args)`
         ([args.py:1806-1810](../../../xfuser/config/args.py#L1806-L1810)), as `xFuserModelRunner` does.
      2. `model` is the runner model object ([index.md](index.md), section 3.1).
      3. When `initialize()` returns, the default process group of `torch.distributed` is initialized, because the
         later phases use collectives (RL80, RL100). A runner on a GPU also sets the device of the rank. A runner on
         CPU initializes the default process group with the backend `gloo` and sets no device. The rank program then
         runs in CPU mode (section 2.8).
      4. The flags of a configuration with a fake runner are flags of the xDiT runner, because the launcher parses
         them with the parser of `xdit` before the ranks start (HL120).
   2. **Resolution.** `instance_rank.py` reads the variable only as a string (section 2.6.1.1).
      `load_factory(spec)` of `xdit_runner.py` imports the module of the factory and returns the factory. The rank
      calls it after `process_setup()`, because the default factory module `xfuser.runner` imports torch (section
      2.3.3). `build_runner(namespace, factory)` takes the factory as a parameter (section 3.3), so the API that
      benchmarks use (HL100) does not read the variable.
   3. **Reason for an environment variable.** It reaches the ranks through pytest, the launcher and torchrun, and the
      configuration call ([test_definition.md](test_definition.md), section 2.2) and the pytest options (PI20) need no
      parameter for it.
   4. **Guard.** A variable that stays set by mistake replaces the xDiT runner in a real run. Thus the rank writes the
      record `runner_factory=<value>` when the variable is set, and rank 0 prints a warning to stderr.

### 2.3 Modules

All modules are in the harness package ([test_definition.md](test_definition.md), section 1.3).

| Module | Content | Dependencies |
|---|---|---|
| `harness/instance_rank.py` | The rank program: `main()`, the order of the phases, the read of `XDITTEST_RUNNER_FACTORY` (section 2.2.6.2), and the top level of section 2.7. | All modules of this table. It imports the modules that import torch or xfuser only inside functions, after `process_setup()` (item 3). |
| `harness/rank_input.py` | `RankInput`: the fields of section 2.2, `to_json()` and `from_json()` with the encoding of HL160, and the check of section 2.2.4. | The encoding of [files.md](files.md). No torch, no xfuser and no pytest. |
| `harness/extension_points.py` | `ExtensionPoints`: one method for each extension point (section 2.4). | No torch and no xfuser at module level. |
| `harness/instance_b.py` | `InstanceB(ExtensionPoints)`: the steps of B ([instance_b.md](instance_b.md)). | `extension_points.py`. No torch and no xfuser at module level. |
| `harness/rank_log.py` | The writer of the rank log (section 2.5) and `end_rank()` (section 2.7). | The encoding of [files.md](files.md) and the names of [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases). |
| `harness/device.py` | The steps that depend on the device, and CPU mode (section 2.8). | torch. |
| `harness/xdit_runner.py` | `parse_flags()`, `load_factory()`, `build_runner()`, `support_facts()` and `load_model()`, and the calls of `setup_logging()` and `print_args()` of the xDiT runner (sections 2.2, 3 and 4). | `xfuser`. It uses neither the rank log nor pytest. |
| `harness/support.py` | `unsupported_reasons()`: the support check of section 3.4. It is a pure function of `runner.config`, of the facts that `support_facts()` gives, of the two parses of section 3.4.3, and of `expected_fields`. | None. |
| `harness/capture.py` | The capture (section 5). | Section 5 gives them. |
| `harness/replay_lists.py` | The comparison of the replay lists, a pure function (section 6). | Section 6 gives them. |
| `harness/replay.py` | The replays (section 7). | Section 7 gives them. |

1. Only `instance_rank.py` knows the order of the phases. It calls the modules of the phases and gives them their
   inputs.
2. No module imports `instance_rank.py`. Reason: `python -m harness.instance_rank` runs the file as the module
   `__main__`. An import of `harness.instance_rank` would run the file a second time as another module, with other
   class objects. For this reason, the base class of `InstanceB` is in `extension_points.py`.
3. **Imports before `process_setup()`** (IB10.4). The rank program imports no torch and no xfuser before it calls
   `process_setup()`. B's `process_setup()` imports torch itself, after it blocks the vendor packages (IB10.4). Thus `harness/__init__.py`, which the start of `harness.instance_rank` imports first,
   `instance_rank.py`, `rank_input.py`, `extension_points.py`, `instance_b.py`, `rank_log.py`, `support.py`, and the
   modules that they import at module level do not import torch or xfuser. [test_definition.md](test_definition.md),
   section 1.3, states the rule for `harness/__init__.py`. `xfuser.runner` imports torch at module level
   ([runner.py:3](../../../xfuser/runner.py#L3-L3)), so the rank imports `xdit_runner.py` and `device.py` only after
   `process_setup()`.
   1. Reason for the rule for torch: `import torch` loads the device backends that installed packages register as
      entry points of the group `torch.backends`
      ([torch/__init__.py:3017-3054](../../../../../venv/lib/python3.12/site-packages/torch/__init__.py#L3017-L3054),
      [torch/__init__.py:3076-3077](../../../../../venv/lib/python3.12/site-packages/torch/__init__.py#L3076-L3077),
      torch 2.13). Thus torch can import other packages before `process_setup()` blocks them.
4. **Benchmarks** (HL100). `xdit_runner.py` and `support.py`, like `component_paths.py` and `call_tracking.py`
   ([component_paths.md](component_paths.md), section 1.4), use neither the rank log nor pytest. Benchmark scripts can
   use them. `harness/__init__.py` imports no harness module and no pytest at module level
   ([test_definition.md](test_definition.md), section 1.3), so an import of these modules imports no pytest.

### 2.4 Extension points

1. [index.md](index.md), section 3.2.8, defines the extension points. `instance_rank.py` makes
   one object for the instance of the rank: `ExtensionPoints(rank_input)` in A and `InstanceB(rank_input)` in B. It
   calls the methods of the table below at their places. Each method of `ExtensionPoints` does what A does, and its
   docstring states the contract for B. Reasons: the shared program has no checks of the instance, and the code of B
   is in one module. The work that only B does in the shared procedures of RL80 and RL100, for example the list of A's
   calls and the replay of the inputs of A, also enters through extension points that do nothing in A (sections 6
   and 7).

   | Extension point | Place | A | B ([instance_b.md](instance_b.md)) |
   |---|---|---|---|
   | `process_setup()` | The first step of phase=initialization (section 3.1). The rank program has imported no torch and no xfuser before it (section 2.3.3). | Nothing. | Blocks the vendor packages (IB10.4) and sets the matmul precision (IB10.1). |
   | `support_reasons(config) -> list[str]` | The support check (section 3.4). | Returns `[]`. | Returns the reasons of IB80. |
   | `after_load(runner)` | The end of phase=loading (section 4). | Nothing. | Casts the model (IB20). |
   | `run_to_replay_context()` | Returns a context manager. The rank enters it directly after the record `phase=run`, and leaves it after the last record of phase=replay, before the barrier of section 8.1. | Returns `contextlib.nullcontext()`. | The dtype audit (IB30). |

2. An exception of an extension point ends the rank, as section 2.7 says.

### 2.5 Writer of the rank log

1. **Creation** (RL10). The rank creates its rank log with `open(path, "x", encoding="utf-8")`. `path` is
   `config_dir` joined with `rank_log_name(instance, rank)` of
   [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases), where `rank` is
   `int(LOCAL_RANK)`.
   1. The mode `"x"` fails if the file exists, which RL10 makes an error. The rank then writes nothing into the file,
      prints the reason to stderr and ends with code 1 (section 2.7). The instance ends as a crash (TD120.2). Reason: the file
      belongs to another writer. PI60.2.3 deletes the configuration directory before a fresh run, so only a parallel
      session (FD10) or a defect of the harness can leave the file. The launcher then appends its records of TD120 to
      that file. The user is responsible for parallel sessions (FD10).
   2. Every other error of `open()` has the same effect.
2. **Records.** The writer has two methods that write a record. `start_phase(name)` writes the record
   `phase=<name>` (RL20) and tells the writer the current phase. `write(fields)` writes a record from the fields that it
   gets. The writer does not read the values of the fields to find the phase. For each record, the writer:
   1. adds the timestamp in UTC, in the ISO 8601 format `YYYY-MM-DDThh:mm:ssZ` (RL10). [files.md](files.md) names the
      field;
   2. in phase=run, adds `duration_excluded` (item 4);
   3. encodes the record as one line with the encoding of [files.md](files.md), writes the line with its `\n`, and
      calls `flush()` (RL10).

   The file stays open until the rank ends. The writer never reads, changes or deletes a line (RL10).
3. **No `os.fsync()`.** Reason: the launcher and the pytest part read the file through the same kernel, which shows
   them the flushed data at once. `fsync()` helps only when the machine crashes, and the harness does not handle a
   crash of the machine.
4. **`duration_excluded`** (RL70). The writer keeps the counter in seconds, as a `float` measured with
   `time.monotonic()`.
   1. `start_phase("run")` sets the counter to 0, and its record has `duration_excluded=0`.
   2. Each later record of phase=run has the current value. The records of the other phases have no such field.
   3. The context manager `excluded()` of the writer adds the duration of its block to the counter, in a `finally`
      clause, so also when the block raises. Nested blocks count once: only the outermost block adds its duration.
      Outside phase=run, `excluded()` adds nothing. Section 5 tells which code runs inside `excluded()`.
5. The writer does not check the rules of HLS30. Reason: such a check could raise inside `call_started()`, which must
   not raise ([component_paths.md](component_paths.md), section 5.5). The tests of the harness check the records.
6. **Errors.** The writer accepts only field values that the encoding of HL160 accepts: `str`, `int`, `float`,
   `bool`, `None`, and `list`, `tuple` and `dict` of these values. If a value has another type, or `write()` or
   `flush()` of the file raises, the writer prints the reason to stderr and ends the rank with code 1 at once
   (`end_rank(1)`, section 2.7), without a further record. The top level of section 2.7 prints the traceback of an
   exception before it writes the record `exception=`, so this end does not lose the traceback. The instance ends as a crash (TD120.2). Reasons: a rank log
   that lost a record misleads the launcher and the pytest part, and the writer runs inside `call_started()`, which
   must not raise ([component_paths.md](component_paths.md), section 5.5).

### 2.6 Start, records and end

1. **Order.** `main()` of `instance_rank.py` does these steps:
   1. It reads the rank input with `RankInput.from_json()`, and the environment, also `XDITTEST_RUNNER_FACTORY` as a
      string (section 2.2).
   2. It creates its rank log (section 2.5) and writes `started=true world_size=<W>`, where W is
      `int(LOCAL_WORLD_SIZE)` (RL30).
   3. If `XDITTEST_RUNNER_FACTORY` is set, it writes `runner_factory=<value>` (section 2.2.6).
   4. It runs phase=initialization (section 3). `process_setup()` is the first step of this phase. Directly after
      `process_setup()`, the rank enters `torch.inference_mode()`, as `main()` of the xDiT runner runs inside it
      ([runner.py:217-219](../../../xfuser/runner.py#L217-L219)). The block stays until the rank ends, so the pipeline
      run, the replays with the reads and the casts of RL100 step 2, and the cleanup run inside it (RL90). Reason: `run()` of the model also runs under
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
   | `status=UNSUPPORTED reason=<reasons>` | The end of the support check, if it found a reason (section 3.4). | RL40, TD200 |
   | `exception=<type>: <message> traceback=<text>` | An exception ends the rank (section 2.7). | HL80, IA80 |
   | `finished=true` | After phase=cleanup (section 8). | RL130 |

### 2.7 End of the rank, exceptions and exit codes

1. **End of the rank.** Every end of the rank goes through `end_rank(code)` of `rank_log.py`. It closes the rank log
   if it is open, flushes `sys.stdout` and `sys.stderr`, and calls `os._exit(code)`. `end_rank()` never raises: it
   ignores the errors of the close and of the flushes, so that `os._exit()` always runs. `main()` returns its exit code,
   and the top level of `instance_rank.py` gives it to `end_rank()`. The ends that the rank program intends, for
   example the instance-level UNSUPPORTED (section 3.4) and the end after `finished=true` (section 8), return from
   `main()` and raise no exception.
   1. Reason for `os._exit()`: it skips the shutdown of the interpreter, with its exit handlers and finalizers. While
      the process group is live and other ranks wait in a collective, this shutdown can block (assumption, not verified
      by a run). The instance would then end as a hang after a deadline, not as a crash. After `finished=true`,
      `cleanup()` has already released the resources (section 8).
2. **Exceptions.** The top level catches every `BaseException` that leaves `main()`, also `SystemExit` and
   `KeyboardInterrupt`. The rank prints the traceback to stderr. Then, if the rank log is open, it writes the record
   `exception=<type>: <message> traceback=<text>`, without `case=` and without `status=` (HL80, HLS30). Then it calls
   `end_rank(1)`. If the write fails, the writer ends the rank (section 2.5.6), and the traceback is already on
   stderr.
3. **Exit codes.** The exit code is 0 only after `finished=true`. Every other end of the rank has the exit code 1.
   Examples:
   1. the instance-level UNSUPPORTED (RL40, section 3.4);
   2. an exception that ends the rank, also `SystemExit(0)`. For example, the flag `--help` makes argparse print the
      help and raise `SystemExit(0)`. The launcher parses the flags first and stops on `--help` (HL120), so only a
      rank that gets its flags without the launcher, for example in a test of the harness, sees it;
   3. the end at once of RL65.2 (sections 5 and 7);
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
   in CPU mode: it uses no device and makes no CUDA call. Otherwise, it uses the device that the runner sets for the
   rank. The rank decides the mode once, when phase=loading ends, because the contract of the runner initializes the
   process group by then (section 2.2.6.1.3), and keeps it until the end.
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
3. **The steps and the values that depend on the device.** `harness/device.py` gives them, and sections 5 and 7 use them:
   1. the stream synchronization directly after a call (RL65.1), and the stream synchronizations of RL100 steps 3
      and 5;
   2. the synchronization of the device after an exception of a call (RL65.2);
   3. the save and the restore of the random-number states (IA20, RL100 step 4): the CPU state and, outside CPU mode,
      the CUDA state of the device of the rank;
   4. the alignment that the allocator of a device guarantees for the data pointer of a storage (FD30.4): 64 bytes for
      a `cpu` device (`gAlignment` in `c10/core/alignment.h`) and 512 bytes for a `cuda` device. The caching allocator
      rounds the size of each block up to a multiple of `kMinBlockSize`, 512 (`c10/core/AllocatorConfig.h`,
      `round_size()` in `c10/cuda/CUDACachingAllocator.cpp`; torch 2.13), so the blocks of a segment start at
      multiples of 512 bytes from the start of the segment. The code does not show that a segment starts at such an
      address. A probe with ROCm found the data pointers of its storages 0 modulo 512, before and after
      `torch.load()`.

   In CPU mode, items 3.1 and 3.2 do nothing, and item 3.3 uses only the CPU state (HL140). Item 3.4 depends on the
   device of each tensor, not on the mode. The barriers of RL100 work with `gloo`. The placement of the inputs of a replay
   on a device needs no step of this module: `torch.load()` puts each tensor on the device of the run (FD30.1), and rank r of A and rank r of B
   use the same device, because the xDiT runner selects the device of a rank by its local rank
   ([parallel_state.py:258-271](../../../xfuser/core/distributed/parallel_state.py#L258-L271)).

## 3. phase=initialization

The rank writes `phase=initialization` and does the steps of this section in this order. TD100.4 (the field
`since_last_record`) is the deadline of this phase.

### 3.1 Process setup

1. The rank calls `process_setup()` (section 2.4). Before this call, the rank program has imported no module that
   imports torch or xfuser (section 2.3.3).
2. Then the rank enters `torch.inference_mode()` (section 2.6.1.4). Through `xdit_runner.py`, it calls
   `setup_logging()` of the xDiT runner, as `main()` does ([runner.py:197](../../../xfuser/runner.py#L197-L197)).
3. Then it gets the factory of the runner with `load_factory()` of `xdit_runner.py` (section 2.2.6.2).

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

### 3.3 Build of the runner

1. `build_runner(namespace, factory)` of `xdit_runner.py` calls `factory(vars(namespace))` with the factory of
   section 3.1.3, as `main()` calls `xFuserModelRunner(args)`
   ([runner.py:200-201](../../../xfuser/runner.py#L200-L201)). Then it calls `runner.print_args(vars(namespace))`, as
   `main()` does ([runner.py:202](../../../xfuser/runner.py#L202-L202)). `print_args()` logs only from the last rank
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
3. **N** (HL120). xDiT checks that N matches the parallel degrees. `create_config()` sets `dit_parallel_size` to the
   world size if `--dit_parallel_size` is 0 (the default), and otherwise asserts that it is equal to the world size
   ([args.py:1904-1908](../../../xfuser/config/args.py#L1904-L1908)). Then the parallel configurations
   check their degrees against it: `DataParallelConfig`
   ([config.py:140-145](../../../xfuser/config/config.py#L140-L145)), `TensorParallelConfig`
   ([config.py:183](../../../xfuser/config/config.py#L183-L183)), `FullyShardConfig`
   ([config.py:194-196](../../../xfuser/config/config.py#L194-L196)), `PipeFusionParallelConfig`
   ([config.py:217-218](../../../xfuser/config/config.py#L217-L218)), and `ParallelConfig`, which requires that the
   product of the degrees is equal to the world size ([config.py:254-264](../../../xfuser/config/config.py#L254-L264)).
   The `AssertionError` or `ValueError` ends the rank (section 2.7), so the instance ends as a crash (IA80). The
   harness has no check of its own (HL120).
   1. **`PYTHONOPTIMIZE`.** Most of these checks are `assert` statements. Python removes them when `PYTHONOPTIMIZE`
      has a non-empty value other than the integer 0. torchrun gives the environment to the ranks. Thus the launcher
      stops with an error of the launcher (TD140) when `PYTHONOPTIMIZE` has any non-empty value in its environment, and
      the message names the variable and these checks ([processes.md](processes.md)). The check rejects also the value
      `0`, because one rule for all non-empty values is simpler. The option `-O` of the launcher needs no check:
      torchrun starts the ranks without it.
4. **Reason for the build in phase=initialization.** The support check needs the defaults that the constructor of the
   model applies (item 2.4) for the conditions of version 1 in [unsupported.md](unsupported.md). Example: FastH3 sets
   the default attention backend `TRITON_VSA_H3`
   ([minimax_h3.py:1102](../../../xfuser/model_executor/models/runner_models/minimax_h3.py#L1102-L1102)). TD200
   requires its check after the parser of xDiT applies its defaults, and a check after the build meets this too.
   xDiT also separates the build, which validates the configuration and initializes the distributed state, from
   `initialize()`, which loads the weights ([runner.py:78-83](../../../xfuser/runner.py#L78-L83)). Costs:
   1. A configuration that is UNSUPPORTED also loads the runtime and initializes the distributed environment.
   2. The build can reject a configuration of TD200 before the check, for example step caching on a model without
      this capability ([base_model.py:899-901](../../../xfuser/model_executor/models/runner_models/base_model.py#L899-L901)).
      The rank then ends with an exception, and the instance ends as a crash (IA80), not as UNSUPPORTED. The user is
      responsible for a configuration that xDiT itself rejects (TD200).

### 3.4 Support check

1. After the build, the rank calls `support_facts(runner)` of `xdit_runner.py` and then
   `unsupported_reasons(runner.config, facts, actual, expected, expected_fields)` of `support.py`. `facts` is the
   result of `support_facts()`, `actual` is `vars()` of the parse of the runner flags (section 3.2), `expected` is
   `vars()` of the parse of `expected_flags` (item 3), and `expected_fields` comes from the rank input (section 2.2).
   Then the rank adds the reasons that `support_reasons(runner.config)` returns (section 2.4).
2. **Conditions.** [unsupported.md](unsupported.md) lists the conditions: the conditions of TD200 (step caching,
   hybrid schedules and `profile`), and the other conditions of version 1.
   1. The check reads `runner.config`: the `xFuserArgs` object after `__post_init__()`, after `create_config()`, and
      after the constructor of the model (section 3.3.2). `create_config()` sets fields such as `world_size`
      ([args.py:1902-1905](../../../xfuser/config/args.py#L1902-L1905)). The constructor applies the defaults of the
      model, and the `_customize_settings()` method of a model can change more fields
      ([base_model.py:454](../../../xfuser/model_executor/models/runner_models/base_model.py#L454-L454)).
   2. A condition that needs more than the fields of `runner.config`, for example the sparsity that the `Spec` of a
      selected attention backend declares, reads a fact that `support_facts()` gives. `support_facts()` imports the
      xDiT modules that it needs, so `support.py` stays a pure function without imports of torch or xfuser (section
      2.3).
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
4. **Record.** If the check found at least one reason, the rank writes one instance-level record
   `status=UNSUPPORTED reason=<reasons>`, with all reasons joined by `; `, and `main()` returns 1 (RL40, section 2.7).
   Reasons for one record with all reasons: the user can fix all of them at once, and TD120.1 copies the reason of one
   record to the cases. All ranks have the same settings, so each rank that gets this far writes the same record.

## 4. phase=loading

1. The rank writes `phase=loading` (RL20). The deadline is `loading` (TD100.1, TD100.2).
2. `load_model()` of `xdit_runner.py` does what `main()` does
   ([runner.py:204-205](../../../xfuser/runner.py#L204-L205)): `input_args = runner.preprocess_args(vars(namespace))`
   and `runner.initialize(input_args)`. `initialize()` ([runner.py:107-120](../../../xfuser/runner.py#L107-L120))
   calls `initialize()` of the runner model object, which loads the pipeline with its weights
   ([base_model.py:518-538](../../../xfuser/model_executor/models/runner_models/base_model.py#L518-L538)). The rank
   keeps `input_args` for `runner.run(input_args)` in phase=run.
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

1. **Barrier.** After its last record of phase=replay, in B also after the deletions of RL120, the rank leaves the
   context manager of `run_to_replay_context()` (section 2.4). Then it waits in `torch.distributed.barrier()` for all
   ranks of the instance (RL125). The rank is still in phase=replay, so TD100.4 (`since_last_record`) applies while it
   waits. Then it writes `phase=cleanup` (RL125). The deadline is `cleanup` (TD100.1, TD100.2).
   1. Reason for the barrier: without it, a crash or an exit of one rank in the cleanup can make torchrun stop
      another rank before that rank logs its last status of phase=replay. RL100 step 5 is the last barrier of a call,
      and the statuses of steps 6 and 7 and CALL_A_NOT_DUMPED come after it. The call of the stopped rank would then
      get CRASHED, or its case FAILED_TO_START (TD120.2), although the call did nothing wrong.
   2. Reason for the barrier before `phase=cleanup`: if a rank hangs in its last step of phase=replay, the other ranks
      wait under TD100.4. The launcher then gives HANGED to the open call of the rank that hangs, and the reason of the
      instance-level HANGED does not name the deadline `cleanup`.
   3. The barrier is outside the context manager of `run_to_replay_context()`, so the dtype audit of B (IB30) does
      not see the tensors of the barrier.
2. The rank calls `runner.cleanup()`, as `main()` does at its end
   ([runner.py:214](../../../xfuser/runner.py#L214-L214)). `cleanup()` resets the compiler, synchronizes the device,
   deletes the reference of the runner to the pipeline, releases the device caches, and destroys the distributed
   state ([runner.py:154-164](../../../xfuser/runner.py#L154-L164)). The modules of the pipeline stay in memory,
   because the tables of the rank keep strong references to the objects of the listed paths, and the interceptions
   stay installed until the rank ends ([component_paths.md](component_paths.md), sections 3.3 and 5.1). This is
   harmless, because the process ends next.
3. Then the rank writes `finished=true` (RL130), and `main()` returns 0. `end_rank(0)` closes the rank log and ends
   the process (section 2.7).
4. **A crash or a hang in the cleanup.** The barrier of item 1 makes sure that each rank has written all its records
   of phase=replay before any rank starts the cleanup. At that time, no call of a rank is pending, and the rank has
   no open call from the rank program:
   1. each call that a rank dumped gets a settled status in phase=after_run or in phase=replay: CASE_CALLS_MISMATCH
      (RL80), or a status of the fidelity check in A, or in B a status of the replay of the inputs of A or
      CALL_A_NOT_DUMPED (RL100);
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
