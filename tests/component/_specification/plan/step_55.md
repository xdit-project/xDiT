# Step 55: Launcher pre-flight checks and environment

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `code`. Implement the work of the launcher before torchrun starts: the checks of the
   environment, the check for rank logs that exist, the environment of TD130 ([requirements_TD.md](../requirements_TD.md)), the steps of HL120 ([requirements_HL.md](../requirements_HL.md)) that give the
   torchrun options, N and the runner flags, and the size check of the rank input.
2. **Prerequisites.** Steps 05 (`ci_shared.py`), 13 (E13.6), 14 (`RankInput`, `weights_only_env.py`), 23 (E23.6),
   29 (command builder), 32 (E32.5), 52 (E52.1, E52.5, E52.7, Q55.1, Q55.2). Step 37 (reader), if the location of
   E32.5 gives the launcher of B the check of N against A.
3. **Target files.**
   1. `xDiT/tests/component/harness/launcher_preflight.py` (suggested).
   2. `<harness tests>/test_launcher_preflight.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL120, HL160, TD50, TD130, TD140, RL10 ([requirements_RL.md](../requirements_RL.md)).
   2. Up-to-date specification: [index.md](../index.md) section 4.4.1;
      [test_definition_1.md](../test_definition_1.md): 1.9.6 and [test_definition_3_1.md](../test_definition_3_1.md): 3.1.4.5, 3.1.5.5, 3.1.6-3.1.7;
      [instance_a.md](../instance_a.md) sections 2.2.1-2.2.3, 2.2.6, 2.5.1, 3.3.3.1 and 7.4.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 1, 2, 8, 9, 11, 12, 16-19, 21, 24;
      `xdit_changes.md`: 4, 6; `harness_tests.md (new file)`: 12, 13, 18).
   4. Facts and notes: [torchrun-macros-substitute.md](../_facts/torchrun-macros-substitute.md);
      [ci_refactoring.md](../future_work/ci_refactoring.md) section 2.5.
   5. xDiT code: [cli.py:181-197](../../../../xfuser/cli.py#L181-L197).
   6. The locations of E52.1, E52.5 and E52.7 in the table of Step 52, of E13.6 in the table of Step 13, of E23.6
      in the table of Step 23, and of E32.5 in the table of Step 32.
5. **Answers to single-step questions.**
   1. Q55.1: not answered (asked in Step 52).
   2. Q55.2: not answered (asked in Step 52).
6. **Scope and key invariants.**
   1. **Order.** The checks and steps run in the order of [index.md](../index.md) section 4.4.1. An error ends the
      launcher with a nonzero exit code and a reason (TD140). This step reports each error with its reason to its
      caller; Step 58 maps it to the exit code (E52.5) and the reason channel (E52.7).
   2. **`PYTHONOPTIMIZE`.** The launcher fails when the variable has a non-empty value that `int()` does not read
      as 0. Unset, empty and integer 0 pass ([index.md](../index.md) section 4.4.1;
      [spec_update.md](../../spec_update.md) `processes.md`: 11.1). The message names the variable and the checks
      of N that the variable removes ([instance_a.md](../instance_a.md) section 3.3.3.1). The launcher does not
      remove the variable. A `-O` option of the Python of the launcher needs no check
      ([spec_update.md](../../spec_update.md) `processes.md`: 11.2). Q55.2 can add a rule.
   3. **`PET_VIRTUAL_LOCAL_RANK` and `PET_MAX_RESTARTS`.** The launcher fails when one of them is set and `int()`
      does not read its value as 0. Empty and non-integer values fail. The message names the variable
      ([spec_update.md](../../spec_update.md) `processes.md`: 17).
   4. **`TORCH_FORCE_WEIGHTS_ONLY_LOAD`.** The launcher fails when `forced_weights_only_value(os.environ)` of
      `harness/weights_only_env.py` returns a value. The message names the variable and its value
      ([instance_a.md](../instance_a.md) section 7.4.5; [spec_update.md](../../spec_update.md) `processes.md`:
      24).
   5. **Rank logs that exist.** The launcher fails when a file with a name of the pattern
      `<instance>_rank_*.jsonl` exists in `config_dir` (RL10; [instance_a.md](../instance_a.md) section 2.5.1;
      [spec_update.md](../../spec_update.md) `processes.md`: 11.3). The test is the glob pattern on the basenames.
      `parse_rank_log_name()` of [Appendix A](../requirements_appendix_a.md) is not the test: it rejects names that
      the pattern matches, for example `A_rank_01.jsonl`. Its docstring names it as the filter of the launcher;
      E52.5.1.7 holds this conflict, and this step follows the location of E52.5 if that location changes the
      rule. Glob characters in the path of `config_dir` have no effect on the match. The rank logs of the other
      instance and the data files do not match.
   6. **Environment (TD130).** If `HSA_DISABLE_COREDUMP_ON_EXCEPTION` is not defined, the launcher sets it to `1`
      for itself and its child processes. For B only, if none of `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF` and
      `PYTORCH_HIP_ALLOC_CONF` is defined, the launcher sets `PYTORCH_ALLOC_CONF=expandable_segments:True`.
      `XDITTEST_RUNNER_FACTORY` passes without a change ([instance_a.md](../instance_a.md) section 2.2.6;
      [spec_update.md](../../spec_update.md) `processes.md`: 16).
   7. **Arguments of `xdit` (HL120, TD50).** The function of `harness/ci_shared.py` (Step 05) gives the arguments:
      `--nproc_per_node=<num_gpus>` if the field is set, then the flags of TD50
      (test_definition_3_1.md: 3.1.5.5, 3.1.6).
   8. **Steps of `xdit` (HL120).** The launcher runs the steps of `main()` of `xfuser/cli.py`
      ([cli.py:181-197](../../../../xfuser/cli.py#L181-L197)) in the same order, with the functions of `cli.py`:
      `_launcher_parser().parse_args()`, `extract_torchrun_args()`, `_shortened_launcher_flag()`, and
      `get_nproc_per_node()` if no argument sets `--nproc_per_node`
      ([spec_update.md](../../spec_update.md) `processes.md`: 9.3). A comment marks these lines as a copy of the
      order of the steps of `main()` ([spec_update.md](../../spec_update.md) `processes.md`: 9.4;
      [ci_refactoring.md](../future_work/ci_refactoring.md) section 2.5.2). The launcher does not change `cli.py`
      (HL90; [spec_update.md](../../spec_update.md) `xdit_changes.md`: 6).
   9. **Errors of these steps.** Each one is a launcher failure (HL120; [spec_update.md](../../spec_update.md)
      `processes.md`: 9.6):
      1. a `SystemExit` of the parser, also with code 0 for `help: true` in `args`;
      2. a result of `_shortened_launcher_flag()` that is not `None`. `main()` calls `parser.error()` for it
         ([cli.py:186-189](../../../../xfuser/cli.py#L186-L189)); the function itself only returns the value;
      3. a `ValueError` of `get_nproc_per_node()`. `main()` calls `sys.exit()` for it
         ([cli.py:192-196](../../../../xfuser/cli.py#L192-L196)).
   10. **Checks of the harness (HL120).** N is `int()` of the last value of `--nproc_per_node`, and N is at least 1.
       A value that `int()` rejects, for example `auto`, `gpu`, `cpu` or `xpu`, is an error. `int()` of the value of
       `--nnodes` is 1, and `int()` of the value of `--node_rank` is 0
       ([spec_update.md](../../spec_update.md) `processes.md`: 9.5).
   11. **Results.** The torchrun options as `main()` gives them
       ([cli.py:206-210](../../../../xfuser/cli.py#L206-L210)), N, and the runner flags. When no argument sets
       `--master_port`, torchrun gets the default port 29500 of `xdit`
       ([spec_update.md](../../spec_update.md) `processes.md`: 21).
   12. **Rank input.** The launcher builds the `RankInput` (Step 14) from its input and the runner flags, serializes
       it with `RankInput.to_json()`, and gets the torchrun command from the builder of Step 29
       ([instance_a.md](../instance_a.md) sections 2.2.1-2.2.3; [spec_update.md](../../spec_update.md)
       `processes.md`: 11, 12). An exception of a check of `RankInput` (the location of E13.6 gives the types) is an
       error of this step, with the result that the location of E52.1 gives for a failed check of the launcher
       input.
   13. **Size check.** The launcher fails when the UTF-8 encoding of the `$`-escaped rank input has
       `os.sysconf("SC_PAGE_SIZE") * 32` bytes or more ([instance_a.md](../instance_a.md) section 2.2.2;
       [spec_update.md](../../spec_update.md) `processes.md`: 18).
   14. **N of A and B.** IB10 ([requirements_IB.md](../requirements_IB.md)) and HL120 require the same N for A and B. The location of E32.5 says where the check
       is. If it gives the check to the launcher of B, this step compares N with the `world_size` of rank 0 of A,
       read with the reader of Step 37, and a difference is a launcher failure
       ([spec_update.md](../../spec_update.md) `processes.md`: 19).
   15. Implementation need: the functions of this step get the instance, `config_dir`, the xDiT settings and the
       environment mapping as arguments. Rationale: the unit tests then need no launcher process and no transport
       of E52.1.
   16. Not in this step: the decode of the launcher input, the start of torchrun and the import path of the ranks
       (Step 58; E01.1); the torchrun argv, the `$` escape and the printed command (Step 29).
7. **Estimated production code lines.** About 125.
8. **Required tests.**
   1. The environment checks ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 18):
      `PYTHONOPTIMIZE` unset, empty and `0` pass, and `1` and `abc` fail; `PET_VIRTUAL_LOCAL_RANK` and
      `PET_MAX_RESTARTS` with `0` pass, and `1`, an empty value and `abc` fail; `TORCH_FORCE_WEIGHTS_ONLY_LOAD` with
      `1`, `Y`, `yes` and `TRUE` fails, and `0` and an empty value pass. Each message names its variable.
   2. TD130: each variable is set when it is not defined and kept when it is defined, for A and for B; A does not
      set `PYTORCH_ALLOC_CONF`. The test gives its own environment mapping, because
      [conftest.py](../../../conftest.py) sets `HSA_DISABLE_COREDUMP_ON_EXCEPTION` for the pytest process.
   3. Rank logs that exist: `A_rank_0.jsonl`, `A_rank_01.jsonl` and `A_rank_x.jsonl` stop A; the rank logs of B and
      the data files of A do not stop A; a `config_dir` whose path has the characters `[` and `]`.
   4. The steps of HL120 ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 13): `nproc_per_node` in
      `args` together with `num_gpus` (the value in `args` wins); `nproc_per_node: auto`; `nnodes: 2`;
      `node_rank: 1`; a shortened option, for example `nnode`; a flag error; `help: true`; N from
      `get_nproc_per_node()` when no argument sets it; a `ValueError` of `get_nproc_per_node()`.
   5. The torchrun options with their defaults, and `master_port` from `args`.
   6. The size check: a rank input one byte below the limit passes, and one at the limit fails; an input whose `$`
      characters cross the limit only after the escape fails.
   7. If item 6.14 applies: equal N passes, and a different N fails.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_launcher_preflight.py`, from the directory and with the import
      mechanism of E01.1.
   2. Checklist: the answers of Q55.1 and Q55.2 are in item 5 and in the code; the check of item 6.5 uses the glob
      pattern, unless the location of E52.5 says otherwise; the copy of the order of `main()` has its mark; the
      three error kinds of item 6.9 are launcher failures; `RankInput.to_json()` stays without the escape; no second
      flag builder exists outside `harness/ci_shared.py`.
