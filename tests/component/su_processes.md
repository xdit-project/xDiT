# Handover for the specification update

See [spec_update.md](spec_update.md)

## processes.md

Coverage: [requirements_HL.md](_specification/requirements_HL.md): HL120, HL130 (the child processes), [requirements_TD.md](_specification/requirements_TD.md): TD100 (the enforcement), TD110, TD120, TD125, TD130, TD140, TD150, [requirements_RL.md](_specification/requirements_RL.md): RL10
(what the launcher does with the rank logs), RL70 (how the launcher computes the duration).

1. [processes.md](_specification/processes.md): 1.4: N and the torchrun options follow HL120 (item: 9). The xDiT guard handles a mismatch of N with the
   parallel degrees ([instance_a_3_3.md](_specification/instance_a_3_3.md): 3.3.3).
2. processes.md: 3.1: `conftest.py` sets `HSA_DISABLE_COREDUMP_ON_EXCEPTION`. TD130: the launcher sets it when it is
   not defined. For B, the launcher also sets `PYTORCH_ALLOC_CONF=expandable_segments:True` when none of
   `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_HIP_ALLOC_CONF` is defined.
3. processes.md: 4: the deadlines follow TD100 (phases, calls, time since the last record) and `duration_excluded` (RL70).
4. processes.md: 5: progress files. Use the rank logs (RL10, RL20).
5. processes.md: 6: every exception ends the instance as ERROR. [requirements_IA.md](_specification/requirements_IA.md): IA80, RL60 and RL65: an exception of a call is a status of
   the call. Other exceptions end the instance as a crash. [instance_a_2_7.md](_specification/instance_a_2_7.md): 2.7 describes the exceptions and the
   exit codes of a rank; processes.md: 6 refers to it.
6. processes.md: 2, 7: the attribution follows TD120 and TD125. The processing after the end follows RL10 (world sizes,
   created logs, `started=false`), TD140 and TD150.
7. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of [index.md](_specification/index.md): 3.
8. `harness.Deadlines` ([test_definition_6.md](_specification/test_definition_6.md): 6) has the fields `loading`, `run`, `after_run`, `cleanup`, `call` and `since_last_record`, with separate
   values for A and B. The decorator checks `num_gpus` during collection ([test_definition_3_1.md](_specification/test_definition_3_1.md): 3.1.4.5), so
   the launcher gets it absent, `None`, or a positive `int`. Mark the option `--nproc_per_node=<num_gpus>` as **Shared
   with CI** ([future_work/ci_refactoring.md](_specification/future_work/ci_refactoring.md): 2.5).
9. The launcher steps of HL120 (test_definition_3_1.md: 3.1.4.3, 3.1.5.5, 3.1.6-3.1.7):
   1. The xDiT settings of an instance go from the configuration fixture to the launcher as strict JSON
      (`allow_nan=False`, HL160, no float-string decoding; User's decision). The decorator permits only JSON types and
      finite floats in `args`, `tags`, `entrypoint` and `revision` (test_definition_3_1.md: 3.1.4.3, 3.1.4.6).
   2. The launcher builds the arguments of `xdit` with the shared flag builder: `--nproc_per_node=<num_gpus>` if the
      field is set, then the flags of TD50. Mark the flag builder **Shared with CI**
      (future_work/ci_refactoring.md: 2.4-2.5).
   3. Then it runs the steps of `main()` of `xfuser/cli.py`
      ([cli.py:181-197](../../../xDiT/xfuser/cli.py#L181-L197)) with the functions of `cli.py`:
      `_launcher_parser().parse_args()`, `extract_torchrun_args()`, `_shortened_launcher_flag()`, and
      `get_nproc_per_node()` if no argument sets `--nproc_per_node`. `extract_torchrun_args()` keeps the last value
      of an option ([cli.py:114-141](../../../xDiT/xfuser/cli.py#L114-L141)), so an `args` key `nproc_per_node`
      overrides `num_gpus`.
   4. Mark these lines of the launcher as a copy of the order of the steps of `main()`. The refactor of `cli.py`
      removes the copy ([su_future_work_index.md](su_future_work_index.md): 12).
   5. The checks of the harness (HL120): N is `int()` of the last value of `--nproc_per_node` and is at least 1,
      `int()` of the value of `--nnodes` is 1, and `int()` of the value of `--node_rank` is 0.
      The strings that torchrun maps to a device count, for example `auto`, `cpu`, `gpu` and `xpu`
      (`determine_local_world_size()` of `torch.distributed.run`, torch 2.13), are errors.
   6. Every error of these steps is a launcher failure (TD140), also the `SystemExit` of a parse error, and the
      `SystemExit(0)` of `help: true` in `args`. Its message must reach the user.
   7. The torchrun options go to torchrun as `main()` gives them
      ([cli.py:202-213](../../../xDiT/xfuser/cli.py#L202-L213)). The runner flags go to the ranks in the rank input
      ([instance_a_2_2.md](_specification/instance_a_2_2.md): 2.2).
10. TD120.2.3: condition (a) names only NOT_REACHED and UNRESOLVABLE_PATH.
    CASE_CALLS_MISMATCH is a call-level status, so one case can have calls with CASE_CALLS_MISMATCH and pending calls
    at the same time. After a crash or a hang, such a case gets FAILED_TO_START when conditions (b) and (c) hold.
11. The command of the ranks: `[sys.executable, "-m", "torch.distributed.run", <the torchrun options as in
    cli.py:206-210>, "-m", "harness.instance_rank", <the $-escaped rank input>]` (instance_a_2_2.md: 2.2, [instance_a_2_3.md](_specification/instance_a_2_3.md): 2.3).
    Because `torchrun` runs `macros.substitute()` (`string.Template.safe_substitute(local_rank=...)`) on every worker
    CLI argument, the launcher escapes every `$` in the serialized rank input JSON to `$$` when building this command
    (User's decision). The launcher prints the command.
    1. If `PYTHONOPTIMIZE` is set to a non-empty value that does not parse as integer `0` in the environment of the
       launcher, the launcher fails (TD140) with a message that names the variable. Reason: the variable reaches the
       ranks through torchrun and removes the `assert` statements with which xDiT checks N (instance_a_3_3.md: 3.3.3.1). The launcher does not remove the variable (User's decision). Empty string and integer `0` are allowed
       because CPython keeps `__debug__ == True` for them, matching `PET_*` and `TORCH_FORCE_WEIGHTS_ONLY_LOAD`.
    2. A `-O` option of the Python of the launcher needs no check: torchrun starts each rank with
       `os.getenv("PYTHON_EXEC", sys.executable)` and without the options of its own interpreter
       (`torch.distributed.run`, torch 2.13).
    3. Pre-launch rank-log check (RL10, TD140; User's decision): before starting torchrun, the launcher checks that no
       `<instance>_rank_*.jsonl` file already exists in `config_dir`; if any exists, the launcher fails with a nonzero
       exit code and prints the reason to stderr (preventing stale `finished=true` or instance-level `UNSUPPORTED` logs
       from triggering TD120.3/TD120.1).
12. The launcher builds the rank input (instance_a_2_2.md: 2.2) with `RankInput.to_json()` of
    `harness/rank_input.py` (instance_a_2_3.md: 2.3), then escapes `$` to `$$` strictly on the torchrun command line.
    Define the input of the launcher: the instance, `config_dir`, the xDiT settings of the instance, `expected_flags`,
    `expected_fields`, the selected cases, the deadlines, and in B the field `reference`.
13. The exit codes and UNSUPPORTED tie-breaking. The launcher sees only the exit code of torchrun, and torchrun stops
    the other ranks when one rank fails. item: 11.3 prevents stale rank logs before launch; if a parallel session creates
    a rank log before a rank opens it, `open(path, "x")` fails and the rank exits with code 1 without writing to the
    file ([instance_a_2_5.md](_specification/instance_a_2_5.md): 2.5.1.1, instance_a_2_7.md: 2.7). For TD120.1, if multiple ranks wrote instance-level
    `status=UNSUPPORTED` with different reasons, pick the reason deterministically from the lowest-numbered rank that
    logged it ([instance_a_3_4.md](_specification/instance_a_3_4.md): 3.4.4).
14. The end of an instance:
    1. TD120.3: if each of the N rank logs has `finished=true`, the instance ended normally, also when a rank then
       exits with a nonzero code or the launcher kills it.
    2. A rank that does not exit after `finished=true` is killed after the deadline of TD100.4.
    3. The deadline `cleanup` applies to phase=cleanup (RL125, [instance_a_8.md](_specification/instance_a_8.md): 8).
    4. A phase deadline of TD100.1 and TD100.2 ends at the next `phase=` record or at `finished=true`. After
       `finished=true`, only TD100.4 applies (TD100).
    5. The barrier at the end of phase=replay (RL125, instance_a_8.md: 8.1) comes before the record
       `phase=cleanup`, so TD100.4 applies while a rank waits in it.
15. After a kill, the last line of a rank log can have no `\n`. The launcher starts its own records on a new line, and
    it does not read a line without `\n` as a record.
16. The variable `XDITTEST_RUNNER_FACTORY` goes through the launcher and torchrun to the ranks without a change
    (instance_a_2_2.md: 2.2.6).
17. torchrun reads its options also from the environment variables `PET_<option>` (the actions `env` and `check_env`
    of `torch.distributed.argparse_util`, torch 2.13). Two of them change behavior that the harness relies on:
    1. `PET_MAX_RESTARTS` greater than 0 makes torchrun restart the ranks after a failure, in place of stopping them
       (instance_a_2_7.md: 2.7.4);
    2. `PET_VIRTUAL_LOCAL_RANK` sets `LOCAL_RANK` to 0 on each rank, so all ranks use the same rank log name
       (instance_a_2_2.md: 2.2.5).

    User decisions: the launcher fails (TD140) instead of removing the variable (as for `PYTHONOPTIMIZE`, item: 11.1)
    when `PET_VIRTUAL_LOCAL_RANK` or `PET_MAX_RESTARTS` is set and `int()` does not read its value as 0. Like
    `PYTHONOPTIMIZE`, these variables allow values that `int()` reads as 0 (while rejecting empty or non-integer
    values). The message names the variable.
    torchrun reads both variables with `int()`, so it also fails on a value that `int()` rejects, but its message does
    not name the rule of the harness. Reasons: item: 17.1-17.2. Without the check of `PET_VIRTUAL_LOCAL_RANK`, all
    ranks but one fail to create the rank log, and the reason of the crash does not name the variable.
18. The launcher checks the size of the `$`-escaped rank input (item: 11): encoded as UTF-8, with its terminating NUL
    byte, it must not be longer than `MAX_ARG_STRLEN` (instance_a_2_2.md: 2.2.2; User's decision). A longer rank
    input is a launcher failure (TD140), because the start of the rank would fail with `E2BIG`.
19. N of A and of B. [requirements_IB.md](_specification/requirements_IB.md): IB10 and HL120 require the same N for A and B. Each launcher computes N from the flags of its own
    instance, and B changes only the settings of the layer of [test_definition_3_2.md](_specification/test_definition_3_2.md): 3.2.3. Recommendation: the
    launcher of B compares its N with the `world_size` of rank 0 of A, and a difference is a launcher failure
    (TD140). Ask the user.
20. xDiT initializes the default NCCL process group without a `timeout`
    ([parallel_state.py:278-283](../../../xDiT/xfuser/core/distributed/parallel_state.py#L278-L283)), so PyTorch's
    `default_pg_nccl_timeout` (10 minutes in torch 2.13) applies, and `ProcessGroupNCCL::barrier()` ignores
    `BarrierOptions.timeout`
    ([torch-nccl-barrier-timeout.md](_specification/_facts/torch-nccl-barrier-timeout.md)).
    If a barrier or collective waits longer than 10 minutes (for example under B's 20-minute `run` deadline or A's
    `duration_excluded`), the NCCL watchdog aborts waiting ranks as CRASHED instead of HANGED. Document this as a
    version-1 limitation ([instance_a_6_5.md](_specification/instance_a_6_5.md): 6.5.3; User's decision).
21. When no argument sets `--master_port`, the launcher gives torchrun the default port 29500 of `xdit`
    ([cli.py:23](../../../xDiT/xfuser/cli.py#L23-L23)). Two instances on one node at the same time collide, and
    torchrun fails. This is the responsibility of the user, as for other parallel sessions ([requirements_FD.md](_specification/requirements_FD.md): FD10; user decision,
    2026-12-07). Document it.
22. The launcher prints the reason of a nonzero exit to stderr (TD140). The configuration fixture puts it into the
    message of the error of [requirements_PM.md](_specification/requirements_PM.md): PM10.1 ([su_pytest_integration.md](su_pytest_integration.md): 10).
23. `duration_excluded` (RL70; [instance_a_5_7.md](_specification/instance_a_5_7.md): 5.7) counts only the saves of the capture. The counter grows only when a save ends, so the deadline `run` still
    applies to a rank that hangs in a save. The launcher sees the duration of a save of the inputs only in the next
    record of the rank. The deadline `call` (TD100.3) runs from ABOUT_TO_START to the record that ends the call. Thus it
    includes the saves and the synchronization of the device of RL65.1. It does not include the synchronization of
    RL65.3, which comes before ABOUT_TO_START, nor the synchronization of RL65.2, which comes after CALL_EXCEPTION
    ([instance_a_5_6.md](_specification/instance_a_5_6.md): 5.6). Describe the computation of the duration of phase=run with these facts.
24. `TORCH_FORCE_WEIGHTS_ONLY_LOAD`: if `forced_weights_only_value(os.environ)` of `harness/weights_only_env.py`
    ([instance_a_7_4.md](_specification/instance_a_7_4.md): 7.4.5) returns a value, the
    launcher fails (TD140) with a message that names the variable and its value (user decision, 2026-12-09). Reason:
    torch then reads the data files with `weights_only=True`
    ([serialization.py:1479-1494](../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1479-L1494),
    torch 2.13), so the reads of phase=replay can fail with FIDELITY_READ_FAILED or REPLAY_READ_FAILED after a full run
    of the instance. Unlike `PYTHONOPTIMIZE` (item: 11.1), the launcher rejects only the values that torch reads as true:
    `1`, `y`, `yes` and `true`, also with upper-case letters.
25. phase=after_run ends with a barrier of all ranks before `phase=replay`, still under the `after_run` deadline
    (RL80, RL90; [instance_a_6.md](_specification/instance_a_6.md): 6; User's decision). phase=replay has no phase deadline (TD100.1, TD100.2). The
    deadline `call` (TD100.3) runs from PRE_FIDELITY or PRE_REPLAY to the record that ends the procedure of the call.
    TD100.4 applies to all other steps, also to the synchronization of RL65.2 and the barriers of RL100.3 and RL100.5
    after a failure status, to CALL_A_NOT_APPROPRIATE and to the deletions of RL120
    ([instance_a_7.md](_specification/instance_a_7.md): 7). Describe the enforcement of
    the deadlines in phase=after_run and phase=replay with these facts.
