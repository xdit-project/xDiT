# Handover for the specification update

See [spec_update.md](spec_update.md)

## future_work/index.md

Coverage: [requirements_UC.md](_specification/requirements_UC.md): UC11, [requirements_HL.md](_specification/requirements_HL.md): HL100 (the harness code that benchmarks will use), the limitations of version 1 that the
requirements accept.

1. [future_work/index.md](_specification/future_work/index.md): 1.1 refers to `../index.md` section 3.1. The building principle is now in [index.md](_specification/index.md): 2.1.
2. future_work/index.md: 2.5: "After a failure of A, B does not start". [requirements_TD.md](_specification/requirements_TD.md): TD115: B runs when at least one call on any rank of A has
   DUMPED.
3. future_work/index.md: 2.7: the determinism policy and `instance_a.md` section 4.3. Use the fidelity check override flag ([requirements_IA.md](_specification/requirements_IA.md): IA50)
   and the one fidelity check replay of [requirements_RL.md](_specification/requirements_RL.md): RL100
   ([instance_a_7.md](_specification/instance_a_7.md): 7).
4. future_work/index.md: 2.16: the safety guards of [files.md](_specification/files.md): 6, and the cleaning "only when every recorded case passed".
   Use [requirements_PI.md](_specification/requirements_PI.md): PI40 and PI60. There is no lock ([requirements_FD.md](_specification/requirements_FD.md): FD10).
5. future_work/index.md: 2.19: ERROR_B does not exist. An exception during the initialization ends B as a crash (IA80, TD120).
6. future_work/index.md: 2.4: B has the default `sdpa_efficient` ([requirements_IB.md](_specification/requirements_IB.md): IB80). Check the motivation of the item again.
7. Add items for the limitations that have no item yet: components that run on some ranks only (HL10), several nodes
   (HL120), the same replay lists that do not guarantee the same code in the calls (RL80), a case that gets
   CASE_CALLS_MISMATCH only because another rank has a call of another case as its current call (RL80, HL50),
   general protection of B against lossy features (IB15),
   recorded warnings of the dtype audit (IB30), deadlines that include file operations (TD100.3, RL70),
   failures on some ranks during the replays (RL100), the storage sharing between the inputs and objects that are not
   inputs (FD30.7), the restore of objects of the model by reference, for example the module that a diffusers attention
   processor gets as `attn` (FD30.3),    the other types of the inputs that FD30.3 does not permit ([unsupported.md](_specification/unsupported.md): 2), an exact restore of the memory
   sharing of FD30.5 (views of one storage with different dtypes, and storages that overlap), the 10-minute default
   NCCL process-group timeout ceiling on harness barriers ([instance_a_6_5.md](_specification/instance_a_6_5.md): 6.5.3; User's decision), autograd mode
   changes inside `run()` and inference-tensor mutation during replay ([instance_a_7_8.md](_specification/instance_a_7_8.md): 7.8.4), the RL65 device
   synchronization limitation (point-to-point communication deadlock and out-of-stream SDMA peer copies; [instance_a_5_6.md](_specification/instance_a_5_6.md): 5.6.1), and the module that raises again the exception that its caller
   handles ([component_paths_5.md](_specification/component_paths_5.md): 5.2.6). A
   possible solution for the last one: the pre-hook also stores the `__traceback__` of the exception. A probe with
   torch 2.13 and Python 3.12 showed that a raise inside the module replaces this object, and that a module that
   returns keeps it. This changes [requirements_CP.md](_specification/requirements_CP.md): CP85.1.2. Check each against the existing items first. index.md: 2.3.12 says
   that this file lists the future work for the limitations of version 1.
   After you add the items of the limitations of RL80 and the NCCL timeout, link them from
   instance_a_6_5.md: 6.5. After you add the items of
   the failures on some ranks during the replays (RL100), storage sharing of FD30.7, and autograd mode (instance_a_7_8.md: 7.8.4),
   link them from instance_a_7_8.md: 7.8.
8. future_work/index.md: 2.20: name the harness code that benchmarks will use (HL100), for example the model build (TD50, HL20),
   the path resolution and interception (CP10-CP140), and the serialization and comparison of data files (FD30). The
   path code is in the modules `harness/component_paths.py` and `harness/call_tracking.py`
   ([component_paths_1.md](_specification/component_paths_1.md): 1.4). The model build
   is in `harness/xdit_runner.py`, the support check in `harness/support.py`, and the data files, device helpers,
   weights-only helper, and `compare_outputs()` in `harness/data_files.py`, `harness/device.py`, and
   `harness/weights_only_env.py` ([instance_a_2_3.md](_specification/instance_a_2_3.md): 2.3.4, [instance_a_7_7.md](_specification/instance_a_7_7.md): 7.7.7).
9. Verify every code link again at xDiT commit `cfaab4d`. Use the terms of index.md: 3.
10. (Empty.)
11. Version 1 compares the replay lists of the ranks and replays only the final
    replay list (RL80). If the file describes this comparison or a synchronization of the replay lists as future work,
    change that item: only the limitations of item: 7 stay.
12. Add an item for a refactor of `xfuser/cli.py`: a public function for the steps of `main()`
    ([cli.py:181-197](../../../xDiT/xfuser/cli.py#L181-L197)) that raises exceptions in place of `parser.error()` and
    `sys.exit()`, and that `xdit` and the launcher of the harness both call. The limitation: in version 1, the launcher
    copies the order of these steps (HL90, HL120;
    [processes.md](_specification/processes.md)). The function must also handle the
    exits of `argparse.ArgumentParser.parse_args()` itself: in Python 3.12, it ends with `SystemExit(2)` for an
    unrecognized argument and with `SystemExit(0)` for `--help`, also with `exit_on_error=False`.
13. (Empty.)
