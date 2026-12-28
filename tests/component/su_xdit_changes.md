# Handover for the specification update

See [spec_update.md](spec_update.md)

## xdit_changes.md

Coverage: [requirements_HL.md](_specification/requirements_HL.md): HL90, the xDiT interfaces that the harness uses.

1. [xdit_changes.md](_specification/xdit_changes.md): 1.1: "It adds hooks and instance-attribute wrappers". [requirements_CP.md](_specification/requirements_CP.md): CP85 also swaps the class of single objects
   (CP85.2) and replaces attributes with wrappers (CP85.3).
2. xdit_changes.md: 1.2: the open question is closed. [requirements_IB.md](_specification/requirements_IB.md): IB80 makes `sdpa_efficient` the default
   self-attention backend of B. Without a cross-attention backend parameter of B, B removes `cross_attention_backend`
   from its xDiT settings, so xDiT uses the self-attention backend of B also for cross-attention.
3. xdit_changes.md: 1.3: ERROR_B does not exist. B ends as a crash ([requirements_IA.md](_specification/requirements_IA.md): IA80, [requirements_TD.md](_specification/requirements_TD.md): TD120) or is UNSUPPORTED (IB80).
4. xdit_changes.md: 2: add `get_nproc_per_node()`, `extract_torchrun_args()` and `TORCHRUN_ARGS` of `cli.py` (HL120), and the
   checks of the parallel configurations that `create_config()` builds, which reject an N that does not match the
   parallel degrees: the sub-configurations of `ParallelConfig` and `ParallelConfig` itself ([instance_a_3_3.md](_specification/instance_a_3_3.md): 3.3.3).
   item: 6 gives the private functions of `cli.py`.
5. Verify every code link again at xDiT commit `cfaab4d`.
6. xdit_changes.md: 2: the launcher of the harness uses the private functions `_launcher_parser()` and
   `_shortened_launcher_flag()` of `xfuser/cli.py` (HL120; [test_definition_3_1.md](_specification/test_definition_3_1.md): 3.1.5.5, 3.1.6.4). In
   version 1, the steps of `main()` ([cli.py:181-197](../../../xDiT/xfuser/cli.py#L181-L197)) stay in `main()` (HL90),
   and the launcher copies their order ([su_future_work_index.md](su_future_work_index.md): 12).
7. xdit_changes.md: 2: the interfaces of xDiT that the rank program uses ([instance_a_2_2.md](_specification/instance_a_2_2.md): 2.2, [instance_a_3.md](_specification/instance_a_3.md): 3, [instance_a_4.md](_specification/instance_a_4.md): 4):
   `setup_logging()` of `xfuser/runner.py`, `FlexibleArgumentParser`, `xFuserArgs.add_runner_args()`,
   `xFuserModelRunner` with `config`, `model`, `print_args()`, `preprocess_args()`, `initialize()`, `run()` and
   `cleanup()`, the fields of `xFuserArgs` that the support check reads ([unsupported.md](_specification/unsupported.md)), and the attention backend
   registry and `Spec` interface in `xfuser/core/attention/registry.py` (`Sparsity`, fallback, `Spec.unavailable()`) used by
   `xdit_runner.py` to build `SupportFacts`.
