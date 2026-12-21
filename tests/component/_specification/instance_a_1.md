# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 1. Profile of A

1. A runs the components as production runs them, in eager mode ([requirements_IA.md](requirements_IA.md): IA10, [requirements_TD.md](requirements_TD.md): TD90).
2. The run arguments of A are the xDiT settings of A: the merged xDiT settings with the forced settings of TD90
   ([test_definition_3_2.md](test_definition_3_2.md): 3.2.1-3.2.2). A uses the kernels, the quantization and
   the communication that these settings select.
3. A differs from production in these points:
   1. the overrides of the configuration (TD30) and the forced settings (TD90). Note that forcing `use_torch_compile`
      off also enables AITER `GroupNorm` during `phase=loading` on models where `_compiles_vae_decoder()` is true and
      `use_parallel_vae` is false
      ([base_model.py:536](../../../xfuser/model_executor/models/runner_models/base_model.py#L536-L536),
      [base_model.py:1063-1065](../../../xfuser/model_executor/models/runner_models/base_model.py#L1063-L1065)); this
      does not affect the Wan2.2 configurations of [index.md](index.md): 2.2.3;
   2. the interception and the capture of the calls of the cases ([requirements_CP.md](requirements_CP.md): CP85, [requirements_RL.md](requirements_RL.md): RL60). The capture includes the device
      synchronizations before and directly after each captured call (RL65.1, RL65.3), which change the asynchronous
      timing around these calls;
   3. the differences of the rank program from `main()` of the xDiT runner ([instance_a_2_1.md](instance_a_2_1.md): 2.1.3);
   4. the barrier before phase=after_run, phase=after_run (with its ending barrier before phase=replay), phase=replay
      and the barrier before phase=cleanup, after the pipeline run (RL80-RL125);
   5. the environment that the launcher sets (TD130).
