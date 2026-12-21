# Test definition

See [test_definition.md](test_definition.md)

## 3. xDiT settings

See [test_definition.md](test_definition.md)

### 3.3 The step override of the configurations of [index.md](index.md): 2.2.3

This section explains the override `num_inference_steps: 5` of the configurations of index.md: 2.2.3. The numbers are specific to the Wan2.2 I2V A14B model. Another model can need another value, but the method is
the same.

1. Both entries set `num_inference_steps` 40
   ([wan2_2.yaml:23-39](../../../../.ci/benchmark_configs/wan2_2.yaml#L23-L39),
   [wan2_2.yaml:211-229](../../../../.ci/benchmark_configs/wan2_2.yaml#L211-L229)). The override
   `overrides={"args": {"num_inference_steps": 5}}` keeps the run time of A and B low.
2. The checkpoint sets `boundary_ratio` 0.9 in its `model_index.json`, and its scheduler has 1000 training timesteps.
   The boundary timestep is thus 900
   ([pipeline_wan_i2v.py:173-176](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L173-L176)). The
   pipeline calls `transformer` for the steps with `t >= 900` and `transformer_2` for the other steps
   ([pipeline_wan_i2v.py:185-192](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L185-L192)).
3. With 5 steps, `transformer` gets 2 steps and `transformer_2` gets 3 steps. This is true for the flow shift 3 of the
   scheduler configuration of the checkpoint, and for the flow shift 5 that the runner sets by default
   ([wan.py:209](../../../xfuser/model_executor/models/runner_models/wan.py#L209-L209),
   [wan.py:257](../../../xfuser/model_executor/models/runner_models/wan.py#L257-L257)). The entries do not set
   `flow_shift`, so the flow shift 5 applies. The UniPC scheduler of the checkpoint gives these timesteps (computed on
   the CPU with diffusers 0.41.0.dev0):
   1. flow shift 3: 999, 923, 818, 667, 429;
   2. flow shift 5: 999, 952, 882, 769, 556.
4. The default `guidance_scale` of the runner is 3.5
   ([wan.py:207](../../../xfuser/model_executor/models/runner_models/wan.py#L207-L207)), so classifier-free guidance is
   on ([pipeline_wan_i2v.py:488-489](../../../../external/diffusers/src/diffusers/pipelines/wan/pipeline_wan_i2v.py#L488-L489)).
   The entries do not set `use_cfg_parallel`
   ([pipeline_wan_i2v.py:130](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L130-L130)), so the
   pipeline calls the transformer two times in each step: the conditional call at
   [pipeline_wan_i2v.py:207](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L207-L207) and the
   unconditional call at
   [pipeline_wan_i2v.py:226](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L226-L226). Thus
   `pipe.transformer` has 4 calls and `pipe.transformer_2` has 6 calls.
5. Fewer steps can remove a selected call from the run. Example: with 3 steps and the flow shift 5, the timesteps are
   999, 909 and 714. `transformer_2` then gets 1 step and 2 calls, so the case `pipe.transformer_2:5` has no call and
   gets NOT_REACHED ([requirements_RL.md](requirements_RL.md): RL80). Such a case cannot pass ([requirements_HLS.md](requirements_HLS.md): HLS17.19).
