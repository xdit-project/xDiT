# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 4. phase=loading

1. The rank writes `phase=loading` ([requirements_RL.md](requirements_RL.md): RL20). The deadline is `loading` ([requirements_TD.md](requirements_TD.md): TD100.1, TD100.2).
2. `load_model(runner, namespace)` of `xdit_runner.py` returns input_args. It does what `main()` does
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
   2. **Load dtype of B** ([requirements_IB.md](requirements_IB.md): IB20). B loads the model with the same call, so its weights get the data types that A gives them before any quantization. The load has no extension point: `after_load()` casts the weights to the reference dtype ([instance_a_2_4.md](instance_a_2_4.md): 2.4). For Wan2.2, the load gives bf16, and fp32 for the modules that diffusers keeps in fp32 (`_keep_in_fp32_modules`, [transformer_wan.py:549](../../../../external/diffusers/src/diffusers/models/transformers/transformer_wan.py#L549-L549)). The Wan runner gives no dtype for its transformers and bf16 for the pipeline ([wan.py:397-416](../../../xfuser/model_executor/models/runner_models/wan.py#L397-L416)), and `load_transformer()` has the default bf16 ([transformer_load.py:145-154](../../../xfuser/model_executor/models/runner_models/loading/transformer_load.py#L145-L154)). The load of replicated weights casts to the same dtypes ([meta_load.py:658-668](../../../xfuser/model_executor/models/runner_models/loading/meta_load.py#L658-L668)). A run confirmed the dtypes for `wan2_2.default.gfx950` ([wan22-spike-b-results.md](_facts/wan22-spike-b-results.md): fact 2). Layer 3 ([test_definition_3_2.md](test_definition_3_2.md): 3.2.3) must not change a setting that selects a load dtype, for example `vae_dtype`.
3. **Check of the rank numbers, world size, and CPU mode.** Directly after `load_model()` and before `after_load()`,
   the rank checks that `torch.distributed.is_initialized()` is true (if not, it raises `RuntimeError`, whose message says that the default process group is missing), checks that
   `torch.distributed.get_rank()` is equal to `int(LOCAL_RANK)` and that `torch.distributed.get_world_size()` is equal
   to W ([instance_a_2_6.md](instance_a_2_6.md): 2.6.1.2, raising `RuntimeError` with the names and the values of these four on mismatch), and then calls
   `device.configure_mode()` to decide CPU mode vs GPU mode and capture the rank's CUDA device once ([instance_a_2_8.md](instance_a_2_8.md): 2.8.1).
   Any `RuntimeError` here ends the rank as a crash ([instance_a_2_7.md](instance_a_2_7.md): 2.7.2, [requirements_IA.md](requirements_IA.md): IA80).
   1. Reason: the contract of the runner initializes the default process group by the end of `initialize()`
      ([instance_a_2_2.md](instance_a_2_2.md): 2.2.6.1.3), and the later phases rely on this identity—in `runner.run()`, in the barrier before
      phase=after_run ([instance_a_6.md](instance_a_6.md): 6), and in the gather of [instance_a_6_1.md](instance_a_6_1.md): 6.1.3, where item i comes from rank i of the default
      process group and [instance_a_6_2.md](instance_a_6_2.md): 6.2, [instance_a_6_3.md](instance_a_6_3.md): 6.3, [instance_a_6_4.md](instance_a_6_4.md): 6.4 use i as the rank number of the rank logs (in `reason=` of CASE_CALLS_MISMATCH
      and in B to pair rank r of B with rank r of A). Checking here fails fast before `after_load()`, `runner.run()`,
      and any collective of instance_a_6.md: 6, and prevents silent status corruption.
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
      (`--nnodes=1 --node_rank=0`, [requirements_HL.md](requirements_HL.md): HL120), `group_world_size` is 1 and `group_rank` is 0, so `base_global_rank` is 0
      ([api.py:621](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/api.py#L621-L621)
      when `TORCH_ELASTIC_WORKER_IDENTICAL=1`;
      [api.py:649](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/api.py#L649-L649)
      otherwise) and `global_world_size` equals `LOCAL_WORLD_SIZE`
      ([api.py:620](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/api.py#L620-L620),
      [api.py:647](../../../../../venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/api.py#L647-L647)).
      Thus only a defect fails the check, for example a fake runner (instance_a_2_2.md: 2.2.6) that initializes the default
      process group with other rank numbers or another world size.
4. Then the rank calls `after_load(runner)` (instance_a_2_4.md: 2.4).
5. This phase has no statuses (RL50). An exception ends the rank (instance_a_2_7.md: 2.7).
