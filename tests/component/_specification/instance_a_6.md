# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 6. phase=after_run

After `run_phase()` returns, `main()` waits in `torch.distributed.barrier()` on the default process group for all ranks
of the instance ([requirements_RL.md](requirements_RL.md): RL80). The rank is still in phase=run, so the deadline `run` applies while it waits (subject to the
10-minute default NCCL process-group timeout ceiling of [instance_a_6_5.md](instance_a_6_5.md): 6.5.3). Then the rank writes
`phase=after_run` with `start_phase("after_run")` (RL20). The deadline is `after_run` ([requirements_TD.md](requirements_TD.md): TD100.1, TD100.2). The records
of this phase have no `duration_excluded` ([instance_a_2_5.md](instance_a_2_5.md): 2.5.4.2). Both the barrier and `after_run_phase()` run outside
`model_execution_context()`, so B's dtype audit ([requirements_IB.md](requirements_IB.md): IB30) does not see their collectives or tensors.
Then `after_run_phase()` of `harness/after_run.py` does the steps of [instance_a_6_1.md](instance_a_6_1.md): 6.1. After `after_run_phase()` returns,
`main()` waits in `torch.distributed.barrier()` on the default process group before writing `phase=replay` (RL80, RL90), so all ranks complete instance_a_6_1.md: 6.1 under the deadline `after_run` before any rank enters phase=replay
or opens `PRE_FIDELITY`.

Reason for the pre-`after_run` barrier: ranks can end `runner.run()` at different times. For example, with sequence
parallelism and one data parallel group, only the last rank of the group decodes the video
([pipeline_cogvideox.py:334-343](../../../xfuser/model_executor/pipelines/pipeline_cogvideox.py#L334-L343),
[parallel_state.py:188-195](../../../xfuser/core/distributed/parallel_state.py#L188-L195)), and `run()` ends without a
collective. `run()` gives its output to `_gather_dp_outputs()`
([base_model.py:1494](../../../xfuser/model_executor/models/runner_models/base_model.py#L1494-L1494)), which returns
it without a collective when `data_parallel_degree` is 1 and `_wrapper_parallelizes_vae()` is false
([base_model.py:1919-1920](../../../xfuser/model_executor/models/runner_models/base_model.py#L1919-L1920)).
Without the barrier, a rank that ends early waits for the other ranks in the gather of instance_a_6_1.md: 6.1.3 under the deadline
`after_run`, while the other ranks still run the pipeline under the deadline `run`. A slow decode could then end the
instance as a hang, and the reason of HANGED would name the deadline `after_run` of a rank that did nothing wrong.

### 6.1 Steps of the phase

See [instance_a_6_1.md](instance_a_6_1.md)

### 6.2 Comparison of the replay lists

See [instance_a_6_2.md](instance_a_6_2.md)

### 6.3 CASE_CALLS_MISMATCH records

See [instance_a_6_3.md](instance_a_6_3.md)

### 6.4 Variant of B

See [instance_a_6_4.md](instance_a_6_4.md)

### 6.5 Limitations

See [instance_a_6_5.md](instance_a_6_5.md)
