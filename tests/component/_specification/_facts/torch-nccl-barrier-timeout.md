# Default 10-minute NCCL timeout and `ProcessGroupNCCL::barrier()` ignoring `BarrierOptions.timeout`

## Facts

In torch `2.13.0+git3369fa2` (Python `3.12.3`):

1. `torch.distributed.constants.default_pg_nccl_timeout` is `timedelta(minutes=10)` (`0:10:00`), whereas
   `default_pg_timeout` (used by `gloo` and other backends) is `timedelta(minutes=30)` (`0:30:00`).
2. `xfuser`'s `init_distributed_environment()` calls `torch.distributed.init_process_group()` without passing
   `timeout=` ([parallel_state.py:278-283](../../../../xfuser/core/distributed/parallel_state.py#L278-L283)), so the
   default NCCL process group gets the 10-minute timeout.
3. Although Python's `torch.distributed.barrier(..., timeout=...)` accepts `timeout` and assigns `opts.timeout`
   ([distributed_c10d.py:5288,5323-5324](/venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L5288-L5324)),
   `ProcessGroupNCCL::barrier()` constructs a fresh `AllreduceOptions arOpts` and copies only `opts.asyncOp`, ignoring
   `opts.timeout`
   ([ProcessGroupNCCL.cpp:5329-5331](/app/_my_src/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L5329-L5331)).
   Thus `torch.distributed.barrier(timeout=...)` does **not** override the process group timeout on NCCL.
4. Items 2 and 3 come from reading the source only; the NCCL watchdog timeout was not observed in a run.

## Consequences

1. Whenever `Deadlines.run` exceeds 10 minutes (the default in instance B is 20 minutes, and `duration_excluded` in A
   also allows wall-clock run time to exceed 10 minutes), ranks waiting in the pre-`after_run` NCCL `barrier()` hit
   NCCL's 10-minute watchdog timeout and crash the instance before `Deadlines.run` expires.
2. Passing `timeout=` to `torch.distributed.barrier()` does not fix this on NCCL; changing the timeout requires
   configuring the process group timeout (e.g., at `init_process_group`, via `_set_pg_timeout`, or by using a separate
   `gloo` subgroup with an explicit `timeout=`).

## How the facts were established

Runtime query of `torch.distributed.constants` and `inspect.signature(torch.distributed.barrier)` with
`/venv/bin/python` (torch `2.13.0+git3369fa2`), plus source inspection of `distributed_c10d.py` and
`/app/_my_src/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp` (commit `3369fa23f83`) on 2026-12-09.
