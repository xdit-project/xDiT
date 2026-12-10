# `TorchDispatchMode` intercepts `torch.load()`, `barrier()`, and `all_gather_object()`

## Facts

In torch `2.13.0+git3369fa2` (Python `3.12.3`):

1. `torch.load()` of a saved `torch.bfloat16` tensor dispatches `aten.empty.memory_format` and
   `aten.set_.source_Storage_storage_offset` through an active `TorchDispatchMode`, both returning `torch.bfloat16`
   tensors.
2. Under `gloo` inside `torch.inference_mode()`, `torch.distributed.barrier()` dispatches `aten.empty.memory_format`
   (`uint8`) and non-`aten` `c10d.barrier.default`; `torch.distributed.all_gather_object()` dispatches `uint8`/`int64`
   `aten` ops and non-`aten` `c10d.allgather_.default` twice.
3. In `ProcessGroupNCCL::barrier()`
   ([ProcessGroupNCCL.cpp:5325-5326](/app/_my_src/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L5325-L5326)),
   NCCL allocates `at::zeros({1}, at::kFloat)` and runs an `allreduce_impl`.
4. Items 1 and 2 were observed on the CPU with a 1-rank `gloo` process group only. Item 3 comes from reading the
   source only; the operations that NCCL `barrier()` dispatches were not observed in a run.

## Consequences

1. Running instance B's IB30 `TorchDispatchMode` audit continuously across `phase=run`, `phase=after_run`, and
   `phase=replay` exposes harness operations (`torch.load()` of A's low-precision inputs, `barrier()`,
   `all_gather_object()`, storage clones, casts, and `compare_outputs()`) to the audit, causing false-positive
   low-precision and non-`aten` (`c10d.*`) warnings.
2. Instance B needs either a narrowly scoped audit context (model `runner.run()` and replay `target(*args, **kwargs)`
   only) or an explicit pause context manager around harness operations.

## How the facts were established

CPU probes on 2026-12-09 with `/venv/bin/python` (Python `3.12.3`, torch `2.13.0+git3369fa2`) using a
`TorchDispatchMode` recording `(str(func), getattr(res, "dtype", None))` around `torch.load()`, `dist.barrier()`, and
`dist.all_gather_object()` on a 1-rank `gloo` process group inside `torch.inference_mode()`, plus source inspection of
`/app/_my_src/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp`.
