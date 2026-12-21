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
4. item: facts 1-2 were observed on the CPU with a 1-rank `gloo` process group only. item: fact 3 comes from reading the
   source only; the operations that NCCL `barrier()` dispatches were not observed in a run.

## Consequences

1. A `TorchDispatchMode` audit that stays active around test-harness code also reports the operations of the harness,
   for example `torch.load()`, collectives, clones, casts and comparisons. The audit then warns about low-precision
   dtypes and non-`aten` (`c10d.*`) operations that the code under test does not use.
2. To audit only the code under test, the mode must be active only around the calls of that code, or the harness must
   pause it around its own operations.

## How the facts were established

CPU probes on 2026-12-09 with `/venv/bin/python` (Python `3.12.3`, torch `2.13.0+git3369fa2`) using a
`TorchDispatchMode` recording `(str(func), getattr(res, "dtype", None))` around `torch.load()`, `dist.barrier()`, and
`dist.all_gather_object()` on a 1-rank `gloo` process group inside `torch.inference_mode()`, plus source inspection of
`/app/_my_src/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp`.
