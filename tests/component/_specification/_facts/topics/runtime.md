# Launch workers, handle failures and free memory

## stored-exception-keeps-locals.md

Keeping a caught exception after its `except` clause keeps the locals of the function and its callees alive until cyclic garbage collection.

1. Code that must free device tensors at once keeps exception texts, not exception objects.

## cuda-rng-set-state-host-only.md

Restoring a CUDA RNG state touches only host-side state: it neither runs device work nor synchronizes the device.

1. After a device failure, only an explicit synchronization shows the device health.

## torchrun-macros-substitute.md

`torchrun` silently rewrites `$$` and `$local_rank` in every worker CLI argument.

1. A launcher escapes `$` as `$$` or encodes worker arguments, for example as base64.

## torch-nccl-barrier-timeout.md

The NCCL process group of xDiT times out after 10 minutes, and `barrier(timeout=...)` cannot extend that.

1. Waits over 10 minutes need a longer process-group timeout, not `barrier(timeout=...)`.
2. Otherwise the NCCL watchdog crashes the ranks before the deadline of the caller.
