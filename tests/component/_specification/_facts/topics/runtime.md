# Launch workers, handle failures and free memory

## stored-exception-keeps-locals.md

Keeping a caught exception after its `except` clause keeps the locals of the function and its callees alive until cyclic garbage collection.

1. Code that must free device tensors at once keeps exception texts, not exception objects.

## format-exception-failures.md

`traceback.format_exception()` replaces a failing `__str__()` or note with a marker text, but it raises when reading `__cause__` raises.

1. Only the `<type>: <message>` text needs a fallback for a failing `__str__()`.
2. A test triggers a failing traceback format with a raising `__cause__` property.

## failed-flush-partial-line.md

A failed `flush()` can leave part of a line in the file, and `close()` then tries to write the rest.

1. A log line without `\n` can come from a full disk, not only from a kill.
2. A record whose write raised can still be complete in the file after `close()`.
3. Code that ends a process after a failed write ignores errors of `close()`.

## finally-exit-recursion-limit.md

At the recursion limit, a `finally` clause that calls a Python exit helper raises `RecursionError` instead, and the process can continue.

1. An exit helper cannot promise that it always ends the process.
2. A direct `os._exit()` in the `finally` clause still ends the process.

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

## get-backend-string-forms.md

`torch.distributed.get_backend()` returns the string given to `init_process_group()`, so a working CPU group without an explicit `gloo` backend does not compare equal to `gloo`.

1. A fake runner on CPU passes `backend="gloo"`, not `None` or `cpu:gloo`.
2. Otherwise the harness selects GPU mode and calls CUDA.

## torchrun-master-port-zero.md

`torchrun --master_port=0` fails, because its ranks get port 0, but one rank that is started directly works with `MASTER_PORT=0`.

1. A test that starts torchrun selects a free port itself and accepts a small race.
2. Several directly started single ranks run at the same time without a port choice.
3. A second torchrun with the same port fails with `EADDRINUSE` while the first runs, not after it.
4. An import of `xfuser.runner` leaves rendezvous variables in the environment of child processes.

## cpu-rng-state-size-checks.md

The CPU RNG state of torch 2.13 is a 5056-element `uint8` tensor, and `torch.set_rng_state()` rejects each other size and damaged content.

1. A size check compares with `torch.get_rng_state().numel()`, not with a literal.
2. A state of the right size can still fail to restore.

## cpu-default-seed-random.md

Without an explicit seed, the default CPU generator of torch has another seed in each process, so ranks and runs draw different values.

1. Tests that compare drawn values between ranks or runs set the seed or restore a state.
2. A failure that depends on drawn values needs the saved random-number state to occur again.

## tcpstore-bind-scope.md

A TCP port available on localhost can give `EADDRINUSE` in torchrun even without a race.

1. A port probe for `TCPStore` must account for wildcard binding.
2. An existing listener on another local address can cause the failure.

## tcpstore-ipv6-listener-hang.md

An IPv4 probe can miss an IPv6-only listener that makes torchrun hang without `EADDRINUSE`.

1. A test that starts torchrun needs a time limit.
2. An IPv4 wildcard probe finds the port of another torchrun, but not each busy port.
