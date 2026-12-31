# Launch workers, handle failures and free memory

## stored-exception-keeps-locals.md

Keeping a caught exception after its `except` clause keeps the locals of the function and its callees alive until cyclic garbage collection.

1. Code that must free device tensors at once keeps exception texts, not exception objects.

## format-exception-failures.md

`traceback.format_exception()` replaces a failing `__str__()` or note with a marker text, but it raises when reading `__cause__` or `__context__` raises.

1. Only the `<type>: <message>` text needs a fallback for a failing `__str__()`.
2. A test triggers a failing traceback format with a raising `__cause__` property.
3. A fallback for a failed format keeps the stack with `traceback.format_tb()`.

## killed-write-page-boundary.md

A process that is killed while it writes a line can leave a part of the line, cut at a 4096-byte boundary of the file.

1. `write()` and `flush()` of a line are not atomic when SIGKILL or SIGTERM arrives.
2. Long lines, for example with tracebacks, are cut more often than short ones.
3. A reader of such a log needs a rule for an incomplete last line.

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

## torchrun-signals-rank-cleanup.md

SIGKILL of torchrun, also by `subprocess.run(timeout=...)`, leaves all its ranks alive, and one SIGTERM or SIGINT stops them within about 30 seconds.

1. Code that stops torchrun sends SIGTERM once and waits for its end.
2. A third signal during the stop leaves ranks alive.
3. A command under `timeout` starts torchrun in the same process group.
4. After `timeout` returns, ranks can use the GPUs for about 30 seconds more.
5. A child of a rank that ignores SIGTERM, or has its own session, can stay alive.
6. SIGKILL later than 30 seconds after SIGTERM lets torchrun finish its own stop.
7. A test of a time limit needs a real torchrun, not a stand-in.
8. A child subreaper around torchrun leaves no process of the run.
9. `PET_SHUTDOWN_TIMEOUT` or `TORCH_ELASTIC_SHUTDOWN_TIMEOUT` changes the 30 seconds, so a fixed SIGKILL period can be too short.

## pty-timeout-status.md

After an early exit with 124 or -9, `run_in_pty()` can return after the time limit because a surviving child delays cleanup.

1. Elapsed time at return can give a false timeout.
2. A test without surviving children misses this case.
3. Exact classification needs independent evidence that the timer expired.

## torch211-no-shutdown-timeout.md

torchrun of torch 2.11 ignores the shutdown timeout variables and always waits 30 seconds. Before torch 2.13, it waits without a limit for a rank that SIGKILL does not end.

1. A SIGKILL period calculated from the variables can be too short in torch 2.11 and leave ranks alive.
2. A caller of torchrun before 2.13 needs its own limit for the wait.

## timeout-kill-after.md

GNU `timeout --kill-after=0` disables SIGKILL, a negative delay fails, and Python `sys.exit(-9)` gives 247.

1. A command that ignores SIGTERM can block a waiting supervisor indefinitely.
2. A negative grace period prevents launch.
3. A driver needs a rule for reporting a negative subprocess result to its parent.

## torchrun-rank-exit-code.md

torchrun ends with the exit code 1 for each failed rank, whatever exit code or signal ended the rank.

1. A test through torchrun cannot verify the exact exit code of a rank.
2. The launcher needs the rank logs to find the cause of a failure.

## zombie-leader-live-threads.md

A process whose main thread ended shows state `Z` while its other threads run, and the supervisor of `run_in_pty()` then leaves it alive.

1. Code that checks for dead processes also reads the states of all threads.
2. `run_in_pty()` can return, or raise `RuntimeError`, while a descendant is alive.
3. A test that reads only the process state misses the defect.
4. GPU memory can possibly still be in use after such a check (not tested).

## popen-interrupt-leaks-child.md

An exception from a signal handler inside `subprocess.Popen()` leaves the child alive, and the caller has no object to stop it.

1. A `try` block around `Popen()` does not make Ctrl+C safe.
2. A test that raises after `Popen()` returned misses almost all cases.

## ignored-sigchld-hides-status.md

`run_in_pty()` never returns if the calling process inherited "ignore" for SIGCHLD.

1. Code that waits for children sets SIGCHLD to its default first.
2. A hang after the program ended can come from the parent of the session.

## environ-marker-search.md

`/proc/<pid>/environ` can be empty directly after `Popen()` returns, and it raises for a live process whose main thread ended.

1. A control process started directly before the search can make a cleanup test fail seldom.
2. A search for surviving processes reads the environment of each thread, not only of the process.
3. An empty environment does not show that the variable is absent.

## expandable-segments-rocm.md

On ROCm, `expandable_segments:True` reportedly corrupts live tensors silently if the kernel driver lacks a fix. The condition holds on the development machine; gfx950 is untested.

1. An instance with this option can give wrong outputs without an error.
2. A test failure or a pass can then have a cause outside xDiT.
3. An update of torch or ROCm alone does not remove the defect.
4. The out-of-memory message of torch recommends the option.
5. With a DRM version below 3.64, the first copy to the GPU can hang.

## kfd-eviction-slow-calls.md

Single component calls stall for up to 25 s with idle GPUs, because proactive memory compaction of the kernel makes the driver evict the GPU queues. This also occurs without the harness.

1. A slow call does not show a slow kernel or a defect of xDiT.
2. The growth of `evicted_ms` during a call identifies the effect.
3. `vm.compaction_proactiveness=0` on the host removes the stalls.
4. Benchmarks and user runs on the machine can have the same stalls.
5. A deadline for a call needs a reserve of at least 25 s.
6. The outputs of the affected calls stay bitwise equal.
