# GNU timeout: nonpositive kill delays and signed subprocess results

## Facts

1. With a 0.1-second limit and `--kill-after=0`, a shell that ignored SIGTERM printed `ended` after its 0.5-second sleep. Python received status 124 after 0.504 seconds. A zero kill delay disables the forced stop; it does not send SIGKILL immediately. `timeout --help` says “A duration of 0 disables the associated timeout.”
2. With `--kill-after=0.08`, the same command printed nothing and Python received -9 after 0.182 seconds. With `--kill-after=-1.3`, GNU `timeout` reported `invalid time interval` and returned 125 after 0.001 seconds.
3. A Python child that executed `sys.exit(-9)` returned 247 to its parent, not -9 or 137.

## Consequences

1. A grace period of zero passed to `--kill-after` leaves no bound on a command that ignores SIGTERM. A supervisor waiting for the command before cleanup cannot use that option to enforce an immediate kill. A negative grace period prevents launch.
2. A driver that receives a negative subprocess result needs a separate rule for reporting a signal to its parent. Passing the number to `sys.exit()` does not reproduce the signal.

## How the facts were established

One Linux CPU run of the [probe](timeout-kill-after_code.md), GNU coreutils 9.4 and Python 3.12.3. The shell was a stand-in, not torchrun. The elapsed times are observations, not bounds. For status reporting after supervisor cleanup see [pty-timeout-status.md](pty-timeout-status.md): facts 1-3.
