# An early exit reported after the time limit by `run_in_pty()`

## Facts

1. With GNU `timeout --kill-after=1.5 1` inside the prototype `run_in_pty()` and a supervisor grace period of 1.5 seconds, a shell started a child that ignored SIGTERM. The shell printed `ready`, then exited with 124, killed itself with SIGKILL, or slept past the limit. The caller received `ready` in under 0.022 seconds in each run.
2. The immediate exit gave status 124 after 1.612 seconds. The self-kill gave -9 after 1.618 seconds. The sleep gave 124 after 2.614 seconds. These are elapsed times around `run_in_pty()`, not times to the exit of the shell.
3. The supervisor takes the status of the program before it stops the remaining descendants, but reports it only after that cleanup ([terminal.py:226-230](../../_prototypes/pytest_integration/terminal.py#L226-L230)). The cleanup waits until the grace period ends before it sends SIGKILL to a surviving child ([terminal.py:261-275](../../_prototypes/pytest_integration/terminal.py#L261-L275)). The caller waits for the supervisor and reads the report ([terminal.py:103-117](../../_prototypes/pytest_integration/terminal.py#L103-L117)).

## Consequences

1. A status of 124 or -9 plus elapsed time at the return of `run_in_pty()` can indicate a timeout even for an early exit. A test without a surviving child misses this case.
2. To distinguish the cases exactly, the caller needs evidence of timer expiration independent of the time after cleanup.

## How the facts were established

One Linux CPU run per case with Python 3.12.3, `/bin/sh` resolving to `/usr/bin/dash`, GNU coreutils 9.4 and the xDiT prototype at `d4e9a42ce03c095b4c111ffb4273b309a8f8abdb`. The [probe](pty-timeout-status_code.md) used a shell, not torchrun. It tests status reporting, not the behavior of real ranks under signals.
