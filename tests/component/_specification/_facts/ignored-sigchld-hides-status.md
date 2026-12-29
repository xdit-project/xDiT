# An inherited "ignore" of SIGCHLD makes `run_in_pty()` hang

## Facts

1. A process that ignores SIGCHLD gives this setting to its children through `exec`. Python does not reset it at its start.
2. `python` with `run_in_pty(["true"], print, grace_period=1)` of the prototype [terminal.py](../../_prototypes/pytest_integration/terminal.py) returned 0 after 0.02 seconds. Started with `env --ignore-signal=CHLD`, it did not return in 8 seconds.
3. The kernel then reaps ended children itself and sends no SIGCHLD, but `_wait_for_program()` gets the end of the program only from SIGCHLD and `os.waitpid()` ([terminal.py:233-249](../../_prototypes/pytest_integration/terminal.py#L233-L249)).

## Consequences

1. A session whose parent ignores SIGCHLD hangs in `run_in_pty()` without a message after the program ended.
2. Code that waits for children with `sigwaitinfo()` or `waitpid()` sets SIGCHLD to its default first.

## How the facts were established

item: facts 1-2: Linux CPU runs on 2026-12-29 with Python 3.12.3 and GNU coreutils 9.4, one run per case; a caller that set `signal.SIG_IGN` itself gave the same hang. item: fact 3: source of the prototype, and the rule for `SIG_IGN` in `wait(2)`. `harness/terminal.py`, a copy of the prototype module without a difference, was the tested module.
