# An exception from a signal inside `subprocess.Popen()` leaves the child running

## Facts

1. If a Python signal handler raises after `Popen()` made the child and before `Popen()` returns, the exception leaves `Popen()`. The child stays alive, and the caller has no `Popen` object to stop it.
2. In 1500 calls of the prototype `run_in_pty()` with a signal after a random 0.05 to 4 milliseconds, the exception left the supervisor alive 57 times: 54 times in `Popen._execute_child()`, 2 times in `Popen._close_pipe_fds()`, and one time in the statements between `Popen()` and the `try` block ([terminal.py:88-106](../../_prototypes/pytest_integration/terminal.py#L88-L106)).
3. In a variant with `Popen()` inside the `try` block, whose `except BaseException` clause stops the supervisor if the variable is set, the supervisor stayed alive 55 times in 1500 calls. The variable was not set in these cases.

## Consequences

1. A `try` block around `Popen()` does not ensure that Ctrl+C leaves no child. The start needs a protection that does not depend on the `Popen` object, for example a delayed delivery of the signal, or a child that ends when its caller closes a pipe. These two were not tested.
2. A test that raises only after `Popen()` returned misses almost all cases.

## How the facts were established

Linux CPU probe on 2026-12-29 with Python 3.12.3 and 16 CPUs ([probe](popen-interrupt-leaks-child_code.md)). SIGALRM with a handler that raises a subclass of `KeyboardInterrupt` stood in for Ctrl+C. The counts depend on the machine and on the distribution of the delay. `harness/terminal.py`, a copy of the prototype module without a difference, was the tested module.
