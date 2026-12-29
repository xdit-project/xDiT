# A process in state Z that still has live threads

## Facts

1. When the main thread of a process ends and another thread lives on, `/proc/<pid>/stat` shows the state `Z` for the process, while `/proc/<pid>/task/<tid>/stat` shows `S` for the other thread. The process is not reaped, and it still runs.
2. `_live_descendants()` of the prototype [terminal.py](../../_prototypes/pytest_integration/terminal.py) treats each process in state `Z` as dead ([terminal.py:305-313](../../_prototypes/pytest_integration/terminal.py#L305-L313)). A program started such a grandchild and ended. With `grace_period=1`:
   1. if stdout and stderr of the grandchild were `/dev/null`, `run_in_pty()` returned 0 after 1.04 seconds, and the grandchild was alive;
   2. if the grandchild held the terminal open, `run_in_pty()` raised `RuntimeError` ("the supervisor ... ended (exit status 0) while processes still held the terminal open"), and the grandchild was alive.
3. The grandchild got no signal in both cases.

## Consequences

1. A check for "dead" that reads only the state of the process gives a wrong answer. The process has ended only if it is gone, or if no entry of `/proc/<pid>/task/` is in a state other than `Z` or `X`.
2. A supervisor that uses the state of the process can return while a descendant runs. A test that uses the same check does not find the defect.
3. Assumption, not tested: a process that got SIGKILL shows the same state while one of its threads is still in a GPU driver call, so its GPU memory can still be in use after such a check.

## How the facts were established

One Linux CPU run per case on 2026-12-29 with Python 3.12.3 and Linux 6.8.0 ([probe](zombie-leader-live-threads_code.md)). The main thread ended with the system call `exit` (number 60 on x86-64). `harness/terminal.py`, a copy of the prototype module without a difference, was the tested module.
