# SIGKILL of torchrun leaves its ranks alive, one SIGTERM or SIGINT stops them

## Facts

In torch `2.13.0+git3369fa2`, one node, without restarts, with the default options of torchrun:

1. **Sessions.** torchrun starts each rank with `start_new_session=True`
   ([subprocess_handler.py](/venv/lib/python3.12/site-packages/torch/distributed/elastic/multiprocessing/subprocess_handler/subprocess_handler.py),
   `_popen()`). Thus each rank is the leader of its own session and process group. A signal to the process group of
   torchrun, also Ctrl+C in a terminal, reaches torchrun and not the ranks.
2. **Signals that torchrun handles.** For SIGTERM, SIGINT, SIGHUP and SIGQUIT, torchrun raises `SignalException`
   ([api.py:534-580](/venv/lib/python3.12/site-packages/torch/distributed/elastic/multiprocessing/api.py#L534-L580)).
   It installs the handlers before it starts the ranks. Then it sends the same signal to the process group of each
   rank, waits up to 30 seconds for all ranks, sends SIGKILL to the groups of the ranks that are left, and waits up to 30
   seconds for each of them
   ([api.py:1023-1075](/venv/lib/python3.12/site-packages/torch/distributed/elastic/multiprocessing/api.py#L1023-L1075)).
   Thus torchrun ends also when a rank does not react to SIGKILL. The option `--shutdown-timeout` or a variable changes both
   periods of 30 seconds (fact 11)
   ([api.py:144-153](/venv/lib/python3.12/site-packages/torch/distributed/launcher/api.py#L144-L153)).
3. **One signal.** After one SIGTERM or one SIGINT to torchrun, no rank was left. torchrun ended with the exit code 1
   after 0.3 to 0.4 seconds, and after 30.3 seconds with ranks that ignore SIGTERM.
4. **SIGKILL.** After SIGKILL to torchrun, or to its process group, all ranks and their child processes stayed alive.
   `subprocess.run(command, timeout=...)` sends SIGKILL when the time ends, so it also left all ranks alive.
5. **More signals.** With ranks that ignore SIGTERM and signals 3 seconds apart: after two signals, torchrun started its
   30-second wait again and then stopped all ranks, because the `finally` clause of `run()` repeats the shutdown
   ([api.py:735-762](/venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/api.py#L735-L762)). After
   three signals, torchrun ended at once and the ranks stayed alive.
6. **Child processes of a rank.** They get the signal, because they are in the process group of the rank. A child that
   ignores SIGTERM stays alive if its rank ends in the 30 seconds, because torchrun sends SIGKILL only to the group of a
   rank that is still alive.
7. **`timeout <limit> python <parent>`,** where the parent starts torchrun. GNU `timeout` sends SIGTERM to its whole
   process group.
   1. If torchrun is in the process group of the parent, it stops the ranks. `timeout` returns 124 when the parent is
      dead and does not wait for torchrun: ranks that ignore SIGTERM were alive 5 seconds later and gone 37 seconds later.
   2. If the parent starts torchrun with `start_new_session=True`, torchrun gets no signal, and torchrun and the ranks
      stay alive.
8. **Child processes in a session of their own.** The signal of torchrun does not reach a process that a rank starts with
   `start_new_session=True`. After one SIGTERM to torchrun, these processes stayed alive, although they do not ignore SIGTERM.
9. **torchrun under a child subreaper.** With `run_in_pty(["timeout", "--kill-after=45", "<limit>", *command], ...)` of
   [terminal.py](../../_prototypes/pytest_integration/terminal.py), no process was left after the limit: not with the
   processes of fact 8, also when they ignore SIGTERM, not with ranks that ignore SIGTERM, and not after SIGKILL to torchrun.
   `run_in_pty()` returned 124, the status of `timeout`. It returns -9 when `timeout` had to send SIGKILL (probe with a
   program that ignores SIGTERM, without torchrun; coreutils 9.4).
10. **Several signals at almost the same time.** When the caller of `run_in_pty(["timeout", "--kill-after=45", "300", *command], ...)`
   gets SIGTERM or SIGINT, the supervisor sends SIGTERM to torchrun and to `timeout`, and `timeout` sends SIGTERM on to torchrun. With
   ranks that ignore SIGTERM and `grace_period=45`, torchrun still finished its own stop: the ranks ended after 30 seconds and
   torchrun after 30.4 seconds, in 6 of 6 runs. The result was the same with `timeout --foreground` and without `timeout` (3 runs each).
   After SIGTERM, the caller itself ended after 0.1 seconds, about 30 seconds before torchrun.
11. **Another shutdown timeout.** The option `--shutdown-timeout` comes first, then `PET_SHUTDOWN_TIMEOUT`, then
   `TORCH_ELASTIC_SHUTDOWN_TIMEOUT`, then 30 seconds
   ([run.py:689-698](/venv/lib/python3.12/site-packages/torch/distributed/run.py#L689-L698),
   [argparse_util.py](/venv/lib/python3.12/site-packages/torch/distributed/argparse_util.py), class `env`). The value is an integer. With four ranks that ignore
   SIGTERM and values from 0 to 5 seconds, torchrun ended 0.3 to 0.4 seconds after the timeout, for both variables. With 4 in the first
   variable and 9 in the second, it ended after 4.3 seconds.

## Consequences

1. Code that stops torchrun sends SIGTERM once and then waits for the end of torchrun, without SIGKILL and without a
   short limit for the wait. `subprocess.run(timeout=...)`, `Popen.kill()` and `os.killpg(..., SIGKILL)` are wrong here.
2. Code that must also stop the processes of fact 8, or the ranks after SIGKILL of torchrun, must find them in another way,
   for example as a child subreaper (fact 9).
3. A parent that runs under `timeout` starts torchrun in its own process group.
4. A program that starts directly after `timeout` returned can still meet ranks of the stopped run on the GPUs. An own
   time limit in the parent, shorter than the limit of `timeout`, prevents this.
5. A test with a stand-in for torchrun does not show ranks that stay alive. The test needs a real torchrun. Ranks that
   start a process in a session of its own show the difference between a stop with and without a subreaper in about 15
   seconds, because nothing waits for a grace period.
6. A supervisor or a parent that sends SIGKILL waits longer than 30 seconds after SIGTERM. Then torchrun finishes its own stop (fact 10).
7. A period that is only a multiple of the shutdown timeout is too short for small values: 1.3 times 1 second is less than the 1.31 to 1.41
   seconds that torchrun needed (fact 11).
8. A command that ends at once on SIGTERM, for example a Python program without a handler under `timeout`, can end before torchrun
   does, also with a subreaper (fact 10). The end of such a command does not show that the ranks ended.

## How the facts were established

item: facts 1-2: source. item: facts 3-11: CPU probe on 2026-12-28 with two (fact 11: four) sleeping ranks and no process group of
`torch.distributed`, Python 3.12.3 ([torchrun-signals-rank-cleanup_code.md](torchrun-signals-rank-cleanup_code.md)), one run for
each case of facts 3-9. Ranks that hang in a GPU kernel or in uninterruptible sleep were not tested.
