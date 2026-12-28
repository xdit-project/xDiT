# torchrun of torch 2.11 ignores the shutdown timeout variables

## Facts

1. In torch 2.11.0, `torch/distributed/run.py` has no option `--shutdown-timeout`, and no file of `torch/distributed/` reads
   `TORCH_ELASTIC_SHUTDOWN_TIMEOUT`. Thus torchrun ignores this variable and `PET_SHUTDOWN_TIMEOUT`.
2. In torch 2.11.0, the wait between the signal to the ranks and SIGKILL is always 30 seconds: `_shutdown()` of
   `torch/distributed/elastic/agent/server/local_elastic_agent.py` (lines 408-416) calls `self._pcontext.close(death_sig)` without a timeout,
   and the default of `close()` in `torch/distributed/elastic/multiprocessing/api.py` (line 649) is `timeout: int = 30`.
3. torch 2.12.0 has the option (`run.py:689-690`) and the variable (`launcher/api.py:145-148`). The commit `8bbabb0be3c`
   ("Makes worker shutdown timeout configurable in torchrun", pull request 172596) added them. For the order of the variables and
   measurements in torch 2.13, see [torchrun-signals-rank-cleanup.md](torchrun-signals-rank-cleanup.md): fact 11.
4. In torch 2.11.0 and 2.12.0, torchrun waits without a limit for a rank after SIGKILL (`handler.proc.wait()`, `multiprocessing/api.py` line
   1040 in 2.12.0). torch 2.13.0 limits this wait (line 1059). Thus torchrun before 2.13 does not end while a rank does not react to SIGKILL.

## Consequences

1. Code that supports torch 2.11 and calculates a SIGKILL period from one of the variables gets a wrong period there. With a value
   below 30, the period can end before torchrun sends SIGKILL to its ranks. After SIGKILL of torchrun, the ranks stay alive
   (torchrun-signals-rank-cleanup.md: fact 4).
2. A caller that waits for the end of torchrun without a limit can wait forever in torch 2.11 and 2.12.

## How the facts were established

Source inspection on 2026-12-28 of the tags `v2.11.0` (`70d99e998b4`), `v2.12.0` (`0d62256a2b2`) and `v2.13.0` in `/app/_my_src/pytorch` with
`git grep` and `git show`. No run.
