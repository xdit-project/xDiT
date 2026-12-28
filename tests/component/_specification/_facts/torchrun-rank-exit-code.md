# torchrun hides the exit code of a failed rank

## Facts

1. torchrun ends with the exit code 1 when its ranks end with the exit code 1, 2 or 37, or by SIGKILL. It ends with 0 when all ranks end with 0.

## Consequences

1. The exit code of torchrun shows only that a rank failed. It does not show the exit code or the signal of the rank.
2. A test that needs the exact exit code of a rank must start the rank directly, or observe it in another way.

## Evidence

1. CPU runs with torch 2.13.0 and Python 3.12.3: `python -m torch.distributed.run --nproc_per_node=2 w.py <k>`, where both ranks call `sys.exit(<k>)` or send SIGKILL to themselves.
2. `run()` raises `ChildFailedError` for a failed worker group (`/venv/lib/python3.12/site-packages/torch/distributed/launcher/api.py`, `launch_agent()`), and `main()` in `torch/distributed/run.py` does not translate it, so Python ends with 1.
