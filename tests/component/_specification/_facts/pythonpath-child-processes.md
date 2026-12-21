# `PYTHONPATH` in child processes: empty entries, torchrun workers, `pytester`

## Facts

In Python `3.12.3`, torch `2.13.0+git3369fa2` and pytest `9.0.3`:

1. An empty entry of `PYTHONPATH` puts the working directory of the process on `sys.path`, as an absolute path after
   `sys.path[0]`: with the working directory `/tmp`, `PYTHONPATH=":"` gives `['', '/tmp', ...]`, `"/opt:"` gives
   `['', '/opt', '/tmp', ...]`, and `":/opt"` gives `['', '/tmp', '/opt', ...]`. A variable with the value `""` adds
   no entry. With `"/opt:"`, a module in the working directory is importable also after `sys.path.pop(0)`.
2. A torchrun worker gets the environment of the torchrun process, changed only by the variables that torchrun sets:
   `SubprocessHandler` starts the worker with `os.environ.copy()` updated by the worker variables
   ([subprocess_handler.py:48-50](/venv/lib/python3.12/site-packages/torch/distributed/elastic/multiprocessing/subprocess_handler/subprocess_handler.py#L48-L50)).
   These variables are `RANK`, `GROUP_RANK`, `ROLE_RANK`, `ROLE_NAME`, `LOCAL_WORLD_SIZE`, `WORLD_SIZE`,
   `GROUP_WORLD_SIZE`, `ROLE_WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`, the `TORCHELASTIC_*` variables,
   `TORCH_NCCL_ASYNC_ERROR_HANDLING`, `LOCAL_RANK`, and in some modes `OMP_NUM_THREADS` and `CUDA_VISIBLE_DEVICES`
   ([local_elastic_agent.py:415-436](/venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/local_elastic_agent.py#L415-L436),
   [local_elastic_agent.py:484-515](/venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/local_elastic_agent.py#L484-L515)).
   No file of `torch/distributed/run.py`, `torch/distributed/elastic/` or `torch/distributed/launcher/` contains
   `PYTHONPATH`. With `-m <module>`, the worker command is `sys.executable` (or `PYTHON_EXEC`) `-u -m <module>`
   ([run.py:952-957](/venv/lib/python3.12/site-packages/torch/distributed/run.py#L952-L957)).
3. `Pytester.popen()`, which `runpytest_subprocess()` uses, sets `PYTHONPATH` of the child to the working directory
   of the test followed by the old value, so an old entry stays
   ([pytester.py:1361-1363](/venv/lib/python3.12/site-packages/_pytest/pytester.py#L1361-L1363)).
4. A pytest process that prepends an absolute directory `D` to `os.environ["PYTHONPATH"]` in a module-level
   statement of a `conftest.py` gives `D` to its children: a `subprocess.run()` child with another working
   directory and a `pytester.runpytest_subprocess()` child both import a package from `D`.

## Consequences

1. Code that prepends to `PYTHONPATH` writes no empty entry, or each child gets its working directory on
   `sys.path`.
2. An absolute package directory in `PYTHONPATH` of the launcher reaches the torchrun workers without other setup.
3. A `PYTHONPATH` entry set by the pytest process reaches the `pytester` subprocess sessions.

## How the facts were established

CPU probes on 2026-12-14 with `/venv/bin/python` for item: facts 1, 4 (item: fact 4 in the layout of
[pytest-conftest-scope_code.md](pytest-conftest-scope_code.md), test file `harness/harness_tests/test_probe_env.py`:
4 passed), and reading the source of torch `2.13.0+git3369fa2` and pytest `9.0.3` for item: facts 2-3
(`grep -rn PYTHONPATH` in `torch/distributed/run.py`, `torch/distributed/elastic/` and `torch/distributed/launcher/`
found nothing).
