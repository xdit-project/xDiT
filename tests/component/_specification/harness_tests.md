# Tests of the harness

This document describes where the tests of the harness are, how a pytest session runs them, where their helpers are,
where the temporary scripts that build the harness are and where they write their data, how a test starts ranks, what the fake runner contains, and how the tests and the milestone driver run torchrun without the launcher.

## 1. Scope

1. The tests of the harness itself ([requirements_HL.md](requirements_HL.md): HL140), and the tests of the xDiT changes that [index.md](index.md): 2.2.4, permits.
2. The helpers of these tests that are not tests, for example a fake runner (HL20).
3. The temporary scripts that build the harness, and their data.

The tests of the harness are independent of the component tests `xDiT/tests/component/test_c_<model>.py`
([test_definition_1.md](test_definition_1.md): 1.2). They run in sessions of their own (section: 3).

## 2. Location

1. The tests are in `xDiT/tests/component/harness/harness_tests/`, in two subdirectories:
   1. `cpu/`: the tests that run on CPU only. This is the default (HL140).
   2. `gpu/`: the tests that need a GPU, because the tested behavior needs one (HL140).
2. `harness_tests/`, `cpu/` and `gpu/` have no `__init__.py` and no `conftest.py`. `harness/conftest.py` (item: 3.2)
   applies to all tests of the harness, so they need no conftest of their own.
3. The same file name can be in `cpu/` and in `gpu/`. The import mode `importlib` (item: 3.1) gives each test module
   the module name of its path, for example `harness_tests.cpu.test_x` and `harness_tests.gpu.test_x`
   ([_facts/pytest-package-local-session.md](_facts/pytest-package-local-session.md): fact 4).
4. The tests that need the Gloo backend have the marker `gloo` (item: 3.1): the tests that start ranks over Gloo, and the tests that start a Gloo process group in the pytest process.
5. **Helpers.** The helpers of the tests are in the subpackage `harness/testing/`.
   1. `harness/testing/__init__.py` is empty. Reason: the import of one helper module does not import the other
      helper modules, so a light helper does not load torch through another helper.
   2. A module name is a noun that names what the module gives the tests, for example `fake_runner.py`, `path_fakes.py` or `import_probe.py`. No module
      name matches `test_*.py` or `*_test.py` (test_definition_1.md: 1.3.5.2).
   3. The tests import the helpers with absolute names, for example `from harness.testing import path_fakes`. Such a
      name resolves in the same way in the pytest process, in the ranks and in the other child processes.
   4. A test that needs a fake runner sets `XDITTEST_RUNNER_FACTORY=harness.testing.fake_runner:FakeRunner`
      ([instance_a_2_2.md](instance_a_2_2.md): 2.2.6). A test that needs another value of the variable sets that value, for
      example the name of a factory in its own test module. The module name starts at the root in `PYTHONPATH`, for example `harness.harness_tests.cpu.test_x:Factory`. The name that pytest
      gives the module (item: 2.3) starts at `harness/`, so a rank cannot import it.

## 3. Sessions and commands

1. **`harness/pytest.ini`.** It contains:

   ```ini
   [pytest]
   testpaths = harness_tests
   addopts = --import-mode=importlib
   strict_markers = true
   markers =
       gloo: needs the Gloo backend of torch.distributed on CPU, in a rank or in the pytest process; no accelerator required
   ```

   1. Each run whose command-line paths are all in `harness/` uses this file and the root directory `harness/`. It
      loads `harness/conftest.py`, but not `xDiT/tests/component/conftest.py` and not
      [tests/conftest.py](../../conftest.py), and it does not use the `addopts` and the `markers` of
      [pytest.ini](../../../pytest.ini) (_facts/pytest-package-local-session.md: fact 1). Thus these sessions are independent of the component tests.
   2. `testpaths` applies to a run from `harness/` without paths. Thus such a run collects only the tests, not the
      modules of the package.
   3. `strict_markers = true` makes pytest reject a marker that the file does not register. `--strict-markers` in
      `addopts` has no effect ([_facts/pytest-addopts-ini-overrides.md](_facts/pytest-addopts-ini-overrides.md): facts 2-3).
2. **`harness/conftest.py`.** pytest imports it as the module `harness.conftest`
   (_facts/pytest-package-local-session.md: fact 2). It restates what the sessions
   of the harness tests need from the conftest files that they do not load:
   1. Its first statements call `inject_self_to_pythonpath()` (test_definition_1.md: 1.3.2), so that the child processes of the tests import `harness`.
   2. `pytest_plugins = ["pytester"]`, for the tests that run inner pytest sessions.
   3. A `pytest_configure` hook sets the default of `HSA_DISABLE_COREDUMP_ON_EXCEPTION` to `1` with
      `os.environ.setdefault`, as tests/conftest.py does for the other tests of xDiT, so that a GPU
      fault writes no core dump into the working tree.

   The tests that check which modules an import of `harness` loads skip `harness.conftest`, because pytest imports it
   for its own purpose.
3. **Commands.** A command of the harness tests starts in `xDiT/tests/component/harness/harness_tests/` and names its
   files relative to this directory:
   1. a CPU test: `python -m pytest cpu/<file>`;
   2. a GPU test: `/opt/brr/brr run --gpus <N> -- python -m pytest gpu/<file>`;
   3. all tests of the harness, also those in `gpu/`: `/opt/brr/brr run --gpus <N> -- python -m pytest`;
   4. all CPU tests of the harness: `python -m pytest cpu`.
4. **Other sessions.**
   1. A run of the directory `xDiT/tests/component` or of a parent directory does not collect the tests of the harness
      (test_definition_1.md: 1.3.5.1).
   2. An explicit path to a test of the harness runs it, unless the same command also names `xDiT/tests/component` or
      a parent directory: pytest then drops the path inside the directory
      ([pytest-subsumed-arguments.md](_facts/pytest-subsumed-arguments.md)). With `--keep-duplicates`, it keeps the
      path.
   3. A command that names tests of the harness and component tests uses pytest.ini and the
      import mode `prepend`. In such a session, two test files with the same name in `cpu/` and in `gpu/` stop the
      collection with "import file mismatch"
      (_facts/pytest-package-local-session.md: facts 4, 6). Nothing prevents
      such a command. The user is responsible for it.

## 4. Temporary scripts and their data

1. **Scripts.** The scripts that only build the harness are in `harness/_temp/` until the harness is complete. Then
   `harness/_temp/` is deleted.
   1. `spike_wan22.py`: spike A and spike B, the throwaway runs of instance A and of instance B on the real model
      that use no code of the harness.
   2. `milestone_driver.py`: the milestones M1 and M2, the runs of the rank program that the driver starts with
      torchrun, without the launcher. M1 runs A; M2 runs B after a complete run of A.
   3. `m3_driver.py`: the milestone M3, a run of A and then B through the launcher, if a run of M3 needs a script.

   A user starts each of them as a script, not as a module of the package `harness`.
2. **Permanent code.** Code that a permanent test of the harness uses is in a permanent module of the harness. A
   script in `harness/_temp/` holds only its command-line interface, the constants of its run, the setup of its directories and of its environment, and the calls of the permanent code.
3. **Commands.** A script that imports code of the harness starts in `xDiT/tests/component/` with the root in
   `PYTHONPATH`, as the helper of test_definition_1.md: 1.3.2 puts it:
   1. on CPU:

      ```bash
      PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python harness/_temp/<script>.py ...
      ```

   2. with GPUs:

      ```bash
      /opt/brr/brr run --gpus <N> -- env PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
          timeout <limit> python harness/_temp/<script>.py ...
      ```
4. **Data.** The scripts write their data into `harness/_temp/data/`, which git ignores (`harness/_temp/.gitignore`):
   1. `spike/rank<r>/`: the dumps of spike A, one directory for each rank `<r>`. Spike B reads these dumps, compares
      its results with them, and writes no dumps.
   2. `milestones/`: the data root of M1 and M2. B uses the configuration directory of A ([requirements_TD.md](requirements_TD.md): TD115).
   3. `m3/`: the data root of M3. It is a new root, because the launcher fails when rank logs exist already.
5. **Deletion.** No script deletes a data directory. When the work of the last run that uses a data directory is
   complete, and not after a failed run, the directory is deleted: `spike/` after spike B, `milestones/` after the last
   run of M1 or M2 that uses it, and `m3/` after M3.
6. **Disk space.** No script checks the free disk space. If a write fails because the disk is full, the script fails.

## 5. Start of ranks in the tests

The default process group of the ranks needs a master address and a master port (instance_a_2_2.md: 2.2.5.3). This section says which values a test gives, so that two tests or sessions on one node do not use the same port.

1. **A test that starts torchrun** gives `--master_addr=localhost` and `--master_port=<port>`, where `<port>` is the result of `free_port()` (item: 5.5). It never gives the port 0. Reason: torchrun gives the number of the command line to the ranks, so with 0 they get `MASTER_PORT=0` and cannot connect ([torchrun-master-port-zero.md](_facts/torchrun-master-port-zero.md): fact 1).
2. **A test that starts one rank directly,** without torchrun, gives it the variables of `single_rank_env()` (item: 5.5): `RANK=0`, `LOCAL_RANK=0`, `WORLD_SIZE=1`, `LOCAL_WORLD_SIZE=1`, `MASTER_ADDR=localhost` and `MASTER_PORT=0`.
   1. With the port 0, the system selects a free port. This works only with a world size of 1, because no other rank must know the port (_facts/torchrun-master-port-zero.md: fact 4).
   2. The test sets all these variables, also when they exist already. Reason: an import of `xfuser.runner` in the pytest process can leave other values in its environment, and a child process inherits them (_facts/torchrun-master-port-zero.md: fact 6). A test of an invalid environment then removes or replaces only the variable that it tests.
3. **A test that starts the launcher,** directly or through an inner pytest session, puts the result of `free_port()` as `master_port` into the `args` of the xDiT settings. The launcher gives this value to torchrun (HL120).
   1. In an inner pytest session, the configuration fixture starts the launcher. The test sets `overrides={"args": {"master_port": <port>}}`.
   2. A test that starts the launcher process itself sets `master_port` in the `args` of the xDiT settings in the launcher input.
   3. A and B use the same port. This is correct, because B starts after A ended (_facts/torchrun-master-port-zero.md: fact 3).
4. **Sessions at the same time.** The tests that start ranks can run while other sessions use the same node, also other sessions of the harness tests. Another process can take the port between `free_port()` and the start of torchrun. Also, the IPv4 probe can miss an IPv6-only listener. A conflict can give `EADDRINUSE` or prevent torchrun from finishing before the time limit ([tcpstore-ipv6-listener-hang.md](_facts/tcpstore-ipv6-listener-hang.md): facts 1-3). The tests do not start such a run again.
5. **Helpers.** `harness/testing/rendezvous.py` has these functions:
   1. `free_port() -> int` selects a random port from 29500-30000 and binds a socket to it on all IPv4 addresses. Reason for all addresses: a listener on another address than `localhost` can also stop torchrun ([tcpstore-bind-scope.md](_facts/tcpstore-bind-scope.md): fact 1). Then it closes the socket and returns the port. If the bind fails, it tries another random port of this range. After three failed attempts, it raises the exception of the last bind. The assumption is that the ports of this range are usually free (User's decision);
   2. `single_rank_env() -> dict[str, str]` returns the variables of item: 5.2. The test adds them to the environment of the child process.

## 6. The fake runner

`harness/testing/fake_runner.py` holds the fake runner, a runner on CPU for the tests of the rank program, of the launcher and of the pytest integration. It follows the contract of instance_a_2_2.md: 2.2.6.1.

1. **Components.** The runner model object `model` has two pipelines, `pipe` and `second_pipe`. Both hold the same `transformer` object. `transformer` has the module list `blocks`, and it calls its blocks one after the other. The first block has a `torch.nn.Linear(3, 3)` with the dtype `bfloat16`, whose weight is two times the identity matrix and whose bias is 1. `pipe` also has a `vae` with the method `decode()`.
2. **Calls.** `run()` calls `pipe` two times and then `second_pipe` once. Both pipelines call `transformer`. Then `run()` calls `pipe.vae.decode()` directly, not through a pipeline. The first input of `pipe` has the dtype of the weight of the first block, as in a diffusers pipeline.
3. **Reasons for this content.** The shared `transformer` gives calls of one object through two paths. A configuration of a best-case test lists it through only one of the pipelines, because the second path is a path error ([requirements_CP.md](requirements_CP.md): CP80.5). The two calls of `pipe` give call numbers above 1. The direct call of `decode()` gives a call without a pipeline around it. The `bfloat16` weight and inputs make both casts of B visible if the reference dtype is `float32` ([requirements_IB.md](requirements_IB.md): IB20, [requirements_RL.md](requirements_RL.md): RL100.2): without one of the two casts, the `Linear` gets two dtypes and raises, and without both casts, the outputs of the replay of the inputs of A are `bfloat16`. The values of the weight and of the bias are fixed, because each rank process has another random seed.
4. **Values.** The outputs of a component depend only on its inputs, its parameters and the random-number states. One block adds `torch.rand_like()` of its input to the input, with random numbers from the default CPU generator, so a replay gives the same outputs only if the rank restores the states (RL100). Each rank makes the same calls in the same order.
5. A test that needs other content, for example a fault on one rank, extends this runner. It does not add a second one.

## 7. Direct runs of torchrun

`harness/testing/instance_runs.py` holds the code that runs the ranks of an instance without the launcher. The tests that start torchrun and the milestone driver (item: 4.1.2) use it.

1. **Functions.**
   1. `rank_input_a(merged: Mapping[str, Any], config_dir: Path, cases: Sequence[str]) -> RankInput` makes the rank input of A from the merged xDiT settings: it applies the settings of A with `instance_settings_a()` of `harness/settings.py`, and makes `flags`, `expected_flags` and `expected_fields`. The `args` of `merged` hold no torchrun option, because the flags of all `args` go to the ranks.
   2. `torchrun_options(nproc_per_node: int) -> dict[str, str]` makes the options for `torchrun_command()` ([processes_new.md](processes_new.md): 1): one node, `localhost`, and the port of `free_port()` (item: 5.5).
   3. `run_torchrun(command: Sequence[str], time_limit: float) -> int` prints the command (processes_new.md: 2), runs it, writes its output to stdout as it comes, and returns its exit code. If the command does not end in `time_limit` seconds, the function stops it. It raises `subprocess.TimeoutExpired` for the results of item: 7.2.4. The caller selects a positive `time_limit`: each test selects a limit that is long enough for its ranks, and the limit of the milestone driver (item: 7.3.2) does not apply to the tests. When the function returns or raises, no process of the run is alive, except in the cases of item: 7.2.6.
   4. `rank_input_b(merged: Mapping[str, Any], config_dir: Path, cases: Sequence[str], *, dtype: str, self_attention_backend: str, cross_attention_backend: str | None) -> RankInput` makes the rank input of B in the same way as `rank_input_a()`, with `instance_settings_b()` ([instance_b_new.md](instance_b_new.md): 1.6) and with `make_reference(dtype)` (instance_b_new.md: 3.2.2) for the field `reference`. The parameters of B have no defaults, because the defaults belong to the configuration call ([test_definition_4.md](test_definition_4.md): 4).
   5. `run_instance(rank_input: RankInput, nproc_per_node: int, time_limit: float) -> int` runs the ranks of one instance: it gives the command of `torchrun_command()` for the rank input and `torchrun_options(nproc_per_node)` to `run_torchrun()`, and returns its result. A test of B calls it for A and then for B, with the same `config_dir`, the same cases and the same `nproc_per_node` in both calls. Reason for one function for each instance and not one for both: some tests change files of A between the two runs.
2. **Stop of a run.** `run_torchrun()` runs `timeout --kill-after=<grace period> <time_limit> <command>` through `run_in_pty()` of `harness/terminal.py`, with the same grace period as `grace_period`. The grace period is `torchrun_grace_period(os.environ)` (processes_new.md: 3).
   1. Reason for `run_in_pty()`: torchrun stops only the process group of each rank, so a process that a rank starts in a session of its own stays alive ([torchrun-signals-rank-cleanup.md](_facts/torchrun-signals-rank-cleanup.md): facts 8-9). The supervisor of `run_in_pty()` stops these processes too.
   2. Reason for `timeout`: `run_in_pty()` has no time limit.
   3. After the time limit, the stop can need two grace periods: one in `timeout`, and then one in the supervisor. With the default, this is 80 seconds.
   4. A result is a timeout if `run_in_pty()` returns 124 or -9 and at least `time_limit` seconds passed between its call and its return, measured with `time.monotonic()`. 124 is the status of `timeout` at the limit, and -9 its status after it sent SIGKILL. Reason for the time: a command that exits with 124 itself, or that gets SIGKILL from another process, gives the same status. If less time passed, `run_torchrun()` returns the status as the exit code. The measured time includes the cleanup of the supervisor. Thus a command that ends with one of these statuses shortly before the limit is also a timeout if the cleanup ends after the limit ([pty-timeout-status.md](_facts/pty-timeout-status.md): facts 2-3). This inaccuracy is accepted (User's decision), because the run fails in both cases, and an exact result needs another interface of `run_in_pty()`.
   5. The supervisor measures one grace period for its whole cleanup, not one for each process.
   6. Three cases stay:
      1. processes can survive a SIGKILL of the supervisor ([prototype_changes.md](prototype_changes.md): 3.3);
      2. `run_torchrun()` does not return while a process does not react to SIGKILL, for example in a call of a GPU driver;
      3. a second exception in the caller during the stop, for example from a second Ctrl+C, ends the wait. The supervisor continues the stop, but processes of the run can still be alive when `run_torchrun()` raises.
3. **Milestone driver** (item: 4.1.2).
   1. The configuration directory is `harness/_temp/data/milestones/wan2_2.default.gfx950/` ([requirements_FD.md](requirements_FD.md): FD20). The driver finds it from its own path. For A, the driver creates it and fails if it exists. For B, it must exist. After a failed run of A, the user or the agent deletes it before the next run of A, because the driver deletes nothing (item: 4.5). After a failed run of B, the user or the agent moves all files whose names start with `B_` out of the directory before the next run of B. Reason: a rank does not start its work if its rank log exists, and an existing data file makes a call UNSUPPORTED or its replay REPLAY_WRITE_FAILED. The files of A stay in the directory, because B needs them. No script moves these files.
   2. The time limit of a run is 10 minutes (User's decision). It is a constant of the driver. When it ends, the driver does not catch `subprocess.TimeoutExpired`, so it ends with the exit code 1.
   3. The `<limit>` of `timeout` in item: 4.3.2 is 13 minutes (User's decision): the time limit of the run, two grace periods (item: 7.2.3), and 100 seconds for the start of the driver. If the grace period is longer than 40 seconds (processes_new.md: 3.1), the person or the agent who starts the driver calculates the `<limit>` from this sum. Reason: with a shorter `<limit>`, `timeout` can return while ranks still use the GPUs.
   4. **Argument and constants.** The driver has one positional argument, `instance`: `A` for M1, and `B` for M2. All other values are constants, because M1 and M2 run only one configuration (User's decision):
      1. the YAML file `/app/.ci/benchmark_configs/wan2_2.yaml`, its entry `wan2_2.default.gfx950`, and the override `num_inference_steps: 5`;
      2. the cases `pipe.transformer`, `pipe.transformer.blocks[0]`, `pipe.transformer_2:5` and `pipe.vae.decode` ([test_definition_2_1.md](test_definition_2_1.md): 2.1);
      3. 8 ranks, because the entry has `ulysses_degree` 8;
      4. for B: the reference dtype `float32`, the self-attention backend `sdpa_efficient` and no cross-attention backend. These are the defaults of test_definition_4.md: 4.
   5. **Environment.** The driver sets `HSA_DISABLE_COREDUMP_ON_EXCEPTION` to `1` if it is not set. It does not make the environment checks of the launcher (index.md: 4.4.1), except that `run_torchrun()` reads the shutdown timeout of torchrun (processes_new.md: 3.3).
   6. **Output and exit code.** The output of torchrun goes to stdout without a change. The driver does not examine the rank logs. It exits with the result of `run_torchrun()`. For a negative result -N, which means that signal N ended the command, it exits with 128 + N, as a shell does. Reason: `sys.exit(-9)` gives 247 to the caller ([_facts/timeout-kill-after.md](_facts/timeout-kill-after.md): fact 3), which hides the signal.
