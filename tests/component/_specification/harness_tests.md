# Tests of the harness

This document describes where the tests of the harness are, how a pytest session runs them, where their helpers are,
and where the temporary scripts that build the harness are and where they write their data.

## 1. Scope

1. The tests of the harness itself (HL140), and the tests of the xDiT changes that [index.md](index.md), section
   2.2.4, permits.
2. The helpers of these tests that are not tests, for example a fake runner (HL20).
3. The temporary scripts that build the harness, and their data.

The tests of the harness are independent of the component tests `xDiT/tests/component/test_c_<model>.py`
([test_definition.md](test_definition.md), section 1.2). They run in sessions of their own (section 3).

## 2. Location

1. The tests are in `xDiT/tests/component/harness/harness_tests/`, in two subdirectories:
   1. `cpu/`: the tests that run on CPU only. This is the default (HL140).
   2. `gpu/`: the tests that need a GPU, because the tested behavior needs one (HL140).
2. `harness_tests/`, `cpu/` and `gpu/` have no `__init__.py` and no `conftest.py`. `harness/conftest.py` (section 3.2)
   applies to all tests of the harness, so they need no conftest of their own.
3. The same file name can be in `cpu/` and in `gpu/`. The import mode `importlib` (section 3.1) gives each test module
   the module name of its path, for example `harness_tests.cpu.test_x` and `harness_tests.gpu.test_x`
   ([pytest-package-local-session.md](_facts/pytest-package-local-session.md), fact 4).
4. The tests that start ranks over Gloo have the marker `gloo` (section 3.1).
5. **Helpers.** The helpers of the tests are in the subpackage `harness/testing/`.
   1. `harness/testing/__init__.py` is empty. Reason: the import of one helper module does not import the other
      helper modules, so a light helper does not load torch through another helper.
   2. A module name is a noun that names what the module gives the tests, for example `fake_runner.py`, `path_fakes.py` or `import_probe.py`. No module
      name matches `test_*.py` or `*_test.py` ([test_definition.md](test_definition.md), section 1.3.5.2).
   3. The tests import the helpers with absolute names, for example `from harness.testing import path_fakes`. Such a
      name resolves in the same way in the pytest process, in the ranks and in the other child processes.
   4. A test that needs a fake runner sets `XDITTEST_RUNNER_FACTORY=harness.testing.fake_runner:<factory>`
      ([instance_a.md](instance_a.md), section 2.2.6).

## 3. Sessions and commands

1. **`harness/pytest.ini`.** It contains:

   ```ini
   [pytest]
   testpaths = harness_tests
   addopts = --import-mode=importlib
   strict_markers = true
   markers =
       gloo: spawns multiple ranks over Gloo on CPU; no accelerator required
   ```

   1. Each run whose command-line paths are all in `harness/` uses this file and the root directory `harness/`. It
      loads `harness/conftest.py`, but not `xDiT/tests/component/conftest.py` and not
      [tests/conftest.py](../../conftest.py), and it does not use the `addopts` and the `markers` of
      [pytest.ini](../../../pytest.ini) ([pytest-package-local-session.md](_facts/pytest-package-local-session.md),
      fact 1). Thus these sessions are independent of the component tests.
   2. `testpaths` applies to a run from `harness/` without paths. Thus such a run collects only the tests, not the
      modules of the package.
   3. `strict_markers = true` makes pytest reject a marker that the file does not register. `--strict-markers` in
      `addopts` has no effect ([pytest-addopts-ini-overrides.md](_facts/pytest-addopts-ini-overrides.md), facts 2
      and 3).
2. **`harness/conftest.py`.** pytest imports it as the module `harness.conftest`
   ([pytest-package-local-session.md](_facts/pytest-package-local-session.md), fact 2). It restates what the sessions
   of the harness tests need from the conftest files that they do not load:
   1. Its first statements call `inject_self_to_pythonpath()` ([test_definition.md](test_definition.md), section
      1.3.2), so that the child processes of the tests import `harness`.
   2. `pytest_plugins = ["pytester"]`, for the tests that run inner pytest sessions.
   3. A `pytest_configure` hook sets the default of `HSA_DISABLE_COREDUMP_ON_EXCEPTION` to `1` with
      `os.environ.setdefault`, as [tests/conftest.py](../../conftest.py) does for the other tests of xDiT, so that a GPU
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
      ([test_definition.md](test_definition.md), section 1.3.5.1).
   2. An explicit path to a test of the harness runs it, unless the same command also names `xDiT/tests/component` or
      a parent directory: pytest then drops the path inside the directory
      ([pytest-subsumed-arguments.md](_facts/pytest-subsumed-arguments.md)). With `--keep-duplicates`, it keeps the
      path.
   3. A command that names tests of the harness and component tests uses [pytest.ini](../../../pytest.ini) and the
      import mode `prepend`. In such a session, two test files with the same name in `cpu/` and in `gpu/` stop the
      collection with "import file mismatch"
      ([pytest-package-local-session.md](_facts/pytest-package-local-session.md), facts 4 and 6). Nothing prevents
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
   script in `harness/_temp/` holds only its command-line interface.
3. **Commands.** A script that imports code of the harness starts in `xDiT/tests/component/` with the root in
   `PYTHONPATH`, as the helper of [test_definition.md](test_definition.md), section 1.3.2, puts it:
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
   2. `milestones/`: the data root of M1 and M2. B uses the configuration directory of A (TD115).
   3. `m3/`: the data root of M3. It is a new root, because the launcher fails when rank logs exist already.
5. **Deletion.** No script deletes a data directory. When the work of the last run that uses a data directory is
   complete, and not after a failed run, the directory is deleted: `spike/` after spike B, `milestones/` after the last
   run of M1 or M2 that uses it, and `m3/` after M3.
6. **Disk space.** No script checks the free disk space. If a write fails because the disk is full, the script fails.
