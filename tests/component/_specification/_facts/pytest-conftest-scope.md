# pytest: conftest files of parent directories, `collect_ignore`, and explicit paths

## Facts

In pytest `9.0.3` (Python `3.12.3`), with an ini file `<root>/pytest.ini` that sets no `confcutdir`, and
`conftest.py` files in `<root>/tests` and in `<root>/tests/component`:

1. When the command-line paths are in `<root>/tests/component/<sub>` and `<sub>` has no ini file, pytest loads
   the `conftest.py` of each directory from `<root>` down to the paths, also when the invocation directory is
   `<sub>`. The default `confcutdir` is the directory of the ini file
   ([__init__.py:1553-1560](/venv/lib/python3.12/site-packages/_pytest/config/__init__.py#L1553-L1560)), and only
   the ancestors of `confcutdir` are skipped
   ([__init__.py:617-630](/venv/lib/python3.12/site-packages/_pytest/config/__init__.py#L617-L630),
   [__init__.py:678-686](/venv/lib/python3.12/site-packages/_pytest/config/__init__.py#L678-L686)).
2. A module-level `import pkg` in `<root>/tests/component/conftest.py` thus puts the package `pkg` into
   `sys.modules` before the tests of `<sub>` are imported. A test of `<sub>` that runs `import pkg` to get a
   top-level module `<sub>/pkg.py` then gets the package.
3. These options of a run from `<sub>` keep the conftest files of `<root>`, `<root>/tests` and
   `<root>/tests/component` from loading: `--confcutdir=.` (conftest files at and below `<sub>` still load) and
   `--noconftest` (no conftest file loads).
4. These options do not help:
   1. `--rootdir=.`: the ini file stays `<root>/pytest.ini`, so `confcutdir` stays `<root>`
      ([findpaths.py:312-336](/venv/lib/python3.12/site-packages/_pytest/config/findpaths.py#L312-L336));
   2. `-p no:<path>/conftest.py`: pytest stops with "conftest.py files are not plugins and cannot be disabled via
      -p" ([__init__.py:817-821](/venv/lib/python3.12/site-packages/_pytest/config/__init__.py#L817-L821)).
5. A file `<sub>/pytest.ini` with only the line `[pytest]` makes `<sub>` the root directory and `confcutdir` of
   each run whose command-line paths are in `<sub>`, from any invocation directory, because pytest takes the first
   ini file upward from the common ancestor of the paths, and a `pytest.ini` counts even when it is empty
   (`locate_config()`,
   [findpaths.py:158-202](/venv/lib/python3.12/site-packages/_pytest/config/findpaths.py#L158-L202)). The conftest
   files of the parent directories then do not load. Such a run also does not use the `addopts` and the `markers`
   of `<root>/pytest.ini`.
6. `collect_ignore = ["<d>", ...]` in `<root>/tests/component/conftest.py`, where `<d>` is a subdirectory of
   `<root>/tests/component`, removes `<d>` from the collection of the directory `<root>/tests/component` (or of a
   parent directory). It does not remove an explicit path in `<d>` or below it, for example
   `<d>/<tests dir>`: `Dir.collect()` does not call `pytest_ignore_collect` for a command-line path or for a parent
   of one ([main.py:557-571](/venv/lib/python3.12/site-packages/_pytest/main.py#L557-L571)). A `<sub>/pytest.ini`
   does not change the collection of the directory `<root>/tests/component`.

## Consequences

1. Tests whose own top-level module has the name of a package that a parent `conftest.py` imports run only with
   `--confcutdir=.`, `--noconftest`, or an ini file in their directory.
2. `collect_ignore` hides a directory from directory runs only; an explicit path into it still runs.

## How the facts were established

CPU probe on 2026-12-14 with `/venv/bin/python` (Python `3.12.3`, pytest `9.0.3`) in a temporary copy of the
layout of `xDiT/tests/component` with the prototype
[_prototypes/pytest_integration/](../../_prototypes/pytest_integration/) as `<sub>` and a stand-in package
`harness`; the commands and results are in [pytest-conftest-scope_code.md](pytest-conftest-scope_code.md).
