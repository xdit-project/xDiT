# pytest: ini overrides in `addopts` (`--strict-markers`, `--strict`, `-o`) have no effect

## Facts

In pytest `9.0.3` (Python `3.12.3`):

1. `--strict-markers`, `--strict-config` and `--strict` are ini overrides: their action appends `<ini key>=true` to the
   list `override_ini` of the parsed namespace
   ([argparsing.py:544-577](/venv/lib/python3.12/site-packages/_pytest/config/argparsing.py#L544-L577)).
   `-o <key>=<value>` writes to the same list.
2. pytest computes the ini values once, in `determine_setup()`, with the `override_ini` of the first parse, which
   contains only the command line and `PYTEST_ADDOPTS`
   ([__init__.py:1500-1511](/venv/lib/python3.12/site-packages/_pytest/config/__init__.py#L1500-L1511)). It adds the
   `addopts` of the ini file after that
   ([__init__.py:1527-1530](/venv/lib/python3.12/site-packages/_pytest/config/__init__.py#L1527-L1530)), and
   `getini()` reads only the values that `determine_setup()` computed
   ([__init__.py:1679-1703](/venv/lib/python3.12/site-packages/_pytest/config/__init__.py#L1679-L1703)). An ini
   override in `addopts` is therefore parsed without an error but changes no ini value.
3. With a test that uses an unregistered marker, the session passes with `PytestUnknownMarkWarning` for
   `addopts = --strict-markers`, `addopts = --strict` and `addopts = -o strict_markers=true`. The collection fails
   with "`'<name>' not found in `markers` configuration option`" for the ini key `strict_markers = true`, for
   `PYTEST_ADDOPTS=--strict-markers`, and for `--strict-markers` on the command line.
4. [pytest.ini](../../../../pytest.ini) of xDiT has `addopts = --color=auto --strict-markers`. In a session that uses
   this file, a test with an unregistered marker passes with a warning.
5. Other options in `addopts` take effect, for example `--import-mode=importlib` and `-p pytester`
   ([pytest-package-local-session.md](pytest-package-local-session.md)).

## Consequences

1. An ini file that must reject unregistered markers sets `strict_markers = true`; `--strict-markers` in `addopts`
   does nothing.
2. The `--strict-markers` of the xDiT `pytest.ini` does not make a marker typo an error; it stays a warning.

## How the facts were established

CPU probe on 2026-12-14 with `/venv/bin/python` (pytest `9.0.3`): a directory with one test module that contains
`@pytest.mark.unregistered_xyz` on a test function, and a `pytest.ini` that each run replaced with one variant of item: fact 3; command `python -m pytest -p no:cacheprovider -q`. item: fact 4: the same test as `test_c_strict.py` in a copy of the
layout of `xDiT/tests/component` with a copy of the xDiT `pytest.ini` at its root. item: facts 1-2: reading the
source.
