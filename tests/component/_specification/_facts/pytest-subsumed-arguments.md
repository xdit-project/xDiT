# pytest: a command-line path inside another command-line directory is dropped

## Facts

In pytest `9.0.3` (Python `3.12.3`):

1. Without `--keep-duplicates`, pytest removes each collection argument that another argument of the same command
   subsumes: a path below a directory argument that has no `::` parts, or the same path with more `::` parts. Only
   the outer argument stays
   ([main.py:824-828](/venv/lib/python3.12/site-packages/_pytest/main.py#L824-L828),
   [main.py:1154-1203](/venv/lib/python3.12/site-packages/_pytest/main.py#L1154-L1203)).
2. The outer directory is then collected with the normal rules, so the `collect_ignore` of its `conftest.py` applies.
   With `collect_ignore = ["harness", "_prototypes"]` in `<root>/tests/component/conftest.py`, the command
   `pytest tests/component tests/component/harness/harness_tests/cpu`, started from `<root>` with the arguments in
   either order, collects only the tests outside `harness/`. pytest gives no error and no warning for the dropped
   argument.
3. With `--keep-duplicates`, the inner argument stays and is collected: the `conftest.py` files on its path load.
4. Arguments that do not contain each other stay, for example a test file in `tests/component` and a test file in
   `tests/component/harness/harness_tests/cpu`.

## Consequences

1. An explicit path into a `collect_ignore` directory runs only if no other argument of the command is a parent
   directory of it, or with `--keep-duplicates`.
2. A rule "explicit paths into an ignored directory run" must name this exception.

## How the facts were established

CPU probe on 2026-12-14 with `/venv/bin/pytest` (pytest `9.0.3`) and `--collect-only -q` in the layout of
[pytest-package-local-session_code.md](pytest-package-local-session_code.md), and reading the source.
