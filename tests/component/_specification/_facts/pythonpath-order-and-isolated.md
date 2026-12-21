# `PYTHONPATH`: the first entry wins in children, and `python -I` passes the variable on

## Facts

In Python `3.12.3`:

1. A child process imports a package from the first `PYTHONPATH` entry that contains it. With
   `PYTHONPATH=<other>:<own>`, where both directories contain a package `harness`, a helper that leaves the variable
   unchanged because `<own>` is already an entry gives the child `<other>/harness`. The parent process, which put
   `<own>` at `sys.path[0]` itself (as pytest does for a `conftest.py` in prepend mode), has `<own>/harness`.
2. A process started with `python -I` does not put the `PYTHONPATH` entries on its own `sys.path`, but
   `os.environ["PYTHONPATH"]` keeps the value. A child that it starts with `os.posix_spawnp(..., os.environ)` imports
   the package from that value.

## Consequences

1. A helper that accepts its directory anywhere in `PYTHONPATH` does not ensure that the children import the same
   copy of the package as the parent; only the first position does.
2. A supervisor started with `-I` passes the `PYTHONPATH` of its parent to the programs that it starts with
   `os.environ`.

## How the facts were established

CPU probes on 2026-12-14 with `/venv/bin/python`. item: fact 1: a second directory with a stand-in `harness/__init__.py`,
`PYTHONPATH=<other>:<own>`, a parent that ran `sys.path.insert(0, <own>)`, `import harness`, and the helper of
[pytest-package-local-session_code.md](pytest-package-local-session_code.md), then
`subprocess.run([sys.executable, "-c", "import harness; print(harness.__file__)"])`. item: fact 2:
`PYTHONPATH=<own> python -I -c ...` that printed `<own> in sys.path` (`False`) and `os.environ["PYTHONPATH"]`, then
started a child with `os.posix_spawnp()` that printed `harness.__file__` from `<own>`.
