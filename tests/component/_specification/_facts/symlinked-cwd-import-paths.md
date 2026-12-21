# Import paths in a directory reached through a symbolic link

## Facts

In Python `3.12.3` and pytest `9.0.3`, with `<link>` a symbolic link to the directory `<real>`, and a shell whose
working directory is `<link>` (the shell variable `$PWD` is `<link>`):

1. `os.getcwd()` returns `<real>`, and `os.path.abspath("x")` returns `<real>/x`. The working directory of a process
   is always the resolved path.
2. pytest started with a relative path (`python -m pytest test_probe.py`) imports the test module and the packages
   next to it through `<real>`: their `__file__` starts with `<real>`.
3. pytest started with an absolute path through the link (`python -m pytest <link>/test_probe.py`) imports them
   through `<link>`: their `__file__` starts with `<link>`.
4. A `PYTHONPATH` entry `<link>` gives modules whose `__file__` starts with `<link>`. Python does not resolve the
   link. `python -c` also puts the working directory first on `sys.path` (as `""`, which is `<real>`), so a package
   that is in the working directory is imported from there and not from `PYTHONPATH`, unless `-P` is used.

## Consequences

1. `os.path.abspath(__file__)` of a module is the resolved path when the process found the module through a path
   relative to its working directory, and the path through the link when it found it through an absolute path or a
   `PYTHONPATH` entry through the link.
2. A helper that derives a `PYTHONPATH` root from `os.path.abspath(__file__)` without resolving links gives the
   children the same path strings as the parent; one that resolves links can differ from the parent only in item: facts 3-4, and then it imports the same files under other path strings.
3. A test that compares a module path of a child process with a path of the parent as strings depends on the
   resolution rule only in item: facts 3-4; `os.path.samefile()` does not.

## How the facts were established

CPU probe on 2026-12-17 with `python3` (3.12.3) and pytest 9.0.3: `/tmp/symprobe/real/pkg/mod.py` stored
`ROOT = dirname(dirname(abspath(__file__)))`, `/tmp/symprobe/real/test_probe.py` printed its `__file__`, `pkg.mod.ROOT`
and `os.getcwd()`, and `/tmp/symprobe/link` was a symbolic link to `/tmp/symprobe/real`. From `/tmp/symprobe/link`:
`python3 -I -c` printed `os.getcwd()` and `os.path.abspath("x")` (item: fact 1); `python3 -m pytest -s test_probe.py` and
`python3 -m pytest -s /tmp/symprobe/link/test_probe.py` printed the paths of item: facts 2-3. item: fact 4: from `/tmp`,
`PYTHONPATH=/tmp/symprobe/link python3 -c 'import pkg.mod; print(pkg.mod.ROOT)'` printed `/tmp/symprobe/link`; from
`/tmp/symprobe/link`, the same command without `-P` printed `/tmp/symprobe/real`, and with `-P` printed
`/tmp/symprobe/link`.
