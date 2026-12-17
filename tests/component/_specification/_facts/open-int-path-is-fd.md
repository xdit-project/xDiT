# `open()` takes an `int` or `bool` path as a file descriptor

## Facts

With Python `3.12.3`:

1. `open(True)` and `open(1)` open file descriptor 1, and `open(False)` opens file descriptor 0. The file object has
   `closefd=True` (default), its `name` is the given value, and no warning is issued.
2. `close()` of that file object, also at the end of a `with` block, closes the file descriptor of the process.
3. `os.fspath(True)` and `os.fspath(1)` raise `TypeError`, and neither value is an instance of `os.PathLike`.

## Consequences

1. A path parameter that reaches `open()` without a type check makes a `bool` or `int` value read and then close the
   standard input or output of the process (for example in the entry helper of `harness/ci_shared.py`).
2. A type check of a path parameter must reject `bool` and `int` before the value reaches `open()`; `os.fspath()`
   rejects them.

## How the facts were established

[CPU probe](open-int-path-is-fd_code.md) on 2026-12-17 with `python -I` (Python 3.12.3). The probe redirected the
descriptor to a pipe with `os.dup2()` before each `open()` and restored it afterwards.
