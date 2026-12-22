# A call in a `finally` clause can fail at the recursion limit

## Facts

With Python `3.12.3`:

1. A `finally` clause that calls a Python function, which then calls `os._exit()`, does not always end the process. If the function with the clause uses the last frame below the recursion limit, the call raises `RecursionError`, which leaves the clause.
2. If a caller with free frames catches this `RecursionError`, the process continues.
3. With one more free frame, the same clause ends the process.
4. A `finally` clause that calls `os._exit()` directly ends the process also in the state of fact 1, because a call of a C function needs no Python frame.

Limits: the limit was the default 1000. An exhausted C stack was not tested.

## Consequences

1. A helper that ends the process and promises never to raise cannot keep this promise when its caller is at the recursion limit.
2. Code that must end the process also in this state calls `os._exit()` directly in its own `finally` clause.
3. The state needs a recursion that is almost at the limit, so it matters only for code that recurses without end.

## How the facts were established

[CPU probe](finally-exit-recursion-limit_code.md) on 2026-12-22 with `/venv/bin/python -I` (Python 3.12.3).
