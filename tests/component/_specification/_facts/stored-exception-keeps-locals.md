# An exception stored in a local variable keeps the frame and its locals alive

## Facts

If a function stores a caught exception in a local variable that outlives the `except` clause (for example
`failure = (status, e)`), then after the function returns, the objects that its local variables referred to stay
alive until the cyclic garbage collector runs. Reason: `e.__traceback__` refers to the frame of the function, and
that frame refers to the local variable that holds `e`, which makes a reference cycle. Storing only text (for example
`f"{type(e).__name__}: {e}"` and the formatted traceback) does not make the cycle. The Python language reference
describes the same cycle as the reason why `except ... as e` deletes `e` at the end of the clause (The `try`
statement).

## Consequences

1. Code that must free large objects at once, for example device tensors, must not keep a caught exception after its
   `except` clause. It keeps only the texts that it needs. The cyclic garbage collector does not see device memory
   pressure, so the memory can stay in use for a long time.
2. The traceback also refers to the frames of the called functions, so the cycle keeps their local tensors alive too.

## How the facts were established

Experiment on 2026-12-09, Python 3.12.3 (`/venv/bin/python -I`), with the garbage collector disabled. The script
([stored-exception-keeps-locals_code.md](stored-exception-keeps-locals_code.md)) holds a `weakref` to a local object
of two functions: one stores `("STATUS", e)`, the other stores only the text of `e`. For the first function, the
object is still alive after the return and is freed only by `gc.collect()`; for the second, it is freed at the return.
