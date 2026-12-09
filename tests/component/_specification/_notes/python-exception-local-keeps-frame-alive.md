# An exception stored in a local variable keeps the frame and its locals alive

## Fact

If a function stores a caught exception in a local variable that outlives the `except` clause (for example
`failure = (status, e)`), then after the function returns, the objects that its local variables referred to stay
alive until the cyclic garbage collector runs. Reason: `e.__traceback__` refers to the frame of the function, and
that frame refers to the local variable that holds `e`, which makes a reference cycle. Storing only text (for example
`f"{type(e).__name__}: {e}"` and the formatted traceback) does not make the cycle. The Python language reference
describes the same cycle as the reason why `except ... as e` deletes `e` at the end of the clause (The `try`
statement).

## How it was established

Experiment on 2026-12-09, Python 3.12.3 (`/venv/bin/python -I`), with the garbage collector disabled:

```python
import gc, weakref
class Big: pass
def proc():
    big = Big(); ref = weakref.ref(big); failure = None
    try: raise RuntimeError("x")
    except Exception as e: failure = ("STATUS", e)
    return ref
def proc_text():
    big = Big(); ref = weakref.ref(big); failure = None
    try: raise RuntimeError("x")
    except Exception as e: failure = ("STATUS", f"{type(e).__name__}: {e}")
    return ref
gc.disable()
r = proc();      r() is not None   # True: still alive after the return
gc.collect();    r() is not None   # False
r = proc_text(); r() is not None   # False: freed at the return
```

## Consequences

1. Code that must free large objects at once, for example the device tensors of the inputs and the result of a
   replay, must not keep a caught exception after its `except` clause. It keeps the texts that it needs instead
   ([instance_a.md](../instance_a.md), section 7.2). The cyclic garbage collector does not see device memory
   pressure, so the memory can stay in use for a long time.
2. The traceback also refers to the frames of the called component, so the cycle keeps their local tensors alive too.
