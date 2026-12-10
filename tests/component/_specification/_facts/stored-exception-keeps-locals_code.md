# Code of the experiment of [stored-exception-keeps-locals.md](stored-exception-keeps-locals.md)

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
