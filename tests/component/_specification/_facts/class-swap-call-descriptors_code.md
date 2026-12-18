# Code of class-swap-call-descriptors.md

Run with `python -I` from any directory.

```python
import sys, inspect
sys.path.insert(0, "/app/xDiT/tests/component/harness")
import call_tracking as ct

class H:
    def __init__(self): self.on = True; self.objs = {}
    def counting_on(self): return self.on
    def element_of(self, o): return self.objs.get(id(o))
    def start_call(self, e, a, k): return ("tok", e)
    def end_call(self, t, r, x): pass

class Static:
    @staticmethod
    def __call__(x): return x
class Klass:
    @classmethod
    def __call__(cls, x): return (cls.__name__, x)
class CallObj:
    def __call__(self, *a): return ("callobj", a)
class NonDesc:
    __call__ = CallObj()

for C in (Static, Klass, NonDesc):
    o = C()
    before = inspect.signature(o) if C is not NonDesc else None
    r0 = o(3)
    t = ct._SubclassTable(); h = H(); h.objs[id(o)] = "E"
    ct._install_class_swap(o, t, h)
    for on in (True, False):
        h.on = on
        try: r = o(3)
        except Exception as e: r = f"{type(e).__name__}: {e}"
        print(C.__name__, on, r0, r)
    print(before, inspect.signature(o))
```
