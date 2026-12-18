# Code of hooked-module-breaks-pickle.md

Run with `python -I` from any directory.

```python
import sys, io, pickle, dataclasses
sys.path.insert(0, "/app/xDiT/tests/component/harness")
import torch
import call_tracking as ct

class H:
    def counting_on(self): return True
    def element_of(self, o): return None
    def start_call(self, e, a, k): return "tok"
    def end_call(self, t, r, x): pass

def attempt(label, fn):
    try: fn(); print(label, "ok")
    except Exception as e: print(label, type(e).__name__, e)

m = torch.nn.Identity(); ct._install_hooks(m, "M", H())
attempt("module pickle", lambda: pickle.dumps(m))
attempt("module torch.save", lambda: torch.save(m, io.BytesIO()))

@dataclasses.dataclass
class D:
    n: int
    def meth(self): return self.n
d = D(1)
ct._install_attribute_wrapper(d, "meth", d.meth, "E", H())
attempt("dataclass pickle", lambda: pickle.dumps((d,)))
attempt("dataclass torch.save", lambda: torch.save((d,), io.BytesIO()))
attempt("field values torch.save", lambda: torch.save({".n": d.n}, io.BytesIO()))
attempt("new dataclass torch.save", lambda: torch.save(D(d.n), io.BytesIO()))

class R:
    def __call__(self): return 1
    def __reduce__(self): return (R, ())
r = R(); ct._install_class_swap(r, ct._SubclassTable(), H())
attempt("class swap with __reduce__", lambda: pickle.dumps(r))

class R1:
    def __call__(self): return 1
    def __reduce__(self): return (type(self), ())
r1 = R1()
attempt("type(self) before the class swap", lambda: pickle.dumps(r1))
ct._install_class_swap(r1, ct._SubclassTable(), H())
attempt("type(self) after the class swap", lambda: pickle.dumps(r1))
```
