# Code of wraps-metadata-pitfalls.md

Run with `python -I` from any directory. The functions `old_descriptor_function()` and `old_attribute_wrapper()` are the controls: they make the function of the descriptor override and the attribute wrapper with the default `functools.wraps`, as call_tracking.py did before the fix of 2026-12-18. The runs labeled `installed` use call_tracking.py with the fix: `_CallOverride` sets only `__wrapped__`, and the attribute wrapper drops the copied `__signature__`. `(3, 1)` is the result of the call and the number of starts that the handler got.

```python
import sys, functools, inspect
sys.path.insert(0, "/app/xDiT/tests/component/harness")
import call_tracking as ct

class H:
    def __init__(self): self.on = True; self.objs = {}; self.starts = 0
    def counting_on(self): return self.on
    def element_of(self, o): return self.objs.get(id(o))
    def start_call(self, e, a, k): self.starts += 1; return "tok"
    def end_call(self, t, r, x): pass

def attempt(label, fn):
    try: print(label, fn())
    except Exception as e: print(label, f"{type(e).__name__}: {e}")

# Controls: the function of the descriptor override and the attribute wrapper as they were made with the default
# functools.wraps before the fix.
def old_descriptor_function(bound):
    return functools.wraps(bound)(lambda *a, **k: bound(*a, **k))
def old_attribute_wrapper(original):
    return functools.wraps(original)(lambda *a, **k: original(*a, **k))

# wraps-metadata-pitfalls.md: fact 1: a non-str __name__
class Target:
    __name__ = None
    def __call__(self, x): return x
class Component:
    __call__ = Target()
attempt("control, update_wrapper:", lambda: old_descriptor_function(Target()))
o = Component(); h = H(); h.objs[id(o)] = "E"; ct._install_class_swap(o, ct._SubclassTable(), h)
for on in (True, False):
    h.on = on; attempt(f"installed class swap, counting {on}:", lambda: (o(3), h.starts))
attempt("installed attribute wrapper creation:", lambda: ct._make_attribute_wrapper(Target(), "E"))

# wraps-metadata-pitfalls.md: facts 2-3: an explicit __signature__ on the function of a bound method
class C:
    @classmethod
    def __call__(cls, x, *, k=2): return x + k
    __call__.__func__.__signature__ = inspect.signature(__call__.__func__)
class Owner:
    def method(self, x): return x
    method.__signature__ = inspect.signature(method)
print("without interception:", inspect.signature(C()), inspect.signature(Owner().method))
print("control:", inspect.signature(old_descriptor_function(C().__call__)), inspect.signature(old_attribute_wrapper(Owner().method)))
o = C(); ct._install_class_swap(o, ct._SubclassTable(), H())
w = Owner(); ct._install_attribute_wrapper(w, "method", w.method, "E", H())
print("installed:", inspect.signature(o), inspect.signature(o.__call__), o(3), inspect.signature(w.method), w.method(4))
```

Output:

```text
control, update_wrapper: TypeError: __name__ must be set to a string object
installed class swap, counting True: (3, 1)
installed class swap, counting False: (3, 1)
installed attribute wrapper creation: TypeError: __name__ must be set to a string object
without interception: (x, *, k=2) (x)
control: (cls, x, *, k=2) (self, x)
installed: (x, *, k=2) (x, *, k=2) 5 (x) 4
```
