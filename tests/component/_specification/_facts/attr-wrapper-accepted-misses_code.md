# Code of `attr-wrapper-accepted-misses.md`

Appendix of [attr-wrapper-accepted-misses.md](attr-wrapper-accepted-misses.md). Started with `PYTHONPATH` set to `xDiT/tests/component/`. It prints, for each call, the elements whose wrapper the call reached.

```python
from types import SimpleNamespace as NS
from harness import call_tracking as ct

class Handler:
    def __init__(self): self.log = []
    def counting_on(self): return True
    def element_of(self, obj): return None
    def start_call(self, element, args, kwargs): self.log.append(element); return ct._NOT_SELECTED
    def end_call(self, token, result, exception): pass

def install(root, *paths):
    handler, resolution = Handler(), ct.resolve_paths(root, list(paths))
    assert not resolution.errors
    seen = []
    for elements in resolution.paths.values():
        for element in elements:
            t = element.tracked
            if t is not None and t.mechanism is ct.Mechanism.ATTRIBUTE_WRAPPER and t not in seen:
                seen.append(t)
                ct._install_attribute_wrapper(t.owner, t.name, t.obj, t.name, handler)
    return handler.log

class Inner:
    def run(self, x): return self.fn(x)
    def method(self, x): return x
    def run_method(self, x): return self.method(x)
class Forwarder:
    def __init__(self, module): self.module = module
    def __getattr__(self, name): return getattr(self.module, name)
inner = Inner(); inner.fn = lambda x: x
pipe = Forwarder(inner)
log = install(NS(pipe=pipe), "pipe.fn", "pipe.method")
for call in (pipe.fn, pipe.run, pipe.method, pipe.run_method): log.clear(); call(1); print("1", call.__name__, log)

def make():
    def f(x): return x
    f.g = lambda x: x
    return NS(a=NS(f=f))
root = make(); log = install(root, "a.f.g"); root.a.f.g(1); print("2 f first", log)
root = make(); f = root.a.f; log = install(NS(f_owner=f), "f_owner.g") ; root.a.f.g(1); print("2 only g", log)

class C:
    @staticmethod
    def s(x): return x
    @classmethod
    def k(cls, x): return x
    def m(self, x): return x
log = install(NS(c=C), "c.s", "c.k", "c.m")
for name in "skm":
    for label, target in (("class", C), ("object", C())):
        args = (C(), 1) if name == "m" and label == "class" else (1,)
        log.clear()
        try: getattr(target, name)(*args); result = "ok"
        except TypeError as e: result = f"TypeError: {e}"
        print("3", name, label, log, result)

root = make(); log = []; handler = Handler(); handler.log = log
for element in reversed(ct.resolve_paths(root, ["a.f.g"]).paths["a.f.g"]):
    t = element.tracked
    if t is not None: ct._install_attribute_wrapper(t.owner, t.name, t.obj, t.name, handler)
root.a.f.g(1); print("2 g first", log)

class D:
    @staticmethod
    def s(x): return x
ct._base_set(D, "s", staticmethod(ct._make_attribute_wrapper(D.s, "s", handler)))
log.clear(); D.s(1); D().s(1); print("3 staticmethod(wrapper)", log)
```

## A class as an element

Run it in `tests/component`. It installs the wrappers of both elements of `c.s`.

```python
import types

from harness import call_tracking as ct


class Handler:
    def counting_on(self):
        return False


class Base:
    @staticmethod
    def s(x):
        return x


class Derived(Base):
    pass


root = types.SimpleNamespace(c=Derived)
for element in ct.resolve_paths(root, ["c.s"]).paths["c.s"]:
    tracked = element.tracked
    ct._install_attribute_wrapper(tracked.owner, tracked.name, tracked.obj, tracked, Handler())
for call in (lambda: root.c.s(1), lambda: Derived().s(1), lambda: isinstance(1, root.c)):
    try:
        print(call())
    except Exception as exception:
        print(type(exception).__name__, exception)
```
