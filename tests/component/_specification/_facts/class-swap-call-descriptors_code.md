# Code of class-swap-call-descriptors.md

Run with `python -I` from any directory. The function `always_passes_object()` is the control: it makes an override that always passes the object, as `_make_subclass()` did at commit `d615133a`. The runs labeled `installed` use `_install_class_swap()` of the working tree; with `_CallOverride`, their results after the class swap are the results before it. `starts` counts the starts that the handler got; the control does not count.

```python
import sys, functools, inspect
sys.path.insert(0, "/app/xDiT/tests/component/harness")
import call_tracking as ct

class H:
    def __init__(self): self.on = True; self.objs = {}; self.starts = 0
    def counting_on(self): return self.on
    def element_of(self, o): return self.objs.get(id(o))
    def start_call(self, e, a, k): self.starts += 1; return ("tok", e)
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

def always_passes_object(cls):
    # Control: an override that always passes the object, as _make_subclass() did at commit d615133a.
    @functools.wraps(cls.__call__)
    def __call__(self, *args, **kwargs):
        return cls.__call__(self, *args, **kwargs)
    return type(cls)(cls.__name__, (cls,), {"__slots__": (), "__call__": __call__})

def run(label, C, swap):
    o = C()
    before = (o(3), str(inspect.signature(o)))
    h = H(); h.objs[id(o)] = "E"
    swap(o, h)
    for on in (True, False):
        h.on = on
        try: r = o(3)
        except Exception as e: r = f"{type(e).__name__}: {e}"
        print(label, C.__name__, "counting", on, "before", before, "after", r, str(inspect.signature(o)), "starts", h.starts)

for C in (Static, Klass, NonDesc):
    def control(o, h, C=C): o.__class__ = always_passes_object(C)
    run("control", C, control)
for C in (Static, Klass, NonDesc):
    def installed(o, h): ct._install_class_swap(o, ct._SubclassTable(), h)
    run("installed", C, installed)

# A __get__ that raises, and a __call__ that the class replaces after the installation
class Desc:
    def __get__(self, obj, owner=None):
        if obj is not None and obj.fail:
            raise ValueError("bind")
        return lambda x: x
class D:
    __call__ = Desc()
    fail = True
d = D(); h = H(); h.objs[id(d)] = "E"; ct._install_class_swap(d, ct._SubclassTable(), h)
try: d(1)
except ValueError as e: print("raising __get__:", repr(e), "starts", h.starts)
d.fail = False; print("next call:", d(2), "starts", h.starts)
class S:
    @staticmethod
    def __call__(x): return x
class F:
    def __call__(self, x): return x
for C, new in ((S, staticmethod(lambda x: x + 10)), (F, lambda self, x: x + 10)):
    o = C(); ct._install_class_swap(o, ct._SubclassTable(), H())
    C.__call__ = new
    print("replaced", C.__name__, "new object", C()(3), "swapped object", o(3))
```

Output:

```text
control Static counting True before (3, '(x)') after TypeError: Static.__call__() takes 1 positional argument but 2 were given () starts 0
control Static counting False before (3, '(x)') after TypeError: Static.__call__() takes 1 positional argument but 2 were given () starts 0
control Klass counting True before (('Klass', 3), '(x)') after TypeError: Klass.__call__() takes 2 positional arguments but 3 were given () starts 0
control Klass counting False before (('Klass', 3), '(x)') after TypeError: Klass.__call__() takes 2 positional arguments but 3 were given () starts 0
control NonDesc counting True before (('callobj', (3,)), '(*a)') after ('callobj', (<__main__.NonDesc object at 0x...>, 3)) (*a) starts 0
control NonDesc counting False before (('callobj', (3,)), '(*a)') after ('callobj', (<__main__.NonDesc object at 0x...>, 3)) (*a) starts 0
installed Static counting True before (3, '(x)') after 3 (x) starts 1
installed Static counting False before (3, '(x)') after 3 (x) starts 1
installed Klass counting True before (('Klass', 3), '(x)') after ('Klass', 3) (x) starts 1
installed Klass counting False before (('Klass', 3), '(x)') after ('Klass', 3) (x) starts 1
installed NonDesc counting True before (('callobj', (3,)), '(*a)') after ('callobj', (3,)) (*a) starts 1
installed NonDesc counting False before (('callobj', (3,)), '(*a)') after ('callobj', (3,)) (*a) starts 1
raising __get__: ValueError('bind') starts 0
next call: 2 starts 1
replaced S new object 13 swapped object 3
replaced F new object 13 swapped object 13
```
