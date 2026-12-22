# Code of `class-owner-wrapper-binding.md`

Appendix of [class-owner-wrapper-binding.md](class-owner-wrapper-binding.md). Started with `PYTHONPATH` set to `xDiT/tests/component/`. The first script compares the calls through a class, its objects, a subclass and the objects of the subclass for three rules of the installation.

```python
import functools, types, sys
from harness import call_tracking as ct
def fn(*a): return a
class Inner:
    def __init__(self,*a): self.a=a
    def __eq__(s,o): return type(o) is Inner and s.a==o.a
    def __repr__(s): return f"Inner{s.a}"
def make():
    class C:
        func=lambda self,x: ("func",x)
        static=staticmethod(lambda x:("static",x))
        clsm=classmethod(lambda cls,x:("clsm",cls.__name__,x))
        part=functools.partial(fn)
        builtin=len
        nested=Inner
        pm=functools.partialmethod(lambda self,y,x:("pm",y,x),7)
    class D(C): pass
    return C,D
def att(f):
    try: return f()
    except Exception as e: return f"{type(e).__name__}"
def spec(d): return isinstance(d,(staticmethod,classmethod))
def by_get(d): return isinstance(d,(staticmethod,classmethod)) or not hasattr(type(d),"__get__")
def notfunc(d): return not isinstance(d,types.FunctionType)
for name in ("func","static","clsm","part","builtin","nested","pm"):
    arg=[1]
    row=[]
    for rule in (None,spec,notfunc,by_get):
        C,D=make()
        if rule:
            r=ct.resolve_paths(types.SimpleNamespace(c=C),[f"c.{name}"]); assert not r.errors,r.errors
            t=r.paths[f"c.{name}"][-1].tracked; w=ct._make_attribute_wrapper(t.obj,None)
            d=ct._find_in_mro(C,name)[1]
            ct._base_set(C,name,staticmethod(w) if rule(d) else w)
        self_arg=name in("func","pm")
        row.append((att(lambda:getattr(C,name)(*((C(),arg) if self_arg else (arg,)))),att(lambda:getattr(C(),name)(arg)),att(lambda:getattr(D,name)(*((D(),arg) if self_arg else (arg,)))),att(lambda:getattr(D(),name)(arg))))
    print(name.ljust(8),"original",row[0])
    for n,r in zip(("spec 5.4.2","static unless function","static if no __get__"),row[1:]):
        print("   ",n.ljust(24),"same" if r==row[0] else r)
```

The second script is for fact 5. It installs the wrapper on the class first.

```python
import types

from harness import call_tracking as ct


class Handler:
    def __init__(self):
        self.log = []

    def counting_on(self):
        return True

    def start_call(self, element, args, kwargs):
        self.log.append(element)
        return ct._NOT_SELECTED


def attempt(call):
    try:
        return call()
    except Exception as exception:
        return f"{type(exception).__name__}: {exception}"


for inherited in (False, True):
    for name in "skm":

        class C:
            @staticmethod
            def s(x):
                return x

            @classmethod
            def k(cls, x):
                return cls.__name__

            def m(self, x):
                return x

        class D(C):
            pass

        cls = D if inherited else C
        root, handler = types.SimpleNamespace(c=cls), Handler()
        class_element, element = ct.resolve_paths(root, [f"c.{name}"]).paths[f"c.{name}"]
        wrapper = ct._make_attribute_wrapper(element.tracked.obj, name, handler)
        ct._base_set(cls, name, wrapper if name == "m" else staticmethod(wrapper))
        ct._install_attribute_wrapper(root, "c", class_element.tracked.obj, "c", handler)
        args = (cls(), 1) if name == "m" else (1,)
        print(cls.__name__, name, attempt(lambda: getattr(root.c, name)(*args)), handler.log)
        for other in set("sk") - {name}:
            print("  without a wrapper:", other, attempt(lambda: getattr(root.c, other)(1)))
        print("  isinstance:", attempt(lambda: isinstance(cls(), root.c)))
```
