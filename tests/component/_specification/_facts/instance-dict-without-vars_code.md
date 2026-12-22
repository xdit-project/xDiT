# Code of `instance-dict-without-vars.md`

Run it with `python`; it needs torch, but no GPU.

```python
import types, threading, functools, sys, collections, torch, unittest.mock
real_mro=type.__dict__["__mro__"].__get__; real_ns=type.__dict__["__dict__"].__get__
def find(cls,name):
    for c in real_mro(cls):
        ns=real_ns(c)
        if name in ns: return c, ns[name]
NATIVE=(types.GetSetDescriptorType, types.MemberDescriptorType)
print(sys.version)
class P: pass
class OwnDict: __dict__=property(lambda s:{})
class SubOwn(P): __dict__=property(lambda s:{})
class Slots: __slots__=("a","__dict__")
class NoD: __slots__=()
class Loc(threading.local): pass
class Fwd:
    def __init__(s,w): object.__setattr__(s,"wrapped",w)
    def __getattribute__(s,n): return getattr(object.__getattribute__(s,"wrapped"),n)
class M(types.ModuleType): pass
class D(dict): pass
class E(Exception): pass
objs=[P(),OwnDict(),SubOwn(),Slots(),NoD(),Loc(),Fwd(P()),M("m"),types.ModuleType("m"),D(),E(),torch.nn.Linear(1,1),torch.nn.Parameter(torch.ones(1)),torch.ones(1),lambda:0,functools.partial(len),types.SimpleNamespace(),unittest.mock.Mock(),torch.compile(torch.nn.Linear(1,1)),torch.jit.script(torch.nn.Linear(1,1)),len,3]
for o in objs:
    f=find(type(o),"__dict__")
    k=None if f is None else type(f[1]).__name__
    res=""
    if f and type(f[1]) in NATIVE:
        d=f[1].__get__(o)
        try:
            object.__setattr__(o,"zz_probe",1); res=f"{type(d).__name__} holds={dict.get(f[1].__get__(o),'zz_probe')}"; object.__delattr__(o,"zz_probe")
            res+=f" gone={'zz_probe' not in dict.keys(f[1].__get__(o))}"
        except Exception as e: res=f"write {type(e).__name__}: {str(e)[:50]}"
    print(type(o).__name__.ljust(18),k,res)


class Hiding(type):  # fact 1
    def __getattribute__(cls, name):
        if name in ("__mro__", "__dict__", "__set__"):
            raise AttributeError(name)
        return super().__getattribute__(name)


class Hidden(metaclass=Hiding):
    def __set__(self, obj, value):
        pass


print(hasattr(Hidden, "__set__"), find(Hidden, "__set__") is not None)  # False True


class State(dict):  # fact 6
    def get(self, key, default=None):
        return default


o = P()
o.__dict__ = State(fn=1)
print(vars(o).get("fn"), dict.get(vars(o), "fn"))  # None 1
```
