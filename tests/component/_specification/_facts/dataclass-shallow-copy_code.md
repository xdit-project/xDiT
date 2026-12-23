# Code of the probes of dataclass-shallow-copy.md

Start of each probe: `python probe.py` (CPU only).

## Probe 1: an attribute of a hand-written `__slots__`

```python
import copy,dataclasses,io,torch
def attrs(o): return {f.name:getattr(o,f.name) for f in dataclasses.fields(o)}|getattr(o,"__dict__",{})
class Base: __slots__=("h",)          # a hand-written slot that is not a field
@dataclasses.dataclass
class Plain(Base): a:object
@dataclasses.dataclass(slots=True)
class Slots(Base): a:object
@dataclasses.dataclass(frozen=True)
class Frozen(Base): a:object
@dataclasses.dataclass(frozen=True,slots=True)
class FrozenSlots(Base): a:object
def attempt(f):
    try: return f()
    except Exception as e: return type(e).__name__
def rebuild(o,new):
    n=new(o)
    for k,v in attrs(o).items(): object.__setattr__(n,k,v.double())
    return n
def trip(o): b=io.BytesIO(); torch.save(o,b); b.seek(0); return torch.load(b,weights_only=False)
state=lambda x: x if isinstance(x,str) else ("h present" if hasattr(x,"h") else "h missing")
for C in (Plain,Slots,Frozen,FrozenSlots):
    o=C(torch.arange(3.)); object.__setattr__(o,"h",torch.ones(1))
    print(f"{C.__name__:12}",
          "| object.__new__ copy:",state(attempt(lambda:rebuild(o,lambda x:object.__new__(type(x))))),
          "| copy.copy copy:",state(attempt(lambda:rebuild(o,copy.copy))),
          "| save and load of the original:",state(attempt(lambda:trip(o))))
```

## Probe 2: `copy.copy()` with the attribute list for the other classes

Each class printed `correct=True init_or_post_init_ran=False`.

```python
import copy, dataclasses, functools, torch
def attrs(o): return {f.name: getattr(o, f.name) for f in dataclasses.fields(o)} | getattr(o, "__dict__", {})
calls = {"init": 0, "post": 0}
@dataclasses.dataclass
class Plain: a: object
@dataclasses.dataclass(frozen=True)
class Frozen: a: object
@dataclasses.dataclass(slots=True)
class Slots: a: object
@dataclasses.dataclass(frozen=True, slots=True)
class FrozenSlots: a: object
@dataclasses.dataclass
class InitFalse:
    a: object
    b: object = dataclasses.field(init=False)
    def __post_init__(self): calls["post"] += 1; self.b = self.a + 1
@dataclasses.dataclass
class WithInitVar:
    a: object
    s: dataclasses.InitVar[int]
    def __post_init__(self, s): calls["post"] += 1; self.extra = self.a * s
@dataclasses.dataclass
class Cached:
    a: object
    @functools.cached_property
    def c(self): return self.a + 2
@dataclasses.dataclass(init=False)
class OwnInit:
    a: object
    def __init__(self, a): calls["init"] += 1; self.a = a
t = torch.arange(3.)
objs = [Plain(t), Frozen(t), Slots(t), FrozenSlots(t), InitFalse(t), WithInitVar(t, 3), Cached(t), OwnInit(t)]
objs[6].c
for o in objs:
    before = dict(calls); old = attrs(o)
    n = copy.copy(o)
    for k, v in attrs(o).items(): object.__setattr__(n, k, v.double())
    new = attrs(n)
    ok = (type(n) is type(o) and list(new) == list(old) and all(v.dtype == torch.float64 and torch.equal(v, old[k].double()) for k, v in new.items())
          and all(attrs(o)[k] is old[k] and old[k].dtype == torch.float32 for k in old))
    print(f"{type(o).__name__:12} attributes={list(new)} correct={ok} init_or_post_init_ran={calls != before}")
```
