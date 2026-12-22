# Code: `setattr` on an xDiT scheduler wrapper

Appendix of [scheduler-setattr-forwarding.md](scheduler-setattr-forwarding.md). Started in `xDiT/tests/component/` with no visible GPU and `PYTHONPATH=$PWD:/app/xDiT`.

```python
from diffusers import DDIMScheduler
from xfuser.model_executor.schedulers.scheduling_ddim import xFuserDDIMSchedulerWrapper as W
from harness import call_tracking as ct
import torch

def specified_test(previous, name):
    """component_paths_4.md: 4.2.4.3 literally."""
    obj = getattr(previous, name); owner = obj.__self__
    had = name in vars(owner); old = vars(owner).get(name)
    w = ct._make_attribute_wrapper(obj, None)
    setattr(owner, name, w)
    held = vars(owner).get(name) is w
    read = getattr(previous, name) is w
    if (name in vars(owner)) != had or vars(owner).get(name) is not old:
        setattr(owner, name, old) if had else delattr(owner, name)
    return held, read

def base_test(previous, name):
    obj = getattr(previous, name); owner = obj.__self__
    w = ct._make_attribute_wrapper(obj, None)
    object.__setattr__(owner, name, w)
    held = vars(owner).get(name) is w; read = getattr(previous, name) is w
    object.__delattr__(owner, name)
    return held, read

def step(s):
    s.set_timesteps(4)
    x = torch.zeros(1, 4, 2, 2)
    try: return type(s.step(x, int(s.timesteps[0]), x)).__name__
    except BaseException as e: return f"{type(e).__name__}: {str(e)[:90]}"

import xfuser.model_executor.schedulers.base_scheduler as bs
bs.get_pipeline_parallel_world_size = bs.get_sequence_parallel_world_size = lambda: 1
class P: pass
for test in (specified_test, base_test):
    p = P(); p.scheduler = W(DDIMScheduler()); inner = p.scheduler.module
    print(test.__name__, "before:", step(p.scheduler))
    print("  held, read:", test(p.scheduler, "step"))
    print("  'step' in vars(wrapper), vars(inner):", "step" in vars(p.scheduler), "step" in vars(inner))
    print("  after:", step(p.scheduler))
```

The base setters on other kinds of owner objects:

```python
import types, functools, enum, dataclasses, threading
import torch
def kind(o): return type if isinstance(o, type) else object
def f(): pass
class A:
    @classmethod
    def cm(cls): return 1
class NS(torch.nn.Module): pass
@dataclasses.dataclass(frozen=True)
class Fr: x:int=0
for o in (A(), A, NS(), Fr(), types.ModuleType("m"), types.SimpleNamespace(), threading.local(), f, functools.partial(f), int):
    try:
        k=kind(o); k.__setattr__(o,"zz",f); ok=vars(o).get("zz") is f; k.__delattr__(o,"zz"); print(type(o).__name__, ok, "zz" in vars(o))
    except Exception as e: print(type(o).__name__, type(e).__name__, e)
```

The world sizes and the comparison of the setters (`OWNER` cases of item: fact 9):

```python
import torch, types
from diffusers import FlowMatchEulerDiscreteScheduler, DiffusionPipeline, UniPCMultistepScheduler
from xfuser.model_executor.schedulers.scheduling_flow_match_euler_discrete import xFuserFlowMatchEulerDiscreteSchedulerWrapper as E
import xfuser.model_executor.schedulers.base_scheduler as bs
from harness import call_tracking as ct

def step(s):
    s.set_timesteps(3)
    x = torch.zeros(1, 4)
    try: return type(s.step(x, s.timesteps[0], x)).__name__
    except BaseException as e: return type(e).__name__
for pp, sp in ((1,1),(1,8),(2,1)):
    bs.get_pipeline_parallel_world_size = lambda: pp
    bs.get_sequence_parallel_world_size = lambda: sp
    w = E(FlowMatchEulerDiscreteScheduler())
    r0 = step(w); i0 = w.module.step_index
    w = E(FlowMatchEulerDiscreteScheduler())
    setattr(w, "step", ct._make_attribute_wrapper(w.step, None))   # test wrapper that the specified undo leaves
    print(f"Euler pp={pp} sp={sp}: before {r0}; after leaked wrapper {step(w)}")
    w = E(FlowMatchEulerDiscreteScheduler()); calls=[]
    orig = w.step
    def counted(*a, **k): calls.append(1); return orig(*a, **k)
    object.__setattr__(w, "step", counted)
    print("   base setter: ", step(w), "calls seen", len(calls))

```

```python
import types, functools, copy, inspect, json
import torch
from diffusers import (DiffusionPipeline, FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler, AutoencoderKL, DDIMScheduler)
from xfuser.model_executor.schedulers.scheduling_ddim import xFuserDDIMSchedulerWrapper as W
from harness import call_tracking as ct

def base(o): return type if isinstance(o, type) else object
SET = {"setattr": (setattr, delattr), "base": (lambda o,n,v: base(o).__setattr__(o,n,v), lambda o,n: base(o).__delattr__(o,n))}

def test(previous, name, how):
    st, dl = SET[how]
    obj = getattr(previous, name)
    owner = obj.__self__ if isinstance(obj, types.MethodType) else previous
    for c in type(owner).__mro__:
        if name in c.__dict__:
            t = type(c.__dict__[name])
            if hasattr(t,"__set__") or hasattr(t,"__delete__"): return "refused: data descriptor"
            break
    had = name in vars(owner); old = vars(owner).get(name)
    w = ct._make_attribute_wrapper(obj, None)
    err = None; held = read = False
    try:
        st(owner, name, w); held = vars(owner).get(name) is w; read = getattr(previous, name) is w
    except Exception as e: err = f"{type(e).__name__}: {e}"[:110]
    finally:
        if (name in vars(owner)) != had or vars(owner).get(name) is not old:
            st(owner, name, old) if had else dl(owner, name)
    ok = (name in vars(owner)) == had and vars(owner).get(name) is old
    return f"applies={err is None and held and read} held={held} read={read} err={err} vars_restored={ok}"

class Pipe(DiffusionPipeline):
    def __init__(self, scheduler, vae):
        super().__init__(); self.register_modules(scheduler=scheduler, vae=vae)
    def encode_prompt(self, x): return x
    @classmethod
    def cm(cls): return 1
def newpipe():
    vae = AutoencoderKL(block_out_channels=(32,), norm_num_groups=32)
    return Pipe(UniPCMultistepScheduler(), vae)
def guard(p):
    orig = p.vae.decode
    @functools.wraps(orig)
    def decode_guard(*a, **k): return orig(*a, **k)
    p.vae.decode = decode_guard
def cfg(p): return json.dumps({k: str(v) for k, v in dict(p.config).items()}, sort_keys=True)
class Mod(torch.nn.Module):
    def __init__(s): super().__init__(); s.child = torch.nn.Linear(1,1); s.p = torch.nn.Parameter(torch.ones(1)); s.act = torch.nn.functional.silu
    def forward(s, x): return x
    def helper(s, x): return x
import dataclasses, threading
@dataclasses.dataclass(frozen=True)
class Frozen:
    f: object
class Strict:
    def __init__(s): object.__setattr__(s, "ready", 1)
    def __setattr__(s, n, v): raise AttributeError("read only")
    def m(s): return 1

for how in SET:
    print("=====", how)
    p = newpipe(); c0 = cfg(p)
    print("scheduler.step (UniPC, plain)", test(p.scheduler, "step", how))
    print("vae.decode (method)          ", test(p.vae, "decode", how))
    guard(p)
    print("vae.decode (xDiT-like fn)    ", test(p.vae, "decode", how))
    print("pipeline.encode_prompt       ", test(p, "encode_prompt", how), "config same:", cfg(p) == c0)
    print("pipeline.cm (classmethod)    ", test(p, "cm", how))
    # attribute of the pipeline that is also in its config, value only reachable by the attribute rule
    q = newpipe(); object.__setattr__(q, "scheduler", functools.partial(max, 1)); k0 = cfg(q)
    try: r = test(q, "scheduler", how)
    except Exception as e: r = f"PROPAGATES {type(e).__name__}: {e}"
    print("registered component=partial ", r, "config same:", cfg(q) == k0)
    m = Mod()
    for n in ("forward", "helper", "act"): print("module." + n.ljust(22), test(m, n, how))
    h = types.SimpleNamespace(); 
    class Holder(torch.nn.Module):
        pass
    x = Mod(); y = Mod(); object.__setattr__(y, "child", y.helper) # name clash with a child module
    print("module, name also a child    ", test(y, "child", how), "child modules same:", list(y._modules) == ["child"])
    print("xDiT scheduler wrapper.step  ", test(types.SimpleNamespace(s=0) and W(DDIMScheduler()), "step", how))
    print("frozen dataclass field fn    ", test(Frozen(len), "f", how))
    print("owner with raising __setattr__", test(Strict(), "m", how))
    print("SimpleNamespace fn           ", test(types.SimpleNamespace(f=len), "f", how))
    t = threading.local(); t.f = len
    print("threading.local fn           ", test(t, "f", how))
```

The class swap with both setters (item: fact 11):

```python
import dataclasses, threading
from unittest import mock
from harness import call_tracking as ct

def base(o, c): (type if issubclass(type(o), type) else object).__setattr__(o, "__class__", c)
def plain(o, c): o.__class__ = c

def swap(o, put):
    cls = type(o); sub = ct._SubclassTable().subclass_of(cls)
    try: put(o, sub)
    except Exception as e: return f"refused {type(e).__name__}, class kept={type(o) is cls}"
    swapped = type(o) is sub
    try: put(o, cls)
    except Exception as e: return f"swapped={swapped}, undo raises {type(e).__name__}"
    return f"swapped={swapped}, restored={type(o) is cls}"

@dataclasses.dataclass(frozen=True)
class Frozen:
    x: int = 0
    def __call__(self): return self.x
class Inner: pass
class Forwarding:
    def __init__(self): object.__setattr__(self, "inner", Inner())
    def __setattr__(self, name, value): setattr(self.inner, name, value)
    def __call__(self): return 1
class Local(threading.local):
    def __call__(self): return 1

for make in (Frozen, Forwarding, mock.Mock, Local):
    print(make.__name__, swap(make(), plain), "|", swap(make(), base))
```

The compiled module (item: fact 10), with the backend `eager`:

```python
import types, torch
from harness import call_tracking as ct

class M(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.fn = lambda x: x + 1
    def method(self, x): return x * 2
    def forward(self, x): return self.fn(x) + self.method(x)

class Handler:
    n = 0
    def counting_on(self): return True
    def start_call(self, *args): self.n += 1; return ct._NOT_SELECTED

for put in (setattr, object.__setattr__):
    for name in ("fn", "method", "forward"):
        m = M(); c = torch.compile(m, backend="eager"); original = getattr(c, name)
        owner = original.__self__ if isinstance(original, types.MethodType) else c
        h = Handler(); put(owner, name, ct._make_attribute_wrapper(original, "e", h))
        counts = []
        for call in (m, getattr(c, name), c):
            h.n = 0; call(torch.ones(1)); counts.append(h.n)
        print(put.__qualname__, name, type(owner).__name__, "module(x), path call, compiled(x):", counts)
```
