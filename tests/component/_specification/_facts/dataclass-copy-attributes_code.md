# Code of the probe of dataclass-copy-attributes.md

Start: `python walk.py` (CPU only).

```python
import dataclasses as D, functools, io, torch, sys
sys.path.insert(0,"/app/xDiT")
T=torch.Tensor
@D.dataclass
class Plain: a:T; n:int=3
@D.dataclass(frozen=True)
class Frozen: a:T
@D.dataclass(slots=True)
class Slots: a:T; b:T
@D.dataclass(frozen=True,slots=True)
class FrozenSlots: a:T
@D.dataclass
class NoInit:
    a:T; d:T=D.field(init=False)
    def __post_init__(s): s.d=s.a*2
@D.dataclass
class Init:
    a:T; k:D.InitVar[int]
    def __post_init__(s,k): s.extra=s.a*k          # attribute that is not a field
@D.dataclass
class Cached:
    a:T
    @functools.cached_property
    def c(s): return s.a+1
class Base: __slots__=("h",)
@D.dataclass(slots=True)
class HandSlot(Base):
    a:T
    def __post_init__(s): s.h=s.a+1
@D.dataclass
class Other:
    a:T
    def __post_init__(s): s.o=object()
def attributes(v):
    return {f.name:getattr(v,f.name) for f in D.fields(v)} | getattr(v,"__dict__",{})
def rebuild(v,replace):
    memo={}
    def go(x):
        if isinstance(x,(int,float,str,type(None))): return x
        if id(x) in memo: return memo[id(x)]
        if isinstance(x,T): r=replace(x)
        elif type(x) in (list,tuple): r=type(x)(go(i) for i in x)
        elif D.is_dataclass(x):
            r=object.__new__(type(x))
            for n,y in attributes(x).items(): object.__setattr__(r,n,go(y))
        else: raise ValueError(f"rejected {type(x).__name__}")
        memo[id(x)]=r; return r
    return go(v)
def tens(v,p=""):
    if isinstance(v,T): return {p:v}
    r={}
    if type(v) in (list,tuple):
        for i,y in enumerate(v): r|=tens(y,f"{p}[{i}]")
    elif D.is_dataclass(v):
        for n,y in attributes(v).items(): r|=tens(y,f"{p}.{n}")
    return r
from xfuser.model_executor.layers.attention_mask import AttentionMaskWithMeta
from xfuser.model_executor.models.transformers.transformer_ltx_video import _TextKeys
late=Plain(torch.zeros(2,dtype=torch.bfloat16)); late.hint=torch.ones(2,dtype=torch.bfloat16)
t=lambda:torch.arange(4,dtype=torch.bfloat16)
c=Cached(t()); c.c
b=lambda x:x.float() if x.dtype==torch.bfloat16 else x
m=AttentionMaskWithMeta(torch.ones(1,1,1,4,dtype=torch.bool),torch.arange(4),torch.tensor([0,4],dtype=torch.int32),4)
objs=[late,Plain(t()),Frozen(t()),Slots(t(),t()),FrozenSlots(t()),NoInit(t()),Init(t(),2),c,HandSlot(t()),Other(t()),m,_TextKeys(None,(t(),t()))]
for o in objs:
    n=type(o).__name__
    try:
        before={k:(id(x),x.dtype) for k,x in tens(o).items()}
        f=io.BytesIO(); torch.save(o,f); f.seek(0); l=torch.load(f,weights_only=False)
        same=list(tens(l))==list(before)
        r=rebuild(l,b)
        ok=type(r) is type(o) and list(tens(r))==list(before) and all(x.dtype!=torch.bfloat16 for x in tens(r).values())
        un=before=={k:(id(x),x.dtype) for k,x in tens(o).items()}
        print(n,"attrs",list(attributes(o)),"walk order after load",same,"all cast",ok,"arg unchanged",un, "| extra attr h:",hasattr(r,"h") if n=="HandSlot" else "-")
    except Exception as e: print(n,"->",type(e).__name__,e)
    try:
        q=type(o)(**{f.name:getattr(o,f.name) for f in D.fields(o)}); lost=set(attributes(o))-set(attributes(q))
        print("    constructor call: ok, lost attributes:",lost or "none")
    except Exception as e: print("    constructor call:",type(e).__name__,e)
```
