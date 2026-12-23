# Probe for leaf-types-save-round-trip.md

It writes `x.jpg` into the working directory.

```python
import io, sys, collections, dataclasses, enum, typing
import numpy as np, torch
from PIL import Image, JpegImagePlugin
print(torch.__version__, sys.version.split()[0], Image.__version__)
def rt(o):
    b=io.BytesIO(); torch.save(o,b); b.seek(0); return torch.load(b,weights_only=False)
def show(name,o,eq=None):
    try:
        r=rt(o)
        print(f"{name:34s} ok  {type(o).__module__}.{type(o).__qualname__} -> {type(r).__module__}.{type(r).__qualname__}  same_exact_type={type(r) is type(o)}", "eq=",(eq(o,r) if eq else o==r))
    except Exception as e: print(f"{name:34s} FAIL {type(e).__name__}: {str(e)[:150]}")
E=enum.Enum("E","A B"); E.__module__="__main__"
class SE(str,enum.Enum): X="x"
NT=collections.namedtuple("NT","a b"); NT.__module__="__main__"
class TNT(typing.NamedTuple):
    a:int
    b:tuple
@dataclasses.dataclass(frozen=True)
class Fr: a:torch.Tensor; n:int
@dataclasses.dataclass
class NoInit:
    a:int
    d:int=dataclasses.field(init=False)
    def __post_init__(self): self.d=self.a*2
img=Image.new("RGB",(5,4),(1,2,3)); img.info["k"]="v"
b=io.BytesIO(); img.save(b,"JPEG"); b.seek(0); jpg=Image.open(b)
ie=lambda a,c:(a.mode,a.size,a.tobytes())==(c.mode,c.size,c.tobytes())
show("PIL Image",img,ie); show("PIL L",Image.new("L",(3,3),7),ie)
p=Image.new("P",(3,3)); p.putpalette([1,2,3]*256); show("PIL P",p,ie)
show("JpegImageFile",jpg,ie)
b.seek(0); jpg2=Image.open(b); print("jpeg convert RGB ->",type(jpg2.convert("RGB")), "resize ->",type(jpg2.resize((2,2))))
sys.path.insert(0,"/app/external/diffusers/src")
from diffusers.utils import load_image
b.seek(0); open("x.jpg","wb").write(b.getvalue()); print("load_image ->",type(load_image("x.jpg")))
r=rt({"a":img,"b":[img]}); print("PIL identity at two places:", r["a"] is r["b"][0], "info",r["a"].info)
g=torch.Generator().manual_seed(3); torch.randn(5,generator=g)
r=rt([g,{"g":g}]); print("Generator identity:", r[0] is r[1]["g"], type(r[0]), r[0].device, "state eq", torch.equal(r[0].get_state(),g.get_state()), "next draw eq", torch.equal(torch.randn(9,generator=r[0]),torch.randn(9,generator=g)))
g=torch.Generator().manual_seed(3); torch.randn(1,dtype=torch.float64,generator=g) ; torch.normal(0.,1.,(1,),generator=g); r=rt(g); print("Generator cached normal:", torch.equal(torch.randn(3,generator=r),torch.randn(3,generator=g)))
print("reduce of generator:", g.__reduce__()[0], g.__reduce__()[1], [type(x) for x in g.__reduce__()[2]])
show("np array",np.arange(3.),lambda a,c:bool((a==c).all())); show("np.float64",np.float64(1.5)); show("np.int64",np.int64(3)); show("np.bool_",np.bool_(True))
show("torch.dtype",torch.bfloat16); show("torch.device",torch.device("cuda",1)); show("torch.Size",torch.Size([1,2])); show("memory_format",torch.contiguous_format); show("layout",torch.strided)
show("Enum",E.A); show("str Enum",SE.X); show("slice",slice(1,2)); show("range",range(3)); show("Ellipsis",...); show("bytes",b"ab"); show("complex",1j)
show("function",rt); show("lambda",lambda x:x)
show("NT",NT(1,2)); show("typing NT",TNT(1,(2,)));show("OrderedDict",collections.OrderedDict(b=1,a=2))
dd=collections.defaultdict(list); dd["z"].append(1); dd["a"].append(2); r=rt(dd); print("defaultdict", type(r), r.default_factory, list(r))
print("defaultdict lambda:"); show("defaultdict(lambda)",collections.defaultdict(lambda:0,{"a":1}))
r=rt({"b":1,"a":2,"c":{"z":0,"y":1}}); print("dict order",list(r),list(r["c"]))
f=Fr(torch.ones(2),3); r=rt([f,f]); print("frozen dataclass", type(r[0]) is Fr, r[0] is r[1], r[0].n)
n=NoInit(2); n.d=99; r=rt(n); print("init=False dataclass keeps d:", r.d, "(no __post_init__ at load)")
print("type checks: isinstance(torch.Size,tuple)",isinstance(torch.Size([1]),tuple),"has _fields",hasattr(torch.Size([1]),"_fields"), "np.float64 is float",isinstance(np.float64(1),float), "bool is int",isinstance(True,int))
t=torch.arange(6.); r=rt([t,t,(t[2:],)]); print("tensor identity", r[0] is r[1], "shared", r[0].untyped_storage()._cdata==r[2][0].untyped_storage()._cdata)
s="abc"*50; r=rt([s,s]); print("str ok", r[0]==s)
```
