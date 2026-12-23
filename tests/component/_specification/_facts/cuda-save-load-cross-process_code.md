# Code of the probe of cuda-save-load-cross-process.md

Start: `/opt/brr/brr run --gpus 2 -- bash run.sh`, with the four files in one directory.

`run.sh`:

```bash
set -u
D=$(mktemp -d /tmp/step17_gpu_probe/data.XXXX)
fp(){ python -c "import socket;s=socket.socket();s.bind(('localhost',0));print(s.getsockname()[1])"; }
export PYTHONPATH=/tmp/step17_gpu_probe:/app/xDiT HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 PYTHONDONTWRITEBYTECODE=1
for m in A B; do
 timeout --kill-after=20s 4m torchrun --nnodes=1 --node_rank=0 --master_addr=localhost --master_port=$(fp) --nproc_per_node=2 probe.py $m $D; echo "exit $m $?"
done
```

`probe_types.py`:

```python
import collections
NT=collections.namedtuple("NT","x y")
```

`proto.py`:

```python
"""Prototype of the proposed data_files.py format and functions; probe only."""
import collections, dataclasses, json, torch, PIL.Image
LEAVES=(float,int,bool,str,type(None),torch.Generator,PIL.Image.Image)
def supported(t):
    return (type(t) in (torch.Tensor,torch.nn.Parameter) and t.layout==torch.strided and not t.is_nested
            and t.device.type in ("cpu","cuda") and not t.is_quantized)
def is_nt(v): return isinstance(v,tuple) and hasattr(type(v),"_fields")
def children(v):
    if type(v) in (tuple,list) or is_nt(v): return [(f"[{i}]",x) for i,x in enumerate(v)]
    if type(v) in (dict,collections.OrderedDict,collections.defaultdict):
        assert all(type(k) is str for k in v); return [(f"[{json.dumps(k)}]",x) for k,x in v.items()]
    if dataclasses.is_dataclass(v) and not isinstance(v,type) and not isinstance(v,collections.abc.Mapping):
        return [("."+f.name,getattr(v,f.name)) for f in dataclasses.fields(v)]
    raise TypeError(type(v))
def input_tensors(args,kwargs):
    out={};seen=set()
    def walk(n,v):
        if isinstance(v,torch.Tensor):
            assert supported(v),n
            if id(v) not in seen: seen.add(id(v)); out[n]=v
        elif not isinstance(v,LEAVES):
            for s,x in children(v): walk(n+s,x)
    walk("args",args);walk("kwargs",kwargs);return out
def rebuild(args,kwargs,replace):
    memo={}
    def go(v):
        if isinstance(v,LEAVES): return v
        if id(v) in memo: return memo[id(v)]
        if isinstance(v,torch.Tensor): r=replace(v)
        else:
            c=[go(x) for _,x in children(v)]
            if is_nt(v): r=type(v)(*c)
            elif type(v) in (tuple,list): r=type(v)(c)
            elif type(v) is collections.defaultdict: r=collections.defaultdict(v.default_factory,zip(v,c))
            elif type(v) in (dict,collections.OrderedDict): r=type(v)(zip(v,c))
            else: r=type(v)(**{f.name:x for f,x in zip(dataclasses.fields(v),c)})
        memo[id(v)]=r;return r
    return go(args),go(kwargs)
def save_inputs(path,args,kwargs,rng):
    ptrs={n:t.data_ptr() for n,t in input_tensors(args,kwargs).items()}
    with open(path,"xb") as f: torch.save({"args":args,"kwargs":kwargs,"rng_states":rng,"data_ptrs":ptrs},f)
def read_inputs(path):
    with open(path,"rb") as f: d=torch.load(f,weights_only=False)
    assert type(d) is dict and list(d)==["args","kwargs","rng_states","data_ptrs"]
    assert list(input_tensors(d["args"],d["kwargs"]))==list(d["data_ptrs"]);return d
def flatten(v,n=""):
    if isinstance(v,(torch.Tensor,float,int,bool,str,type(None))): return {n:v}
    r={}
    for s,x in children(v): r.update(flatten(x,n+s))
    return r
def save_outputs(path,res):
    o={}
    for n,t in flatten(res).items():
        if isinstance(t,torch.Tensor):
            t=t.detach().cpu()
            if t.untyped_storage().nbytes()>t.numel()*t.element_size(): t=t.clone()
        o[n]=t
    with open(path,"xb") as f: torch.save(o,f)
def read_outputs(path):
    with open(path,"rb") as f: return torch.load(f,map_location="cpu",weights_only=False)
def byte_view(t):
    x=t.detach().resolve_conj().resolve_neg().cpu().reshape(-1)
    if x.stride(0)!=1: x=x.clone(memory_format=torch.contiguous_format)
    return x.view(torch.uint8)
def same(a,b): return a.dtype==b.dtype and a.shape==b.shape and torch.equal(byte_view(a),byte_view(b))
def cast(args,kwargs,dtype=torch.float32):
    st={}
    def rep(t):
        if not t.is_floating_point() or torch.finfo(t.dtype).eps<=torch.finfo(dtype).eps: return t
        k=t.untyped_storage()._cdata
        if k not in st:
            whole=torch.empty(0,dtype=t.dtype,device=t.device).set_(t.untyped_storage())
            st[k]=whole.to(dtype)
        return torch.empty(0,dtype=dtype,device=t.device).set_(st[k].untyped_storage(),t.storage_offset(),t.size(),t.stride())
    return rebuild(args,kwargs,rep)
def layout(t): return (t.dtype,t.device,tuple(t.shape),t.stride(),t.storage_offset(),t.untyped_storage().nbytes())
```

`probe.py`:

```python
import sys,os,collections,traceback,torch,torch.distributed as dist,PIL.Image,io,hashlib
from proto import *
mode,d=sys.argv[1:3]
r=int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(r); dev=torch.device("cuda",r)
dist.init_process_group("nccl",device_id=dev)
bad=0
def ck(name,ok,extra=""):
    global bad; bad+=not ok
    print(f"[{mode} r{r}] {'ok  ' if ok else 'FAIL'} {name} {extra}",flush=True)
def raises(name,f):
    try: f(); print(f"[{mode} r{r}] note {name}: no error",flush=True)
    except Exception as e: print(f"[{mode} r{r}] note {name}: {type(e).__name__}: {str(e)[:130]}",flush=True)
from xfuser.model_executor.layers.attention_mask import AttentionMaskWithMeta
from xfuser.model_executor.models.transformers.transformer_ltx_video import _TextKeys
from diffusers import WanTransformer3DModel, FlowMatchEulerDiscreteScheduler
import probe_types
def model(dtype):
    torch.manual_seed(0)
    m=WanTransformer3DModel(patch_size=(1,2,2),num_attention_heads=2,attention_head_dim=12,in_channels=16,out_channels=16,text_dim=32,freq_dim=256,ffn_dim=64,num_layers=2,cross_attn_norm=True,qk_norm="rms_norm_across_heads",rope_max_seq_len=32)
    return m.to(dev,torch.bfloat16).to(dtype).eval()
def sched_step(noise,t,x,generator,sigmas):
    s=FlowMatchEulerDiscreteScheduler(stochastic_sampling=True); s.set_timesteps(4,device=dev)
    return s.step(noise,s.timesteps[1],x,return_dict=False,generator=generator)[0]
def rand_comp(x,g):   # default CPU, default CUDA and explicit generator
    return (x+torch.randn_like(x)+torch.randn(x.shape,device=dev,generator=g)+torch.randn(x.shape).to(dev), {"n":3,"f":float("nan")})
def rng(): return torch.get_rng_state(),torch.cuda.get_rng_state(dev)
def setr(s): torch.set_rng_state(s[0]); torch.cuda.set_rng_state(s[1],dev)
p=lambda n:f"{d}/r{r}_{n}"
with torch.inference_mode():
  if mode=="A":
    base=torch.randn(8,64,device=dev,dtype=torch.bfloat16); g=torch.Generator(dev).manual_seed(5); torch.randn(7,device=dev,generator=g)
    cg=torch.Generator().manual_seed(6); torch.randn(3,generator=cg)
    img=PIL.Image.effect_noise((64,48),60).convert("RGB"); b=io.BytesIO(); img.save(b,"JPEG"); b.seek(0); jpg=PIL.Image.open(b)
    v=base[2:5,::2]; mask=AttentionMaskWithMeta(torch.ones(1,1,1,4,dtype=torch.bool,device=dev),torch.arange(4,device=dev),torch.tensor([0,4],dtype=torch.int32,device=dev),4)
    args=(v,base.T,[g,cg,g],probe_types.NT(base.view(-1),jpg)); ts=torch.arange(5,device=dev)[3].expand(1)
    kw={"b":v,"img":[img,img],"m":mask,"k":_TextKeys(None,(base[0],base[1])),"t":ts,"od":collections.OrderedDict(z=None,a=1.5),"dd":collections.defaultdict(list,q=[True,"s"]),"half":base[0].float()}
    torch.save({n:layout(t) for n,t in input_tensors(args,kw).items()},p("layout"));
    torch.save({n:t.cpu() for n,t in input_tensors(args,kw).items()},p("vals"))
    st=rng(); save_inputs(p("mix.pt"),args,kw,st)
    print("rng sizes",f"cpu={st[0].numel()} cuda={st[1].numel()} on {st[1].device}")
    exp=[torch.randn(1000,device=dev,generator=g).cpu(),torch.randn(9,device=dev,generator=g).cpu(),torch.randn(50,generator=cg)]
    torch.save((exp,g.initial_seed(),img.tobytes(),jpg.tobytes(),type(jpg).__name__),p("exp"))
    # component with every kind of randomness
    g2=torch.Generator(dev).manual_seed(9); torch.rand(4,device=dev,generator=g2); x=torch.randn(4,1000,device=dev)
    save_inputs(p("rand.pt"),(x,g2),{},rng()); save_outputs(p("rand.out.pt"),rand_comp(x,g2))
    # real scheduler step with a generator
    n=torch.randn(1,16,8,8,device=dev); g3=torch.Generator(dev).manual_seed(11)
    save_inputs(p("sched.pt"),(n,None,x[:1,:64].expand(1,64).reshape(1,1,8,8).expand(1,16,8,8)),{"generator":g3},rng())
    save_outputs(p("sched.out.pt"),sched_step(n,None,x[:1,:64].reshape(1,1,8,8).expand(1,16,8,8),g3,None))
    # small real Wan transformer, captured by hooks
    m=model(torch.bfloat16); calls=[]
    def pre(mod,a,k,name): i=len(calls); calls.append(name); save_inputs(p(f"wan_{i}_{name}.pt"),a,k,rng()); mod._i=i
    def post(mod,a,k,o,name): save_outputs(p(f"wan_{mod._i}_{name}.out.pt"),o)
    hs=[]
    from functools import partial
    for name,mod in (("t",m),("blk",m.blocks[0]),("attn",m.blocks[1].attn1)):
        hs+= [mod.register_forward_pre_hook(partial(pre,name=name),with_kwargs=True),mod.register_forward_hook(partial(post,name=name),with_kwargs=True)]
    big=torch.randn(2,16,3,16,16,device=dev,dtype=torch.bfloat16)
    for s in range(2): m(hidden_states=big[1:2],timestep=torch.tensor([10,20],device=dev)[s].expand(1),encoder_hidden_states=torch.randn(1,7,32,device=dev,dtype=torch.bfloat16),return_dict=False)
    [h.remove() for h in hs]
    import glob
    n=0
    for f in sorted(glob.glob(p("wan_*.pt"))):
        if f.endswith(".out.pt"): continue
        name=f[:-3].rsplit("_",1)[1]; q=read_inputs(f); setr(q["rng_states"]); o=flatten({"t":m,"blk":m.blocks[0],"attn":m.blocks[1].attn1}[name](*q["args"],**q["kwargs"]))
        e=read_outputs(f[:-3]+".out.pt"); n+=1; ck(f"A replays {os.path.basename(f)} bitwise",list(o)==list(e) and all(same(o[k],e[k]) for k in e))
    # storages: two dtypes / overlap on CUDA
    s=base.untyped_storage(); i16=torch.empty(0,dtype=torch.int16,device=dev).set_(s)
    raises("torch.save of two dtypes on one CUDA storage",lambda:torch.save([base,i16],io.BytesIO()))
    c=s.clone(); ck("UntypedStorage.clone keeps device",c.device==dev)
    fixed=torch.empty(0,dtype=torch.int16,device=dev).set_(c); bb=io.BytesIO(); torch.save([base,fixed],bb); bb.seek(0); l=torch.load(bb,weights_only=False)
    ck("save after clone loads with values",same(l[0],base) and same(l[1],i16))
    # byte view
    one=torch.tensor(3.,device=dev,dtype=torch.bfloat16).expand(1)
    raises("spec byte view, one element stride 0, CUDA",lambda:one.contiguous().cpu().reshape(-1).view(torch.uint8))
    ck("fixed byte view",byte_view(one).tolist()==[64,64],byte_view(one).tolist())
    e=torch.empty(0,3,device=dev); ck("fixed byte view, 0 elements",byte_view(e).numel()==0)
    for nm,t in (("15 bytes",st[1][:-1]),("17 bytes",torch.cat([st[1],st[1][:1]])),("2-D",st[1].view(2,-1)),("float",st[1].float())): raises("cuda.set_rng_state "+nm,lambda:torch.cuda.set_rng_state(t,dev))
    for nm,t in (("5055 bytes",st[0][:-1]),): raises("cpu set_rng_state "+nm,lambda:torch.set_rng_state(t))
  else:
    q=read_inputs(p("mix.pt")); a,k=q["args"],q["kwargs"]; lay=torch.load(p("layout"),weights_only=False); vals=torch.load(p("vals"),weights_only=False)
    ts=input_tensors(a,k); ck("layouts+devices",{n:layout(t) for n,t in ts.items()}==lay,len(lay)); ck("values",all(same(t,vals[n]) for n,t in ts.items()))
    ck("sharing",len({t.untyped_storage()._cdata for t in (a[0],a[1],a[3].x,k["k"].per_sample[0])})==1); ck("tensor identity",a[0] is k["b"])
    g,cg=a[2][0],a[2][1]; exp,seed,ib,jb,jt=torch.load(p("exp"),weights_only=False)
    ck("generator class/device/identity/seed",type(g) is torch.Generator and g.device==dev and a[2][2] is g and g.initial_seed()==seed and cg.device.type=="cpu",g.device)
    ck("generator draws",torch.equal(torch.randn(1000,device=dev,generator=g).cpu(),exp[0]) and torch.equal(torch.randn(9,device=dev,generator=g).cpu(),exp[1]) and torch.equal(torch.randn(50,generator=cg),exp[2]))
    ck("images",k["img"][0] is k["img"][1] and k["img"][0].tobytes()==ib and a[3].y.tobytes()==jb,type(a[3].y).__name__+" "+jt)
    ck("containers",[type(x).__name__ for x in (a,a[2],a[3],k,k["od"],k["dd"],k["m"],k["k"])]==["tuple","list","NT","dict","OrderedDict","defaultdict","AttentionMaskWithMeta","_TextKeys"] and k["dd"].default_factory is list)
    ck("rng states on CPU",all(s.device.type=="cpu" and s.dtype==torch.uint8 and s.dim()==1 for s in q["rng_states"]))
    before={n:(id(t),layout(t)) for n,t in ts.items()}; ca,ck_=cast(a,k); ct=input_tensors(ca,ck_)
    ck("cast: names, dtype, layout in elements",list(ct)==list(ts) and all((c.dtype==torch.float32 and layout(c)[1:5]==layout(t)[1:5] and same(c,t.to(torch.float32))) if t.dtype==torch.bfloat16 else c is t for c,t in zip(ct.values(),ts.values())))
    ck("cast: sharing, identity, leaves",ca[0] is ck_["b"] and ca[0].untyped_storage()._cdata==ca[1].untyped_storage()._cdata and ca[2][0] is g and ck_["img"][0] is k["img"][0] and type(ck_["m"]) is AttentionMaskWithMeta and type(ck_["k"]) is _TextKeys)
    ck("cast: arguments unchanged",{n:(id(t),layout(t)) for n,t in input_tensors(a,k).items()}==before)
    al={n:(q["data_ptrs"][n]%512,t.data_ptr()%512) for n,t in ts.items()}; ck("alignment 512 equal",all(x==y for x,y in al.values()))
    for nm,f in (("rand",lambda q:rand_comp(*q["args"])),("sched",lambda q:sched_step(*q["args"],q["kwargs"]["generator"],None))):
        q=read_inputs(p(nm+".pt")); setr(q["rng_states"]); o=flatten(f(q)); e=read_outputs(p(nm+".out.pt"))
        ck(nm+" replay bitwise in another process",list(o)==list(e) and all(same(o[n],e[n]) if isinstance(e[n],torch.Tensor) else (o[n]==e[n] or o[n]!=o[n]) for n in e),list(e))
    import glob
    m=model(torch.float32); mb=model(torch.bfloat16)
    for f in sorted(glob.glob(p("wan_*.pt"))):
        if f.endswith(".out.pt"): continue
        name=f[:-3].rsplit("_",1)[1]; pick=lambda m:{"t":m,"blk":m.blocks[0],"attn":m.blocks[1].attn1}[name]
        q=read_inputs(f); e=read_outputs(f[:-3]+".out.pt"); o=flatten(pick(mb)(*q["args"],**q["kwargs"])); ck(f"other process, bf16 {os.path.basename(f)} bitwise",all(same(o[x],e[x]) for x in e))
        x,y=cast(q["args"],q["kwargs"]); o=flatten(pick(m)(*x,**y)); dv=max((o[z].cpu().double()-e[z].double()).norm().item()/o[z].cpu().double().norm().item() for z in e); ck(f"fp32 replay of A input {os.path.basename(f)}",all(o[z].dtype==torch.float32 for z in o) and dv<0.1,f"relL2={dv:.4f}")
dist.barrier(); print(f"[{mode} r{r}] FAILURES={bad}",flush=True); dist.destroy_process_group(); sys.exit(bool(bad))
```

## Generator state before and after a save

A separate probe in one process: `/opt/brr/brr run --gpus 1 -- python -I gen_probe.py`. It compares the state after the save with a copy of the state before it.

```python
import torch,io,sys
def run(dev):
    g=torch.Generator(dev).manual_seed(7); torch.randn(5,generator=g,device=dev)      # state differs from the seed only
    fresh=torch.Generator(dev).manual_seed(7)
    before=g.get_state().clone(); assert not torch.equal(before,fresh.get_state())
    f=io.BytesIO(); torch.save({'a':g,'b':[g]},f)
    print(dev,'state unchanged by save:',torch.equal(g.get_state(),before))
    f.seek(0); r=torch.load(f,weights_only=False)
    print(dev,'state unchanged by load:',torch.equal(g.get_state(),before),'| one object:',r['a'] is r['b'][0],'| same device:',r['a'].device==g.device,'| state equal:',torch.equal(r['a'].get_state(),before))
    x=torch.randn(4,generator=r['a'],device=dev); y=torch.randn(4,generator=g,device=dev); z=torch.randn(4,generator=fresh,device=dev)
    print(dev,'next draws equal:',torch.equal(x,y),'| draws from the seed only equal (must be False):',torch.equal(x,z))
run('cpu')
if torch.cuda.is_available(): run('cuda:0')
else: print('no GPU')
print(torch.__version__)
```
