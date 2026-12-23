# Probe for component-argument-types.md

```python
import sys, importlib, collections, dataclasses, traceback, warnings, inspect, logging
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
sys.path.insert(0,"/app/external/diffusers"); sys.path.insert(0,"/app/external/diffusers/src")
import torch
T="tests.models.transformers.test_models_transformer_"; A="tests.models.autoencoders.test_models_autoencoder_"
mods=[T+m for m in "wan wan_vace flux flux2 qwenimage ltx ltx2 hunyuan_1_5 hunyuan_video sd3 chroma z_image lumina2 cosmos3 cosmos ideogram4 krea2 minimax_h3 skyreels_v2 sana cogvideox consisid latte hunyuan_dit".split()]+["tests.models.transformers.test_models_pixart_transformer2d"]
mods+=[A+m for m in "wan kl kl_cogvideox hunyuan_video ltx_video ltx2_video kl_ltx2_audio kl_minimax_h3 dc cosmos".split()]+["tests.models.autoencoders.test_models_ltx2_diffusion_decoder"]
BASE=(torch.Tensor,torch.nn.Parameter,type(None),bool,int,float,str)
leaf=collections.defaultdict(set); cont=collections.defaultdict(set); keys=collections.defaultdict(set)
def walk(v,where,seen):
    t=type(v)
    if t in BASE: return
    if isinstance(v,(tuple,list,dict)) or dataclasses.is_dataclass(v) and not isinstance(v,type):
        if t not in (tuple,list,dict): cont[f"{t.__module__}.{t.__qualname__}"].add(where)
        if id(v) in seen: return
        seen=seen|{id(v)}
        if isinstance(v,dict):
            for k,x in v.items():
                if type(k) is not str: keys[type(k).__name__].add(where)
                walk(x,where,seen)
        elif isinstance(v,(tuple,list)):
            for x in v: walk(x,where,seen)
        else:
            for f in dataclasses.fields(v): walk(getattr(v,f.name),where,seen)
        return
    leaf[f"{t.__module__}.{t.__qualname__}"].add(where)
def run(cls_name,model,inputs):
    hs=[]
    for n,m in model.named_modules():
        def pre(mod,a,k,n=n,cn=cls_name): walk((a,k),f"{cn}:{type(mod).__name__}",frozenset())
        hs.append(m.register_forward_pre_hook(pre,with_kwargs=True))
    with torch.inference_mode(): model(**inputs)
done=[];fail=[]
for mn in mods:
    try: mod=importlib.import_module(mn)
    except Exception as e: fail.append((mn,"import",repr(e)[:120])); continue
    ran=False; errs=[]
    for name,c in list(vars(mod).items()):
        if not inspect.isclass(c) or c.__module__!=mn: continue
        try:
            o=c()
            if hasattr(c,"get_init_dict") and hasattr(c,"get_dummy_inputs"): init=o.get_init_dict(); inp=o.get_dummy_inputs(); mc=o.model_class
            elif hasattr(c,"prepare_init_args_and_inputs_for_common"): init,inp=o.prepare_init_args_and_inputs_for_common(); mc=c.model_class
            elif hasattr(c,"get_autoencoder_kl_config") : init=o.get_autoencoder_kl_config(); inp=o.dummy_input; mc=c.model_class
            else: continue
            m=mc(**init).eval(); inp={k:(v.to("cpu") if isinstance(v,torch.Tensor) else v) for k,v in inp.items()}
            run(mc.__name__,m,inp); ran=True; done.append(mc.__name__); break
        except Exception as e: errs.append(f"{name}: {type(e).__name__}: {str(e)[:100]}")
    if not ran: fail.append((mn,"run",errs[:2]))
print("ran:",done); print("failed:"); [print("  ",f) for f in fail]
for title,d in (("LEAVES",leaf),("CONTAINERS",cont),("NON-STR KEYS",keys)):
    print("==",title)
    for k,v in sorted(d.items()): print("  ",k,len(v)); [print("       ",x) for x in sorted(v)[:14]]
```
