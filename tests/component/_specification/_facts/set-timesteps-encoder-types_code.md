# Probe for set-timesteps-encoder-types.md

It prints the argument types of `set_timesteps()`, and the name and type of each output leaf that is not a tensor or a plain value.

```python
import dataclasses, collections.abc, numpy as np, torch, PIL.Image
def flat(v, n=""):
    if isinstance(v,(torch.Tensor,PIL.Image.Image,float,int,str)) or v is None or type(v) is np.ndarray: return []
    if isinstance(v,(tuple,list)): return [x for i,e in enumerate(v) for x in flat(e,f"{n}[{i}]")]
    if isinstance(v,collections.abc.Mapping): return [x for k,e in v.items() for x in flat(e,f'{n}["{k}"]')]
    if dataclasses.is_dataclass(v): return [x for f in dataclasses.fields(v) for x in flat(getattr(v,f.name),f"{n}.{f.name}")]
    return [(n,type(v).__name__)]
import diffusers, transformers
print(diffusers.__file__, transformers.__version__)
from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler, AutoencoderKLWan, AutoencoderKL
from diffusers.pipelines.flux.pipeline_flux import retrieve_timesteps
s=FlowMatchEulerDiscreteScheduler(); o=s.set_timesteps
def rec(*a,**k):
    print("set_timesteps args", [type(x).__name__ for x in a], {x:type(y).__name__ for x,y in k.items()}); return o(*a,**k)
import inspect; rec.__signature__=inspect.signature(o); s.set_timesteps=rec
retrieve_timesteps(s,4,torch.device("cpu"),None,np.linspace(1.0,.25,4))
with torch.inference_mode():
    v=AutoencoderKL(block_out_channels=(32,),norm_num_groups=8,down_block_types=("DownEncoderBlock2D",),up_block_types=("UpDecoderBlock2D",))
    x=torch.randn(1,3,8,8)
    for rd in (True,False): print("AutoencoderKL.encode return_dict",rd, flat(v.encode(x,return_dict=rd)))
    print("decode", flat(v.decode(v.encode(x).latent_dist.mode())))
    from transformers import Qwen3Config,Qwen3Model,UMT5Config,UMT5EncoderModel,MistralConfig,MistralModel
    c=dict(vocab_size=50,hidden_size=16,intermediate_size=16,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2)
    ids=torch.ones(1,4,dtype=torch.long)
    for M,C in ((Qwen3Model,Qwen3Config),(MistralModel,MistralConfig)):
        m=M(C(**c,head_dim=8))
        print(M.__name__, "default", flat(m(input_ids=ids,output_hidden_states=True)), "use_cache=False", flat(m(input_ids=ids,use_cache=False)))
        seen=set()
        m.layers[0].register_forward_pre_hook(lambda mod,a,k: seen.update({x:type(y).__name__ for x,y in k.items()}.items()),with_kwargs=True)
        m(input_ids=ids); print("  layer kwargs",sorted(seen))
    u=UMT5EncoderModel(UMT5Config(vocab_size=50,d_model=16,d_kv=8,d_ff=16,num_layers=1,num_heads=2))
    print("UMT5", flat(u(ids)))
```
