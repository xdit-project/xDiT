# Probe for processor-misses-hooks.md

Run with `/venv/bin/python -IB` and `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` empty.

```python
import sys, types, torch, diffusers
from diffusers.models.attention_processor import Attention, IPAdapterAttnProcessor2_0
sys.path.insert(0, '/app/xDiT/tests/component')
from harness.call_tracking import CallTracker, resolve_paths
print(sys.version, torch.__version__, diffusers.__version__, diffusers.__file__)
p = IPAdapterAttnProcessor2_0(8, 8)
a = Attention(8, 8, heads=1, dim_head=8, processor=p)
starts = []
observer = types.SimpleNamespace(call_started=lambda case, *_: starts.append(case), call_ended=lambda *_: None)
r = resolve_paths(types.SimpleNamespace(attn=a), ['attn.processor', 'attn.processor.to_k_ip[0]'])
t = CallTracker(r, observer)
print(r.errors, t.interception_records())
x = torch.ones(1, 4, 8)
with t.counting(), torch.inference_mode():
    y = a(x, encoder_hidden_states=(x, [x]))
print(y.shape, starts, len(p._forward_pre_hooks), len(p._forward_hooks))
```
