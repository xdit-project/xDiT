# Probe code of byte-view-one-element-stride.md

```python
import torch

def bv_old(t):
    return t.detach().resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)

def bv_new(t):
    x = t.detach().resolve_conj().resolve_neg().reshape(-1)
    if x.stride(0) != 1:
        x = x.clone(memory_format=torch.contiguous_format)
    return x.view(torch.uint8)

cases = {
    "expand(1) f32": torch.tensor(999.).expand(1),
    "expand(1) bf16": torch.tensor(999., dtype=torch.bfloat16).expand(1),
    "[:,2] of (1,5)": torch.randn(1, 5)[:, 2],
    "0-dim": torch.tensor(1.),
    "arange[3:4]": torch.arange(10.)[3:4],
    "transpose 2d": torch.randn(3, 4).t(),
    "empty": torch.empty(0),
    "expand(4)": torch.tensor(2.).expand(4),
}
for name, t in cases.items():
    try:
        old = bv_old(t).tolist()[:4]
    except Exception as e:
        old = f"{type(e).__name__}: {e}"
    new = bv_new(t)
    ref = t.contiguous().clone().numpy().tobytes() if t.dtype != torch.bfloat16 else None
    ok = ref is None or bytes(new.tolist()) == ref
    print(name, t.stride(), t.is_contiguous(), old, new.numel(), ok)
with torch.inference_mode():
    print(bv_new(torch.tensor(999.).expand(1)).numel())
```

Output: the first three cases print the `RuntimeError` for the old view; all cases print `True` for the new view.
