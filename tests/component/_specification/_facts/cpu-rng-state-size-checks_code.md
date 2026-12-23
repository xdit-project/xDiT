# Probe for cpu-rng-state-size-checks.md

```python
import torch
s=torch.get_rng_state(); print("size",s.shape,s.dtype,s.device,s.is_contiguous())
print("Generator().get_state() size",torch.Generator().get_state().numel(), "after draws", (torch.randn(3), torch.get_rng_state().numel())[1])
def t(name,x):
    cur=torch.get_rng_state()
    try: torch.set_rng_state(x); print(f"{name:36s} accepted")
    except Exception as e: print(f"{name:36s} {type(e).__name__}: {str(e)[:170]}")
    torch.set_rng_state(cur)
t("valid",s.clone()); t("shorter",s[:-1].clone()); t("longer",torch.cat([s,s[:1]])); t("empty",s[:0].clone()); t("zeros of the valid size",torch.zeros_like(s))
t("float dtype",s.float()); t("int8",s.to(torch.int8)); t("2-D",s.reshape(8,-1).clone()); t("strided non-contig",torch.stack([s,s],1)[:,0]); t("None",None); t("random bytes",torch.randint(0,256,s.shape,dtype=torch.uint8))
t("legacy half",s[:5048].clone()); t("legacy 5040",s[:5040].clone())
```
