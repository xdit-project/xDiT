# Code of the probes for noise-depends-on-dtype.md

Appendix of [noise-depends-on-dtype.md](noise-depends-on-dtype.md). `CUDA_VISIBLE_DEVICES` was empty.

The number of different values and the state after the draw, for item: facts 1-2:

```python
import torch
for fn in (torch.rand, torch.randn):
    for n in (15, 16, 17, 24, 1000, 1024, 100000):
        for dt in (torch.bfloat16, torch.float16):
            torch.manual_seed(1); a = fn(n, dtype=dt).double(); s1 = torch.get_rng_state()
            torch.manual_seed(1); b = fn(n, dtype=torch.float32).double(); s2 = torch.get_rng_state()
            d = (a - b).abs()
            print(fn.__name__, n, str(dt)[6:], "elements that differ by more than 0.05:", int((d > 0.05).sum()), "median difference", f"{float(d.median()):.1e}", "same state after:", torch.equal(s1, s2))
```

The largest difference, and `torch.float64`, for item: facts 1-3:

```python
import torch
for fn in (torch.rand, torch.randn):
    for shape in ((4,),(16,),(64,),(1000,),(2,3)):
        out=[]
        for dt in (torch.bfloat16,torch.float16,torch.float64):
            torch.manual_seed(1); a=fn(shape,dtype=dt); s1=torch.get_rng_state()
            torch.manual_seed(1); b=fn(shape,dtype=torch.float32); s2=torch.get_rng_state()
            out.append((str(dt)[6:], round(float((a.double()-b.double()).abs().max()),5), "same state after" if torch.equal(s1,s2) else "OTHER state after"))
        print(fn.__name__,shape,out)
```
