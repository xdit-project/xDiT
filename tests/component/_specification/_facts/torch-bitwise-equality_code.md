# Code of the experiment of [torch-bitwise-equality.md](torch-bitwise-equality.md)

```python
import struct, torch
def bv(t): return t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)
nan = torch.tensor([float("nan")]); pz = torch.tensor([0.0]); nz = torch.tensor([-0.0])
torch.equal(nan, nan)                 # False
torch.equal(pz, nz)                   # True
torch.equal(bv(nan), bv(nan.clone())) # True
torch.equal(bv(pz), bv(nz))           # False
struct.pack("<d", float("nan")) == struct.pack("<d", float("nan"))  # True
struct.pack("<d", 0.0) == struct.pack("<d", -0.0)                   # False
```
