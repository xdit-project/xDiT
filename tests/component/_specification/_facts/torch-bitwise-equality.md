# `torch.equal()` is not a bitwise comparison; the byte view is

## Fact

1. `torch.equal(a, b)` compares values, not bits:
   1. two tensors that hold the same NaN give `False`;
   2. `0.0` and `-0.0` give `True`.
2. The byte view `t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)` holds the bytes of the
   values in element order. `torch.equal()` of two byte views is bitwise: the same NaN payload is equal, and `0.0`
   and `-0.0` differ.
3. For Python `float` values, `struct.pack("<d", a) == struct.pack("<d", b)` gives the same bitwise result.

## How it was established

Probe on 2026-12-09, torch 2.13.0+git3369fa2 (the ROCm build in `/venv`), Python 3.12.3, CPU only:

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

## Consequences

1. A bitwise comparison (RL100 step 6, the fidelity check) cannot use `torch.equal()` on the tensors. It compares the
   dtype, the sizes and the byte views ([instance_a.md](../instance_a.md), section 7.7).
2. The byte view does not work for every tensor: see [torch-non-strided-tensors-save-compare.md](torch-non-strided-tensors-save-compare.md),
   [torch-dtypes-save-and-byte-view.md](torch-dtypes-save-and-byte-view.md) and
   [torch-quantized-tensors-byte-view-crash.md](torch-quantized-tensors-byte-view-crash.md).
3. Comparisons of float values in other parts of the harness (for example the metrics of TM10 and HL150) must not
   rely on `torch.equal()` or `==` when NaN or the sign of zero matters.
