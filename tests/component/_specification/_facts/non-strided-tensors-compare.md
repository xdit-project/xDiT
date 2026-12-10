# Sparse, nested and `meta` tensors save and load, but cannot be compared

## Facts

1. `torch.save()` and `torch.load(weights_only=False)` accept a sparse COO tensor, a nested tensor and a tensor on
   the `meta` device without an error.
2. The byte view (`t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)`) raises `RuntimeError`
   for the sparse and the nested tensors. It works for the `meta` tensor, but a `meta` tensor has no values.
3. `torch.equal(t, t)` raises `NotImplementedError` for all three.
4. A nested tensor made with `layout=torch.strided` has `t.layout == torch.strided` and `t.is_nested == True`. So a
   check of the layout alone does not reject a nested tensor; a check needs `not t.is_nested` too.
5. Probed on the CPU only.

## Consequences

1. A successful `torch.save()` does not show that the data can be compared later. Code that saves tensors for a later
   bitwise comparison must reject such tensors itself, with a check of `t.layout == torch.strided`, `not t.is_nested`
   and the device type (for example `t.device.type in ("cpu", "cuda")`).
2. A comparison that can get such a tensor must reject it, or count it as a difference, before it builds the byte view
   or calls `torch.equal()`.

## How the facts were established

Probe on 2026-12-09, torch 2.13.0+git3369fa2 (the ROCm build in `/venv`), Python 3.12.3, CPU only. The script
([non-strided-tensors-compare_code.md](non-strided-tensors-compare_code.md)) makes a sparse COO tensor, a nested
tensor, a nested tensor with `layout=torch.strided` and a `meta` tensor, and for each tries `torch.save()` +
`torch.load(weights_only=False)`, the byte view and `torch.equal(t, t)`.

Output:

```text
sparse_coo: layout=torch.sparse_coo is_nested=False device=cpu; save/load ok; byte view FAIL RuntimeError; torch.equal FAIL NotImplementedError
nested: layout=torch.strided is_nested=True device=cpu; save/load ok; byte view FAIL RuntimeError; torch.equal FAIL NotImplementedError
nested_strided_layout: layout=torch.strided is_nested=True device=cpu; save/load ok; byte view FAIL RuntimeError; torch.equal FAIL NotImplementedError
meta: layout=torch.strided is_nested=False device=meta; save/load ok; byte view ok; torch.equal FAIL NotImplementedError
```
