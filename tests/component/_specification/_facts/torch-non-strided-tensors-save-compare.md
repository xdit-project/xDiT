# Sparse, nested and `meta` tensors save and load, but cannot be compared

## Fact

1. `torch.save()` and `torch.load(weights_only=False)` accept a sparse COO tensor, a nested tensor and a tensor on
   the `meta` device without an error.
2. The byte view (`t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)`) raises `RuntimeError`
   for the sparse and the nested tensors. It works for the `meta` tensor, but a `meta` tensor has no values.
3. `torch.equal(t, t)` raises `NotImplementedError` for all three.
4. A nested tensor made with `layout=torch.strided` has `t.layout == torch.strided` and `t.is_nested == True`. So a
   check of the layout alone does not reject a nested tensor; a check needs `not t.is_nested` too.

## How it was established

Probe on 2026-12-09, torch 2.13.0+git3369fa2 (the ROCm build in `/venv`), Python 3.12.3, CPU only:

```python
import io, torch
x = torch.arange(6.0).reshape(2, 3)
cases = {
    "sparse_coo": x.to_sparse(),
    "nested": torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)]),
    "nested_strided_layout": torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], layout=torch.strided),
    "meta": torch.empty(2, 3, device="meta"),
}
# for each: torch.save() + torch.load(weights_only=False); the byte view; torch.equal(t, t)
```

Output:

```text
sparse_coo: layout=torch.sparse_coo is_nested=False device=cpu; save/load ok; byte view FAIL RuntimeError; torch.equal FAIL NotImplementedError
nested: layout=torch.strided is_nested=True device=cpu; save/load ok; byte view FAIL RuntimeError; torch.equal FAIL NotImplementedError
nested_strided_layout: layout=torch.strided is_nested=True device=cpu; save/load ok; byte view FAIL RuntimeError; torch.equal FAIL NotImplementedError
meta: layout=torch.strided is_nested=False device=meta; save/load ok; byte view ok; torch.equal FAIL NotImplementedError
```

## Consequences

1. A successful `torch.save()` does not show that the harness can compare the data later. The capture must reject
   such output tensors itself: `is_supported_tensor()` of `harness/data_files.py` requires
   `t.layout == torch.strided`, `not t.is_nested` and `t.device.type in ("cpu", "cuda")` ([instance_a.md](../instance_a.md),
   section 5.4.1), and the call is UNSUPPORTED (RL60).
2. The fidelity check treats such a tensor in the output of a replay as a difference instead of calling the byte view
   ([instance_a.md](../instance_a.md), section 7.7.2.2).
3. The same applies to the inputs (FD30.3): the tensor definition of FD30.3 excludes these tensors.
