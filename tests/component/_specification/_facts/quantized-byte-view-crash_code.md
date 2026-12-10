# Code of the experiment of [quantized-byte-view-crash.md](quantized-byte-view-crash.md)

Each statement after `->` shows its result; each statement ran in its own process with this setup:

```python
q = torch.quantize_per_tensor(torch.tensor([1.0, 2.0]), 0.1, 0, torch.qint8)
q2 = torch.quantize_per_tensor(torch.tensor([2.0, 4.0]), 0.2, 0, torch.qint8)
```

```text
q.int_repr().tolist()                                           -> [10, 20], exit 0
q.view(torch.uint8).tolist()                                    -> [10, 20], exit 0
q.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8).tolist() -> [10, 20], exit 0
q.q_scale(), q.q_zero_point()                                   -> 0.1 0, exit 0
torch.equal(q.view(torch.uint8), q2.view(torch.uint8))          -> segmentation fault, exit 139
torch.equal(q.view(torch.uint8).clone(), q2.view(torch.uint8).clone()) -> segmentation fault, exit 139
v = q.view(torch.uint8); v.dtype, v.is_quantized, torch._C._dispatch_keys(v)
    -> torch.uint8 True DispatchKeySet(QuantizedCPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
v.clone()                                                       -> segmentation fault, exit 139
```
