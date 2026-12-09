# The `uint8` view of a quantized tensor crashes the process

## Fact

1. For a tensor `q` with a quantized dtype (for example `torch.qint8`), `q.view(torch.uint8)` returns a tensor with
   the dtype `torch.uint8` that still has the dispatch key `QuantizedCPU` and `is_quantized == True`. The byte view
   `q.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)` returns the same kind of tensor.
2. `tolist()` of this tensor gives the integer values (for example `[10, 20]` for the values `1.0` and `2.0` with the
   scale `0.1`). `clone()` of it and `torch.equal()` of two such tensors end the Python process with a segmentation
   fault (exit code 139). No Python exception is raised, so no `except` clause can catch it.
3. Even without the crash, the byte view of a quantized tensor holds only its integer values, not the quantization
   parameters: `q_scale()` and `q_zero_point()` are not part of it.
4. `t.is_quantized` is `True` for `torch.qint8`, `torch.quint8`, `torch.qint32`, `torch.quint4x2` and
   `torch.quint2x4`, and `False` for `torch.float8_e4m3fn`, `torch.float4_e2m1fn_x2`, `torch.uint8` and `torch.bits8`.
5. torch 2.13 warns that `torch.quantize_per_tensor()`, `torch.quantize_per_channel()` and other functions that make
   tensors with the dtypes `torch.quint8`, `torch.qint8` and `torch.qint32` are deprecated
   (`aten/src/ATen/quantized/Quantizer.cpp:111`, https://github.com/pytorch/pytorch/issues/184982).

## How it was established

Probes on 2026-12-09, torch 2.13.0+git3369fa2 (the ROCm build in `/venv`), Python 3.12.3, CPU only. Each statement
ran in its own `python -I -u -W ignore -c` process with
`q = torch.quantize_per_tensor(torch.tensor([1.0, 2.0]), 0.1, 0, torch.qint8)` and
`q2 = torch.quantize_per_tensor(torch.tensor([2.0, 4.0]), 0.2, 0, torch.qint8)`:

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

`is_quantized` was checked with `torch.quantize_per_tensor(torch.zeros(2, 2), 0.1, 0, dt).is_quantized` for the five
quantized dtypes and with `torch.empty(2, dtype=dt).is_quantized` for the others.

## Consequences

1. The harness must never build or compare the byte view of a quantized tensor: the crash ends the rank without a
   record of the exception, so the instance ends as a crash, and every later case loses its data.
2. User decision 2026-12-09: an output tensor with a quantized dtype (`t.is_quantized`) makes the call UNSUPPORTED in
   RL60 step 4 ([instance_a.md](../instance_a.md), section 5.4.1). The inputs with a quantized dtype are UNSUPPORTED
   through the list of permitted dtypes (section 5.3.3).
3. In the fidelity check, a quantized tensor in the output of a replay differs from the captured output in its dtype,
   so the comparison must compare the dtypes before it builds a byte view ([instance_a.md](../instance_a.md),
   section 7.7).
4. Any other code that compares quantized tensors (for example the metrics of the test function) must convert them
   first, for example with `dequantize()`, and must not use `.view()` to another dtype.
5. The crash may be a defect of this torch build. Not verified on other builds or on a GPU.
