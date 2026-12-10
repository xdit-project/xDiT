# The `uint8` view of a quantized tensor crashes the process

## Facts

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
   (`/app/_my_src/pytorch/aten/src/ATen/quantized/Quantizer.cpp:111`,
   https://github.com/pytorch/pytorch/issues/184982).
6. Observed on the CPU only; not probed on a GPU.

## Consequences

1. The harness must never build or compare the byte view of a quantized tensor: the crash ends the rank without a
   record of the exception, so the instance ends as a crash, and every later case loses its data.
2. User decision 2026-12-09: an output tensor with a quantized dtype (`t.is_quantized`) makes the call UNSUPPORTED in
   RL60.4 ([instance_a.md](../instance_a.md), section 5.4.1). The inputs with a quantized dtype are UNSUPPORTED
   through the list of permitted dtypes (section 5.3.3).
3. In the fidelity check, a quantized tensor in the output of a replay differs from the captured output in its dtype,
   so the comparison must compare the dtypes before it builds a byte view ([instance_a.md](../instance_a.md),
   section 7.7).
4. Any other code that compares quantized tensors (for example the metrics of the test function) must convert them
   first, for example with `dequantize()`, and must not use `.view()` to another dtype.

## How the facts were established

Probes on 2026-12-09, torch 2.13.0+git3369fa2 (the ROCm build in `/venv`), Python 3.12.3, CPU only. Each statement
of [quantized-byte-view-crash_code.md](quantized-byte-view-crash_code.md) ran in its own `python -I -u -W ignore -c`
process on two `torch.qint8` tensors, so that a crash of one statement did not hide the results of the others.

`is_quantized` was checked with `torch.quantize_per_tensor(torch.zeros(2, 2), 0.1, 0, dt).is_quantized` for the five
quantized dtypes and with `torch.empty(2, dtype=dt).is_quantized` for the others.
