# `torch.save()` and the byte view for every dtype of torch

## Fact

For all 49 dtypes of torch 2.13, on the CPU, for a contiguous 4x3 tensor and its transpose:

1. `torch.save()` works for every dtype except `torch.int1`-`torch.int7` and `torch.uint1`-`torch.uint7`. For these 14
   sub-byte dtypes it raises `KeyError`.
2. The byte view (`t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)`) can be built for every
   dtype in the contiguous case. In the non-contiguous case it raises
   `NotImplementedError: "copy_kernel" not implemented for '<dtype>'` for `torch.quint4x2`, `torch.quint2x4` and the
   14 sub-byte dtypes of item 1, because `.contiguous()` needs a copy kernel.
3. So two dtypes pass `torch.save()` but fail the byte view: a non-contiguous `torch.quint4x2` or `torch.quint2x4`.
   For them, `clone()` and `torch.equal()` raise the same `NotImplementedError`, and `int_repr()` returns wrong sizes
   (a 4x4 `quint4x2` tensor gives 8 values, a 4x4 `quint2x4` tensor gives 4). `.view(torch.uint8)` works without a
   copy, but see [torch-quantized-tensors-byte-view-crash.md](torch-quantized-tensors-byte-view-crash.md): its result is
   not safe to use.
4. Building the byte view of a quantized tensor is not the same as using it: comparing it crashes the process (same
   note).

## How it was established

Probe on 2026-12-09, torch 2.13.0+git3369fa2 (the ROCm build in `/venv`), Python 3.12.3, CPU only. The script took
every `torch.dtype` attribute of `torch`, made a 4x3 tensor (`zeros(...).to(dt)` for floating and complex dtypes,
`quantize_per_tensor()` for quantized dtypes, `zeros()` or `empty()` otherwise), and for the tensor and its
transpose tried `torch.save()` + `torch.load(weights_only=False)` into a `BytesIO`, and the byte view.

Result (only the lines with a failure; all other dtypes: save ok and byte view ok in both cases):

```text
torch.int1 .. torch.int7, torch.uint1 .. torch.uint7:
    contig: save FAIL KeyError; bv ok | transposed: save FAIL KeyError; bv FAIL NotImplementedError: "copy_kernel" not implemented
torch.quint2x4: contig: save ok; bv ok | transposed: save ok; bv FAIL NotImplementedError: "copy_kernel" not implemented for 'QUInt2x4'
torch.quint4x2: contig: save ok; bv ok | transposed: save ok; bv FAIL NotImplementedError: "copy_kernel" not implemented for 'QUInt4x2'
```

The dtypes with save ok and byte view ok in both cases: `bfloat16`, `bits16`, `bits1x8`, `bits2x4`, `bits4x2`,
`bits8`, `bool`, `complex128`, `complex32`, `complex64`, `float16`, `float32`, `float4_e2m1fn_x2`, `float64`,
`float8_e4m3fn`, `float8_e4m3fnuz`, `float8_e5m2`, `float8_e5m2fnuz`, `float8_e8m0fnu`, `int16`, `int32`, `int64`,
`int8`, `qint32`, `qint8`, `quint8`, `uint16`, `uint32`, `uint64`, `uint8`.

The follow-up for `quint4x2` and `quint2x4`: a transposed 4x4 tensor; `.view(torch.uint8)` ok, `int_repr()` ok but
with sizes `[8]` and `[4]`, `clone()` and `torch.equal()` raise `NotImplementedError`, `.cpu()` ok.

## Consequences

1. An output with a sub-byte integer dtype cannot be saved, so the call is UNSUPPORTED through the failed save
   ([instance_a.md](../instance_a.md), section 5.4.3).
2. An output with a quantized dtype must be rejected by the capture itself, because the save succeeds but the later
   comparison fails or crashes (user decision 2026-12-09: a quantized output makes the call UNSUPPORTED).
3. The other dtypes, including the `float8`, `float4` and `bits` dtypes, can be compared bitwise with the byte view.
4. This is version-specific: another torch version can add or remove copy kernels. A new dtype needs a new probe.
