# `torch.equal()` is not a bitwise comparison; the byte view is

## Facts

1. `torch.equal(a, b)` compares values, not bits:
   1. two tensors that hold the same NaN give `False`;
   2. `0.0` and `-0.0` give `True`.
2. The byte view `t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)` holds the bytes of the
   values in element order. `torch.equal()` of two byte views is bitwise: the same NaN payload is equal, and `0.0`
   and `-0.0` differ.
3. For Python `float` values, `struct.pack("<d", a) == struct.pack("<d", b)` gives the same bitwise result.
4. Probed on the CPU only.

## Consequences

1. A bitwise comparison of tensors cannot use `torch.equal()` on the tensors. It compares the dtypes, the sizes and the
   byte views.
2. The byte view does not work for every tensor: see [non-strided-tensors-compare.md](non-strided-tensors-compare.md),
   [dtypes-save-and-byte-view.md](dtypes-save-and-byte-view.md) and
   [quantized-byte-view-crash.md](quantized-byte-view-crash.md).
3. A comparison of float values with `torch.equal()` or `==` gives wrong results where NaN or the sign of zero matters.

## How the facts were established

Probe on 2026-12-09, torch 2.13.0+git3369fa2 (the ROCm build in `/venv`), Python 3.12.3, CPU only. The script
([torch-bitwise-equality_code.md](torch-bitwise-equality_code.md)) compares a NaN tensor with itself and `0.0` with
`-0.0`, first with `torch.equal()` on the tensors, then on their byte views, and the same Python `float` values with
`struct.pack("<d", ...)`.
