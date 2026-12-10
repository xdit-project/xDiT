# Byte-view comparison edge cases (`requires_grad`, `bool`, 0-D/0-element shapes, NaN `float` repr)

## Facts

For the byte view `bv(t) = t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)` on CPU
(torch 2.13):

1. `requires_grad=True` tensors (leaf `torch.Tensor`, non-leaf `torch.Tensor`, `torch.nn.Parameter`, and `.conj()` /
   `torch._neg_view()` views with `requires_grad=True`) succeed in `bv(t)` both inside `torch.inference_mode()` and
   inside `torch.enable_grad()`, returning a `torch.uint8` `torch.Tensor`.
2. Shapes `()`, `(0,)`, `(0, 3)`, and `(1,)` succeed in `bv(t)` for `float32`, `float16`, `complex64`, `bool`, and
   `uint8`. Shapes `()`, `(0,)`, `(3,)`, and transposed `(4, 3)` succeed for `float4_e2m1fn_x2`, `bits8`, `bits16`,
   `bits1x8`, `bits2x4`, and `bits4x2`. `complex32` and `complex32.conj()` also succeed (with a `UserWarning` that
   ComplexHalf support is experimental).
3. Two `torch.bool` tensors whose underlying bytes are `0x01` and `0x02` (made via `.view(torch.bool)`) print as
   `tensor([True])` and give `torch.equal(b1, b2) == True`, while `torch.equal(bv(b1), bv(b2))` is `False` (raw bytes
   `[1]` vs `[2]`).
4. For Python `float` values with distinct NaN payloads (e.g., `bytes.fromhex("010000000000f87f")` vs
   `bytes.fromhex("020000000000f87f")` unpacked with `"<d"`), `struct.pack("<d", nan1) != struct.pack("<d", nan2)`,
   while `repr(nan1)` and `repr(nan2)` are both `"nan"`. See also fact 3 of
   [torch-bitwise-equality.md](torch-bitwise-equality.md).

## Consequences

1. `compare_outputs()` ([instance_a.md](../instance_a.md), section 7.7) does not require `torch.inference_mode()` or
   `.detach()` for plain `torch.Tensor` or `torch.nn.Parameter` leaves with `requires_grad=True`, so standalone
   HL100 callers outside `torch.inference_mode()` work for those types.
2. When two Python `float` leaves have different NaN payloads, a difference message that formats only `repr(a)` and
   `repr(b)` prints `"nan in the run, nan in the replay"` without showing why they differ unless it notes that the
   bytes differ (or includes hex bytes).
3. Raw non-canonical `bool` bytes (if produced via `view(torch.bool)`) are distinguished by the byte view, matching
   strict bitwise comparison.

## How the facts were established

Probes on 2026-12-09, torch 2.13.0+git3369fa2 (the ROCm build in `/venv`), Python 3.12.3, CPU only, running `bv(t)`
and `struct.pack("<d", ...)` directly on each case.
