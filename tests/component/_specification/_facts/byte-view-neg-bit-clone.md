# The clone of the byte view hides a missing `resolve_neg()`

## Facts

For the byte view of [byte-view-one-element-stride.md](byte-view-one-element-stride.md): fact 4, but without
`.resolve_neg()`, on the CPU:

1. `torch.tensor([1 + 2j]).conj().imag` has the neg bit and the stride 2, because `.imag` is a view of each second
   number of the complex storage. The stride makes the byte view clone the tensor, and `clone()` gives a tensor
   without the neg bit and with the negated values. The bytes are thus correct also without `.resolve_neg()`. The same
   holds for `.conj().imag` of three elements. For a transposed 2x3 `.conj().imag`, `.reshape(-1)` already makes the copy.
2. `torch._neg_view(torch.tensor([2., 3.]))` has the neg bit and the stride 1, so nothing clones it. Without
   `.resolve_neg()`, `.view(torch.uint8)` raises `RuntimeError: torch.Tensor.view is not supported for tensors with
   negative bit set when converting to a different dtype.` It does not give wrong bytes.
3. With `.resolve_neg()`, the bytes of all these tensors are correct.

## Consequences

1. A test of a byte view with `.conj().imag` passes also when the code has no `.resolve_neg()`. A test that must find
   this defect uses a neg view with the stride 1, for example `torch._neg_view()` of a contiguous tensor.
2. A missing `.resolve_neg()` gives an exception for such a tensor, and not a false result of the comparison.

## How the facts were established

Probe on 2026-12-28, torch 2.13 (the build in `/venv`), CPU only: the byte view with and without `.resolve_neg()` for
each tensor of item: facts 1-2, compared with the byte view of a contiguous copy that `copy_()` made. The same
result came from a mutant of `_byte_view()` of `harness/data_files.py` without `.resolve_neg()`: a test with
`.conj().imag` of one element passed, and a test with `torch._neg_view()` failed. Not probed on a GPU.
