# Check, compare or save tensors

## torch-bitwise-equality.md

`torch.equal()` and `==` are not bitwise for NaN and signed zero; comparing the raw bytes of the values is.

1. A bitwise tensor comparison compares dtypes, sizes and byte views, not `torch.equal()` results.
2. Float comparisons where NaN or the zero sign matters avoid `torch.equal()` and `==`.

## non-strided-tensors-compare.md

Sparse, nested and `meta` tensors save and load, but their byte view or `torch.equal()` raises.

1. A save for later bitwise comparison rejects such tensors itself.
2. A layout check alone misses nested tensors; `is_nested` must also be checked.
3. A comparison counts such a tensor as a difference instead of raising.

## dtypes-save-and-byte-view.md

All torch dtypes save and have a byte view, except sub-byte integers, which fail to save, and non-contiguous `quint4x2`/`quint2x4`, which fail comparison.

1. A save of outputs checks the dtype first, so sub-byte integers get a clear reason.
2. `float8`, `float4` and `bits` tensors can be compared bitwise through byte views.

## quantized-byte-view-crash.md

Comparing or cloning the `uint8` view of a quantized tensor kills the process with an uncatchable segmentation fault.

1. A bitwise comparison rejects quantized tensors (`t.is_quantized`) before it saves or compares them.
2. Value comparisons of quantized tensors use `dequantize()`, never `.view()`.

## xfuser-no-quantized-dtypes.md

`xfuser/` at commit `cfaab4d` makes no tensors with the quantized dtypes of torch.

1. Rejecting the quantized dtypes of torch costs no coverage of current xDiT components.
2. Quantized data packed into plain dtypes passes dtype checks undetected.

## tensor-subclass-compare.md

`DTensor`, `FakeTensor` and wrapper subclasses pass layout, device and quantization checks, but their byte view or `torch.equal()` raises.

1. A bitwise comparison permits only exact `torch.Tensor`/`torch.nn.Parameter` or handles subclasses explicitly.

## tensor-rejection.md

Access to a rejected tensor subclass's layout can raise through `__torch_function__` during input validation or output comparison.

1. Report type rejections without reading tensor properties.
2. Exercise rejection diagnostics that could otherwise end the rank during replay.

## torch-byte-view-edge-cases.md

The byte view works for autograd, view, empty-shape and new-dtype edge cases; different NaN payloads of Python floats all print as `nan`.

1. A byte-view comparison needs no `inference_mode()` or `.detach()` for `requires_grad=True` tensors.
2. Difference messages show that NaN bytes differ, not only `nan`.

## byte-view-one-element-stride.md

A one-element tensor with a stride other than 1 counts as contiguous, and its `.contiguous()` byte view raises.

1. Byte views reshape first and clone when the stride is not 1.
2. Real inputs have such tensors, for example an expanded `timestep` of batch size 1.

## byte-view-neg-bit-clone.md

The byte view of `.conj().imag` is correct without `resolve_neg()`, because its clone resolves the neg bit.

1. Tests of neg-bit handling use a neg view with stride 1, such as `torch._neg_view()`.
2. A missing `resolve_neg()` raises for that view and gives no wrong comparison result.
