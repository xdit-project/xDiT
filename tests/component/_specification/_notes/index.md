# Established facts

Facts that a session established with an experiment or a search, for reuse by other sessions. Each line gives the
fact, its main implication, and the file with the details, the method and the consequences. The environment of each
fact is in its file (versions matter).

| Fact | Summary and implication | Details |
|---|---|---|
| `torch.equal()` is not bitwise | `torch.equal()` gives false for the same NaN and true for `0.0` and `-0.0`; the byte view (`...contiguous().reshape(-1).view(torch.uint8)`) and `struct.pack("<d", x)` are bitwise. A bitwise check (RL100 step 6) must compare dtype, sizes and byte views. | [torch-bitwise-equality.md](torch-bitwise-equality.md) |
| Sparse, nested, `meta` tensors | They save and load with `torch.save()`/`torch.load()`, but the byte view raises for sparse and nested tensors and `torch.equal()` raises for all three; a nested tensor can have `layout == torch.strided`. The capture must reject them itself. | [torch-non-strided-tensors-save-compare.md](torch-non-strided-tensors-save-compare.md) |
| Save and byte view per dtype | Of 49 dtypes (torch 2.13, CPU), `int1`-`int7`/`uint1`-`uint7` fail `torch.save()`; non-contiguous `quint4x2`/`quint2x4` save but their byte view, `clone()` and `torch.equal()` raise. All other dtypes, also `float8`, `float4` and `bits`, work. | [torch-dtypes-save-and-byte-view.md](torch-dtypes-save-and-byte-view.md) |
| Quantized byte view crashes | `q.view(torch.uint8)` of a quantized tensor keeps the `QuantizedCPU` key; `clone()` and `torch.equal()` of it end the process with a segmentation fault (torch 2.13, CPU). Never compare quantized tensors through a dtype view; use `t.is_quantized` to detect them. | [torch-quantized-tensors-byte-view-crash.md](torch-quantized-tensors-byte-view-crash.md) |
| `TORCH_FORCE_WEIGHTS_ONLY_LOAD` | A value whose `.lower()` is `1`, `y`, `yes` or `true` forces `weights_only=True` also over `weights_only=False`; then files with a `torch.Generator` or a dataclass fail with `UnpicklingError`, but files of tensors and built-in values load. | [torch-weights-only-env-override.md](torch-weights-only-env-override.md) |
| Stored exception keeps memory | `failure = (status, e)` after an `except` clause makes a reference cycle through the traceback, so the locals (for example device tensors) stay alive until the cyclic GC runs. Store texts instead. | [python-exception-local-keeps-frame-alive.md](python-exception-local-keeps-frame-alive.md) |
| No torch-quantized dtypes in xfuser | A search of `xfuser/` at `cfaab4d` finds no torch-quantized dtype and no `quantize_per_*()`, so rejecting quantized outputs costs no current coverage. | [xfuser-no-torch-quantized-dtypes.md](xfuser-no-torch-quantized-dtypes.md) |
