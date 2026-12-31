# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 5. phase=run and the capture

See [instance_a_5.md](instance_a_5.md)

### 5.4 Save of the outputs

`save_outputs(path, result)` of `data_files.py` saves the return value of the call ([requirements_RL.md](requirements_RL.md): RL60.4):

1. It walks the return value with `flatten_outputs(result) -> dict[str, object]` of `data_files.py`. This function is the walk of [requirements_TM.md](requirements_TM.md): TM40 ([test_definition_5_2.md](test_definition_5_2.md): 5.2), including
   active-ancestor cycle detection and dataclass `AttributeError` handling. It returns the leaves with their output names, in the order of the walk, and it converts each NumPy array and each PIL image to a tensor (test_definition_5_2.md: 5.2.2.1.1). A mapping with a key that
   is not a `str`, a cyclic container, an uninitialized dataclass field, an array or an image that the conversion does not accept (test_definition_5_2.md: 5.2.2.1.2-5.2.2.1.3), or a value that is not a leaf, a `tuple`, a
   `list`, a mapping or a dataclass instance raises `UnsupportedData` with a reason that names the output, so the call
   is UNSUPPORTED (TM40, RL60). An output tensor `t` for which `is_supported_tensor(t)` is false, or whose dtype is
   `torch.float4_e2m1fn_x2` or a `bits` dtype (`torch.bits8`, `torch.bits16`, `torch.bits1x8`, `torch.bits2x4`,
   `torch.bits4x2`), also raises `UnsupportedData` before opening the file. `is_supported_tensor(t)`
   of `data_files.py` is true only when `type(t) in (torch.Tensor, torch.nn.Parameter)`, `t.layout == torch.strided`,
   `not t.is_nested`, `t.device.type in ("cpu", "cuda")`, `not t.is_quantized`, and `t.dtype` is not one of the
   sub-byte integer dtypes `torch.int1`-`torch.int7` and `torch.uint1`-`torch.uint7`. This is the
   tensor definition of [requirements_FD.md](requirements_FD.md): FD30.3 with `not t.is_quantized` and the sub-byte integer exclusion, shared by `save_inputs()`,
   `save_outputs()`, and `compare_outputs()` ([instance_a_5_3.md](instance_a_5_3.md): 5.3, [instance_a_7_7.md](instance_a_7_7.md): 7.7).
   1. Reason for the layout, nested and device checks: the comparisons of the outputs cannot use a tensor that fails
      them. [The probe](_facts/non-strided-tensors-compare.md) saved and read sparse, nested and `meta` tensors with
      `torch.save()` and `torch.load()` without an error, but the byte view of instance_a_7_7.md: 7.7 raised `RuntimeError` for the
      sparse and nested tensors, and `torch.equal()` raised for all of them. The rank thus cannot process the data of
      the call correctly, which makes the call UNSUPPORTED (RL60).
   2. Reason for the exact-type rule (`type(t) in (torch.Tensor, torch.nn.Parameter)`): although the walk of TM40 treats
      every `isinstance(..., torch.Tensor)` as a leaf (test_definition_5_2.md: 5.2.2),
      [the probes](_facts/tensor-subclass-compare.md) showed that `DTensor`, `FakeTensor` and `__torch_dispatch__`
      wrapper subclasses pass the layout, nested, device and quantized checks yet raise in `.view(torch.uint8)` or
      `torch.equal()` (including comparing a `DTensor` with a plain `torch.Tensor`, and unpickling a `DTensor` without
      an initialized process group), and plain `torch.Tensor` subclasses lose extra Python attributes in the byte view.
      Applying the exact-type rule of FD30.3 also to outputs makes other subclasses UNSUPPORTED (RL60).
      `torch.nn.Parameter` is permitted: its byte view is a plain `torch.Tensor` and compares with `torch.equal()`.
   3. Reason for `not t.is_quantized` (for example `torch.qint8` or `torch.quint4x2`): the byte view of instance_a_7_7.md: 7.7
      cannot compare quantized tensors. [The probe](_facts/quantized-byte-view-crash.md) showed that the `torch.uint8`
      view of a `torch.qint8` tensor keeps the quantized dispatch key, and that `clone()` and `torch.equal()` of this
      view end the process with a segmentation fault, without a Python exception. For a non-contiguous `torch.quint4x2`
      or `torch.quint2x4` tensor, `torch.save()` works, but the byte view raises `NotImplementedError` ([the
      probe](_facts/dtypes-save-and-byte-view.md)). Also, the integer values of a quantized tensor do not include its
      quantization parameters, for example the scale. RL60 names a tensor with a quantized dtype as an example of data
      that the rank cannot process, and no part of the harness supports quantized tensors (the list of permitted dtypes
      in instance_a_5_3.md: 5.3.3 also rejects them for inputs), so `is_supported_tensor()` includes `not t.is_quantized` directly.
      [A search](_facts/xfuser-no-quantized-dtypes.md) of `xfuser/` at commit `cfaab4d` finds no tensor with a quantized
      dtype of torch, so the rule costs no coverage.
   4. Reason for excluding sub-byte integers (`int1`-`int7`, `uint1`-`uint7`) in `is_supported_tensor()` and
      `float4_e2m1fn_x2` / `bits*` in `save_outputs()`: [the probes](_facts/dtypes-save-and-byte-view.md) showed that
      `torch.save()` raises `KeyError` and non-contiguous `.contiguous()` raises `NotImplementedError` for the 14
      sub-byte integer dtypes, and [`.to(torch.float64)`](_facts/save-compare-type-pitfalls.md) (needed by TM30) raises
      `NotImplementedError` for `float4_e2m1fn_x2` and all `bits*` dtypes. Rejecting them before `open(path, "xb")`
      avoids partial files, tracebacks, and crashes in standalone `compare_outputs()` or pytest.
2. **Compaction and write.** Before calling `torch.save()`, `save_outputs()` detaches and moves each output tensor to a
   plain CPU `torch.Tensor` (dropping `torch.nn.Parameter` without allocating extra GPU memory) and clones it on CPU
   whenever its underlying storage is oversized (`storage.nbytes() > t.numel() * t.element_size()`),
   [non-divisible](_facts/save-nondivisible-storage.md) (`storage.nbytes() % t.element_size() != 0`), or when its
   storage has the same `data_ptr()` as the storage of another output tensor of a different dtype. The check compares the pointers of the storages and not of the tensors, because `torch.save()` does so, and two tensors on one storage can have different pointers (FD30.2 needs only dtype, sizes, and values, not output
   storage sharing). One `torch.save()` call then writes one file opened with `"xb"` (instance_a_5_3.md: 5.3.8.1). If the write
   raises after `open(path, "xb")` succeeded (never on `FileExistsError`), `save_outputs()` unlinks `path` (ignoring
   `OSError`) so failed writes do not leave truncated files or cascade `ENOSPC` on later calls. [files_new_3.md](files_new_3.md): 3.1-3.2
   gives the content identifiers and the form of the file.
3. An exception of the save makes the call UNSUPPORTED with the reason ([instance_a_5_5.md](instance_a_5_5.md): 5.5.2).
4. The replay of the inputs of A in B saves its outputs with the same function (RL100.4, [instance_a_7_2.md](instance_a_7_2.md): 7.2.4). There,
   each exception of the function, also `UnsupportedData`, gives REPLAY_WRITE_FAILED ([instance_a_7_3.md](instance_a_7_3.md): 7.3).
