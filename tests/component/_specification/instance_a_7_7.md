# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 7. phase=replay

See [instance_a_7.md](instance_a_7.md)

### 7.7 Comparison of the outputs

`compare_outputs(expected, result) -> list[str]` of `data_files.py` compares the outputs of the read (`expected`, the
result of `read_outputs()`) with the return value of the replay (`result`) for [requirements_RL.md](requirements_RL.md): RL100.6. It returns one text for
each difference, and an empty list when the outputs are bitwise equal.

1. **Names.** First, the function flattens `result` with `flatten_outputs()` ([instance_a_5_4.md](instance_a_5_4.md): 5.4.1), the walk of [requirements_TM.md](requirements_TM.md): TM40 ([test_definition_5_2.md](test_definition_5_2.md): 5.2),
   into a `dict` from the output names to the leaves, as `read_outputs()` gives `expected`. `flatten_outputs()` converts the NumPy arrays and the PIL images of `result` to tensors, as it did for `expected` before the save (test_definition_5_2.md: 5.2.2.1.1). If the walk rejects a value
   of `result` (including a cyclic container or an uninitialized dataclass field), the function returns
   one difference, the reason of the `UnsupportedData`, which names the output path of that value (for a mapping with a key that is not a `str`, the output
   path of the mapping and the offending key). The function does not check `expected`, because `save_outputs()` writes only leaves and tensors that pass its checks (instance_a_5_4.md: 5.4.1; User's decision).
2. **Deterministic order and leaves.** Differences are emitted in deterministic order: first iterate `expected` in
   insertion order (emitting a missing-in-replay difference if the name is absent from `result`, or comparing the two
   leaves below), then iterate `result` in insertion order (emitting an extra-in-replay difference for each name absent
   from `expected`). For each name that both have:
   1. Both leaves must be tensors (`isinstance()` of `torch.Tensor`), or both must be other leaves of the same type
      (`type(a) is type(b)`). Otherwise, the leaves differ.
   2. The function checks `is_supported_tensor()` (instance_a_5_4.md: 5.4.1) on the tensor of `result`. If the tensor of `result` fails `is_supported_tensor()`, it is a difference ([known_limitations.md](known_limitations.md): 67 gives an exception). Reason: its
      byte view or `torch.equal()` can raise or end the process (instance_a_5_4.md: 5.4.1), and the outputs file of the capture
      cannot hold such a tensor.
   3. Two tensors are equal when they have the same dtype, the same sizes and the same byte view. The function
      compares these properties in this order, and it builds the byte views only when the dtypes and the sizes are
      equal. The byte view of a tensor `t` is its values as bytes, in the order of the elements:

      ```python
      x = t.detach().resolve_conj().resolve_neg().reshape(-1)
      if x.stride(0) != 1:
          x = x.clone(memory_format=torch.contiguous_format)
      x.view(torch.uint8)
      ```

      Reason for the clone: a tensor with one element can have a stride other than 1, for example after `expand(1)`. torch counts it as contiguous, so `.contiguous()` keeps the stride, and `.view(torch.uint8)` then raises ([byte-view-one-element-stride.md](_facts/byte-view-one-element-stride.md): facts 1-2). The function makes each byte view on the CPU (copying from the
      device with `.cpu()` when needed, so a tensor already on the CPU is not copied and a device tensor in `expected`
      from a standalone caller ([requirements_HL.md](requirements_HL.md): HL100) is moved to the CPU), and compares the two byte views with `torch.equal()`. Reason
      for the order: a tensor that already differs in dtype or sizes needs no copy to the CPU. `save_outputs()` wrote only tensors for which `is_supported_tensor()` is true, and item: 7.7.2.2 checks the tensor of `result`. Thus neither tensor is quantized, sparse, nested, `meta`, a sub-byte
      integer dtype, or a subclass other than `torch.nn.Parameter`.
   4. If `isinstance(a, float)` (covering Python `float` and subclasses such as
      [`numpy.float64`](_facts/save-compare-type-pitfalls.md)), the two leaves are equal when `struct.pack("<d", a) ==
      struct.pack("<d", b)`. Two other leaves are equal when `a == b`.
3. **Properties that the function does not compare:** the strides, the memory format, the storage offset, the device,
   the conj and neg bits, whether a tensor is a plain `torch.Tensor` or a `torch.nn.Parameter`, `requires_grad`, the
   order of the items of a mapping, the types of the containers (for example a `tuple` and a `list`, a named tuple and
   a `tuple`, or a `dict` and an `OrderedDict`), and empty containers (for example `(tensor, [])` vs `(tensor,)`, or
   `()` vs `{}`), which produce no keys under leaf-only TM40 flattening. Reasons: RL100.6 compares each of the
   elements of the output, and [requirements_FD.md](requirements_FD.md): FD30.2 keeps only the dtype, the sizes and the values of an output. The structure of the
   output that RL100.6 compares is the set of the output names of TM40, which do not tell these containers apart.
4. **Reason for the bytes.** RL100.6 requires a bitwise comparison. [The probe](_facts/torch-bitwise-equality.md) showed
   that `torch.equal()` gives false for two tensors with the same NaN, and true for 0.0 and -0.0, while their byte views
   are equal for the same NaN and differ for 0.0 and -0.0. The bytes of a `float` give the same result for the `float`
   leaves.
5. **Text of a difference.** Each text starts with `output <name>: `, where `<name>` is `repr()` of the output name,
   and then names the first property that differs (item: 7.7.1 or 7.7.2), with its values in the run and in the replay
   where they exist. The wording after the prefix is free. When two `float` leaves have different bytes and the same `repr()` (for example
   [distinct NaN payloads](_facts/torch-byte-view-edge-cases.md), whose `repr()` values are both `'nan'`), the text also
   gives their bytes in hexadecimal. Examples:
   1. `output '[0]': the dtype differs: torch.float32 in the run, torch.bfloat16 in the replay`;
   2. `output '[0]': the sizes differ: (1, 16) in the run, (1, 8) in the replay`;
   3. `output '': the bytes differ`;
   4. `output '[1]': the type differs: int in the run, str in the replay`;
   5. `output '[1]': missing in the replay`;
   6. `output '[2]': missing in the run`;
   7. `output '["x"]': the tensor in the replay is not supported: layout torch.sparse_coo`;
   8. `output '["x"]': the value in the replay is not supported: a set`.
6. **Memory.** The function copies any device tensors to the CPU one at a time, and keeps no copy after its
   comparison.
7. The function uses no rank log, so the scripts of HL100 can use it ([instance_a_2_3.md](instance_a_2_3.md): 2.3.4).
