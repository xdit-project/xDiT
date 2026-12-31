# Test definition

See [test_definition.md](test_definition.md)

## 5. Tolerances and output names

See [test_definition.md](test_definition.md)

### 5.2 Output names

1. An output name is a path relative to the return value of the component ([requirements_TM.md](requirements_TM.md): TM40). The walk that gives the names also
   gives the leaves that the data files keep ([requirements_FD.md](requirements_FD.md): FD30, [files_new_3.md](files_new_3.md): 3.2.2).
2. The walk checks each value in this order. The checks of item: 5.2.2.1-5.2.2.3 use `isinstance()`, except the check of a NumPy array (item: 5.2.2.1.2), so a subclass gets the names of its base
   type:
   1. A leaf: a tensor, a NumPy array, a PIL image (`PIL.Image.Image`), a `float`, an `int`, a `bool`, a `str` or `None` (TM10). A return value that is a leaf has the
      empty name `""`, for example a bare tensor.
      1. The walk converts a NumPy array and a PIL image to a tensor with the same values: `torch.from_numpy(numpy.array(value))` ([component-argument-types.md](_facts/component-argument-types.md): fact 10). After the walk, this tensor is an output like each other tensor. Reason for one conversion inside the walk: the save, the fidelity check and the test then need no rules of their own for these types. The conversion runs after the call, so it does not change the code that runs in the component. For an image that cannot be read, see [known_limitations.md](known_limitations.md): 61.
      2. The walk accepts an array only if its exact type is `numpy.ndarray`. Another subclass makes the call UNSUPPORTED. Reason: the conversion of a masked array would lose the mask without an error.
      3. An array or an image that torch cannot represent makes the call UNSUPPORTED (TM10): `torch.from_numpy()` raises `TypeError` for an array of objects, strings, dates, records or `longdouble`, and `ValueError` for a byte order that is not native, for example for the array of an image of the mode `I;16B` ([save-payload-boundaries.md](_facts/save-payload-boundaries.md): fact 6).
      4. Not visible in the comparison: that one instance returned an array or an image and the other a tensor with the same dtype, sizes and bytes, the color table of an image with a palette, and the mode of an image, for example RGB against YCbCr with the same bytes (known_limitations.md: 2).
   2. A `tuple` or a `list`, also a subclass such as a named tuple: `[i]` names item `i`, counted from 0.
   3. A mapping (`collections.abc.Mapping`): `["key"]` names the item with the `str` key `key`. The key is written as
      `json.dumps(key)` writes it with its default arguments, so each key has exactly one name. Examples: `["sample"]`;
      `["a\"b"]` for the key `a"b`; `["\u00e9"]` for the key `é`. A mapping with a key that is not a `str` makes the
      call UNSUPPORTED (TM40, [requirements_RL.md](requirements_RL.md): RL60).
   4. A dataclass instance (`dataclasses.is_dataclass(value)` is true, and `value` is not a class): `.name` names each
      field of `dataclasses.fields()`, in that order (TM40). If reading a field raises `AttributeError` (for example an
      uninitialized `field(init=False)` attribute), the walk rejects the value and makes the call UNSUPPORTED (RL60).
   5. Any other value makes the call UNSUPPORTED (TM40, RL60).

   The walk tracks active ancestor container `id()`s along the current recursion path; a cyclic container reference
   causes the walk to reject the value and makes the call UNSUPPORTED (RL60).

   The mapping check comes before the dataclass check. The output classes of diffusers are dataclasses and also
   mappings, because their base class `BaseOutput` is a subclass of `OrderedDict`
   ([outputs.py:40](../../../../external/diffusers/src/diffusers/utils/outputs.py#L40-L40), diffusers 0.41.0.dev0).
   TM40 names their items as the items of a mapping, for example `[0]["sample"]`.
3. Nested containers flatten to their leaves. The name of a leaf joins the names of the steps, for example
   `[0]["sample"]`.
4. Examples:
   1. The Wan transformer of xDiT, called with `return_dict=False`, returns `(output,)`
      ([transformer_wan.py:711-712](../../../xfuser/model_executor/models/transformers/transformer_wan.py#L711-L712)).
      Its output name is `[0]`.
   2. With `return_dict=True`, it returns `Transformer2DModelOutput(sample=output)`
      ([transformer_wan.py:714](../../../xfuser/model_executor/models/transformers/transformer_wan.py#L714-L714)). Its
      output name is `["sample"]`.
   3. A Wan transformer block returns one tensor
      ([transformer_wan.py:504](../../../../external/diffusers/src/diffusers/models/transformers/transformer_wan.py#L504-L504),
      diffusers 0.41.0.dev0). Its output name is `""`.
