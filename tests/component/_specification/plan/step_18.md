# Step 18: `data_files.py`: tensor filter and walks

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Start `harness/data_files.py` with `UnsupportedData`, `is_supported_tensor()`, the
   permitted dtypes of the inputs, the walk of [requirements_TM.md](../requirements_TM.md): TM40 over the outputs with the conversion of NumPy arrays and PIL images, the walk of [requirements_FD.md](../requirements_FD.md): FD30.3 over the inputs with
   the names of the inputs, and the rebuild of the input structure with other tensors.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (package skeleton), Step 17 (gate: E17.3-E17.6 and Q18.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_data_files_walks.py` (suggested; [harness_tests.md](../harness_tests.md): 2.1.1).
4. **Authoritative references.**
   1. Requirements: TM10, TM40, [requirements_RL.md](../requirements_RL.md): RL60, FD30.1, FD30.3, [requirements_HL.md](../requirements_HL.md): HL100.
   2. Up-to-date specification: [test_definition_5_2.md](../test_definition_5_2.md): 5.2; [files_new_3.md](../files_new_3.md): 3.3-3.4;
      instance_a_2_3.md: 2.3, [instance_a_5_3.md](../instance_a_5_3.md): 5.3.2-5.3.3, 5.3.5.3, 5.3.7, [instance_a_5_4.md](../instance_a_5_4.md): 5.4.1, [instance_a_5_5.md](../instance_a_5_5.md): 5.5.1, [instance_a_7_7.md](../instance_a_7_7.md): 7.7.1.
   3. [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 21.4.
   4. Facts: [non-strided-tensors-compare.md](../_facts/non-strided-tensors-compare.md),
      [dtypes-save-and-byte-view.md](../_facts/dtypes-save-and-byte-view.md),
      [quantized-byte-view-crash.md](../_facts/quantized-byte-view-crash.md),
      [tensor-subclass-compare.md](../_facts/tensor-subclass-compare.md),
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md),
      [dataclass-copy-attributes.md](../_facts/dataclass-copy-attributes.md),
      [component-argument-types.md](../_facts/component-argument-types.md): facts 9-10.
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q18.1: The reason texts are free wording that names the problem. If the problem is in one input or output, the reason starts with
      `input <name>: ` or `output <name>: `, where the name of an output is `repr()` of its output name (instance_a_5_5.md: 5.5.1).
6. **Scope and key invariants.**
   1. `UnsupportedData(reason)`: the exception for a problem of the data (instance_a_5_3.md: 5.3, instance_a_5_5.md: 5.5.2). It is a plain subclass of `Exception`. Its docstring holds the rule for the reason texts: free wording that starts with `input <name>: ` or `output <repr of the name>: ` (instance_a_5_5.md: 5.5.1).
   2. `is_supported_tensor(t)` is true only when `type(t) in (torch.Tensor, torch.nn.Parameter)`,
      `t.layout == torch.strided`, `not t.is_nested`, `t.device.type in ("cpu", "cuda")`, `not t.is_quantized`, and
      `t.dtype` is not one of `torch.int1`-`torch.int7` and `torch.uint1`-`torch.uint7`
      (instance_a_5_4.md: 5.4.1).
   3. The permitted dtypes of an input tensor: `torch.bool`, `torch.uint8`, `torch.int8`, `torch.int16`,
      `torch.int32`, `torch.int64`, `torch.uint16`, `torch.uint32`, `torch.uint64`, `torch.float16`,
      `torch.bfloat16`, `torch.float32`, `torch.float64`, `torch.complex64` and `torch.complex128`
      (instance_a_5_3.md: 5.3.3).
   4. Walk over the outputs: `flatten_outputs(result) -> dict[str, object]` (TM40; test_definition_5_2.md: 5.2; instance_a_5_4.md: 5.4.1):
      1. It checks each value in this order: a leaf (a tensor, a NumPy array, a PIL image, a `float`, an `int`, a `bool`, a `str` or `None`);
         a `tuple` or a `list`, with `[i]`; a mapping (`collections.abc.Mapping`), with `["key"]` written as
         `json.dumps(key)` with its default arguments; a dataclass instance, with `.name` for each field of
         `dataclasses.fields()`, in that order. The first three checks use `isinstance()`, except for a NumPy array: only the exact type `numpy.ndarray` is a leaf. The mapping check
         comes before the dataclass check.
      2. It rejects a mapping with a key that is not a `str`, a dataclass field whose read raises
         `AttributeError`, a cyclic container (the walk tracks the `id()` of each active ancestor container), and
         each other value.
      3. Nested containers flatten to their leaves. The result maps each output name to its leaf, in the order of
         the walk. A return value that is a leaf has the name `""`.
      4. The walk is structural: a tensor leaf is each `isinstance(value, torch.Tensor)`
         (instance_a_5_4.md: 5.4.1.2), and the walk does not apply `is_supported_tensor()`
         or a dtype rule to it. Reasons: `compare_outputs()` uses this walk for `result` and makes an unsupported
         tensor a difference of its own name, while the other names are still compared (instance_a_7_7.md: 7.7.2.2); and
         `save_outputs()` applies `is_supported_tensor()` and the rule for `float4_e2m1fn_x2` and the `bits`
         dtypes itself (instance_a_5_4.md: 5.4.1). Steps 19 and 20 add these checks.
      5. It converts a NumPy array and a PIL image to a tensor with `torch.from_numpy(numpy.array(value))`. The result holds this tensor. A `TypeError` or a `ValueError` of the conversion is a rejection (test_definition_5_2.md: 5.2.2.1.1-5.2.2.1.3). This is the only place of the harness that converts these types.
      6. A rejection raises `UnsupportedData` with a reason that names the output path of the rejected value and, for a key that is not a `str`,
         the output path of the mapping and the key (instance_a_5_4.md: 5.4.1). The exception has no other members: `compare_outputs()` returns the reason as
         its difference (instance_a_7_7.md: 7.7.1).
   5. Walk over the inputs: `input_tensors(args, kwargs) -> dict[str, torch.Tensor]` (FD30.3; instance_a_5_3.md: 5.3.7):
      1. One walk over `args` and `kwargs` checks each value against the permitted leaf types (files_new_3.md: 3.3) and the
         permitted containers (files_new_3.md: 3.4), in the order of files_new_3.md: 3.4.4.
      2. Each tensor must satisfy `is_supported_tensor()` (instance_a_5_4.md: 5.4.1) and have a dtype of item: 6.3.
      3. In a dataclass instance, it visits the fields and then the other attributes of the instance dictionary
         (instance_a_5_3.md: 5.3.7.2).
      4. The walk rejects the values of files_new_3.md: 3.4.5, for example a mapping key that is not a `str` and a cyclic container, and a dataclass field whose read raises `AttributeError` (instance_a_5_3.md: 5.3.2.2). Each rejection raises `UnsupportedData` with a reason that names
         the input (instance_a_5_5.md: 5.5.1).
      5. The result has each distinct tensor object once, under the name of its first place, in the order of the walk. A memo keyed by `id()` finds an object that the inputs contain several times
         (FD30.1).
      6. It names each value with the syntax of the output names of TM40, relative to the arguments: for example
         `args[0]`, `kwargs["hidden_states"]` and `kwargs["x"][1].hidden`.
   6. Later uses of the three functions (plan.md: 3.4.1). They need no change of the signatures:
      1. Step 19: `input_tensors()` for the checks and the data pointers; `flatten_outputs()` for the outputs file.
      2. Step 20: `flatten_outputs()` for `result`.
      3. Step 39: `input_tensors()` and `rebuild_inputs()` for the cast.
      4. Step 44: `input_tensors()` for the distinct storages and for the first place of each tensor object, and `rebuild_inputs()` for the clones (instance_a_5_3.md: 5.3.4, 5.3.5.3, [instance_a_7_5.md](../instance_a_7_5.md): 7.5).
   7. Rebuild of the input structure: `rebuild_inputs(args, kwargs, replace) -> tuple[tuple, dict]` (instance_a_5_3.md: 5.3.5.3). It calls `replace(tensor)` once for each distinct tensor object, makes each container new with the rule of its kind (except for an empty `tuple`; instance_a_5_3.md: 5.3.5.3.2), keeps one object for an object that the inputs contain several times, and never changes its arguments. It copies a dataclass instance by its attributes, without a call of its class (instance_a_5_3.md: 5.3.5.3.5). It uses the same function for the attributes as the walk of item: 6.5. Steps 39 and 44 only call it.
   8. The module imports torch, NumPy and PIL. It uses no rank log, no pytest and no xfuser
      (instance_a_2_3.md: 2.3, 2.3.4; HL100).
   9. Not in this step:
      1. the neg-bit check and the storage divisibility check of the inputs, which `save_inputs()` does (Step 19;
         instance_a_5_3.md: 5.3.2.4-5.3.2.5);
      2. the checks of the output tensors in `save_outputs()` (Step 19) and in `compare_outputs()` (Step 20);
      3. the overlap check and the clones of FD30.5 (Step 44), and the cast of the tensors (Step 39).
7. **Estimated production code lines.** About 185. The walks and the rebuild share the rules of the containers, so the step stays in one piece.
8. **Required tests.**
   1. `is_supported_tensor()`: true for a plain tensor and a `torch.nn.Parameter`; false for a sparse tensor, a
      nested tensor (also one made with `layout=torch.strided`), a tensor on the device `meta`, quantized tensors
      (`torch.qint8`, `torch.quint4x2`), a sub-byte integer dtype (`torch.int1`), a plain `torch.Tensor` subclass
      and a `__torch_dispatch__` wrapper subclass.
   2. Walk over the outputs: a bare leaf (name `""`); nested `tuple`, `list`, mapping, named tuple and dataclass;
      a class that is a dataclass and a mapping takes the mapping branch; the keys `a"b` and `é` give the names of
      test_definition_5_2.md: 5.2.2.3; an unsupported tensor leaf (for example a
      sparse tensor) is a leaf of the result and no rejection. Rejections, each with the output path: a key that
      is not a `str`, a cyclic container, a `field(init=False)` attribute that is not initialized, and another
      object (for example a `set`).
      Conversion (test_definition_5_2.md: 5.2.2.1): a NumPy array (also a read-only one and one with a negative stride) and PIL images of the modes RGB and L, also in a list, give tensors with the same values under the names of their places; the original array does not change if the tensor changes; an array of objects, an array with a byte order that is not native, a PIL image of the mode `I;16B` and a masked array are rejected.
   3. Walk over the inputs: each of the 15 dtypes of item: 6.3 passes; `torch.float8_e4m3fn`, `torch.complex32`,
      `torch.bits8`, `torch.qint8` and `torch.int4` are rejected; each kind of value that FD30.3 does not permit
      is rejected (su_harness_tests_new_file.md: 21.4): an `nn.Module`, a tensor
      subclass other than `torch.nn.Parameter`, a sparse tensor, a nested tensor, a tensor on the device `meta`,
      and a `set`; a cyclic container; a dataclass field that is not
      initialized; a mapping key that is not a `str`; at the limits of the rules of files_new_3.md: 3.3-3.4, a user-defined subclass of `dict`, a `torch.Size`, a `BaseOutput`, an empty `set`, an empty `frozenset`, a member of a plain `enum.Enum` and a NumPy array are rejected, and an `OrderedDict`, a `defaultdict`, a named tuple, a dataclass instance that is not a mapping and a member of an `enum.IntEnum` pass. Each
      leaf type of files_new_3.md: 3.3 passes, also a `numpy.float64`, a `torch.Generator` and a PIL image; a tensor object at two places is one entry of the result, with the name of the first place; a tensor in an attribute of a dataclass instance that is not a field is in the result; the names of the examples of
      item: 6.5.6.
   4. Rebuild: each container kind of files_new_3.md: 3.4 gives a container of the same type (a
      named tuple, a `defaultdict` with its `default_factory`, and dataclasses: a plain one, a frozen one, one with `slots=True`, one with a `field(init=False)`, and one with an attribute that is not a field); `__post_init__()` does not run;
      a tensor object at two places is one object of the result, and `replace` gets it once; a container at two places is one container of the result; the arguments and each container in them are unchanged; a tensor for which `replace` returns its argument, and each leaf that is not a tensor, is the same object.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest cpu/test_data_files_walks.py`, started in `xDiT/tests/component/harness/harness_tests/` (harness_tests.md: 3.3.1).
   2. Checklist:
      1. the leaf types and the container matching are those of files_new_3.md: 3.3-3.4;
      2. the walk over the outputs is structural (item: 6.4.4), with the mapping check before the dataclass check;
      3. the walk over the inputs applies `is_supported_tensor()`;
      4. the three functions have the names and the signatures of instance_a_5_3.md: 5.3.5.3, 5.3.7 and instance_a_5_4.md: 5.4.1;
      5. the rules of the containers of the inputs, and of the attributes of a dataclass instance, exist once;
      6. no rank-log, xfuser or pytest import.
