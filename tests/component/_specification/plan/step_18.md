# Step 18: `data_files.py`: tensor filter and walks

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Start `harness/data_files.py` with `UnsupportedData`, `is_supported_tensor()`, the
   permitted dtypes of the inputs, the walk of TM40 ([requirements_TM.md](../requirements_TM.md)) over the outputs, and the walk of FD30.3 ([requirements_FD.md](../requirements_FD.md)) over the inputs with
   the names of the inputs.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (package skeleton), Step 17 (gate: E17.3, E17.4, E17.6 and Q18.1; also E17.5 if the location of E17.6 gives the
   rebuild function to this step).
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `<harness tests>/test_data_files_walks.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: TM10, TM40, RL60 ([requirements_RL.md](../requirements_RL.md)), FD30.1, FD30.3, HL100 ([requirements_HL.md](../requirements_HL.md)).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 5.2;
      [instance_a.md](../instance_a.md) sections 2.3, 5.3.2, 5.3.3, 5.3.7, 5.4.1, 5.5.1 and 7.7.1.
   3. [spec_update.md](../../spec_update.md) (`files.md`: 13.1, 13.3 and 13.4; `harness_tests.md (new file)`: 21.4).
   4. Facts: [non-strided-tensors-compare.md](../_facts/non-strided-tensors-compare.md),
      [dtypes-save-and-byte-view.md](../_facts/dtypes-save-and-byte-view.md),
      [quantized-byte-view-crash.md](../_facts/quantized-byte-view-crash.md),
      [tensor-subclass-compare.md](../_facts/tensor-subclass-compare.md),
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md), and the facts of Step 03.
   5. Gate locations: the table of Step 17 for E17.3, E17.4 and E17.6.
   6. Design basis: none.
5. **Answers to single-step questions.**
   1. Q18.1: not answered (asked in Step 17).
6. **Scope and key invariants.**
   1. `UnsupportedData(reason)`: the exception for a problem of the data ([instance_a.md](../instance_a.md)
      sections 5.3 and 5.5.2). Its docstring holds the rule of Q18.1 for the reason texts.
   2. `is_supported_tensor(t)` is true only when `type(t) in (torch.Tensor, torch.nn.Parameter)`,
      `t.layout == torch.strided`, `not t.is_nested`, `t.device.type in ("cpu", "cuda")`, `not t.is_quantized`, and
      `t.dtype` is not one of `torch.int1`-`torch.int7` and `torch.uint1`-`torch.uint7`
      ([instance_a.md](../instance_a.md) section 5.4.1).
   3. The permitted dtypes of an input tensor: `torch.bool`, `torch.uint8`, `torch.int8`, `torch.int16`,
      `torch.int32`, `torch.int64`, `torch.uint16`, `torch.uint32`, `torch.uint64`, `torch.float16`,
      `torch.bfloat16`, `torch.float32`, `torch.float64`, `torch.complex64` and `torch.complex128`
      ([instance_a.md](../instance_a.md) section 5.3.3).
   4. Walk over the outputs (TM40; [test_definition.md](../test_definition.md) section 5.2):
      1. It checks each value in this order: a leaf (a tensor, a `float`, an `int`, a `bool`, a `str` or `None`);
         a `tuple` or a `list`, with `[i]`; a mapping (`collections.abc.Mapping`), with `["key"]` written as
         `json.dumps(key)` with its default arguments; a dataclass instance, with `.name` for each field of
         `dataclasses.fields()`, in that order. The first three checks use `isinstance()`. The mapping check
         comes before the dataclass check.
      2. It rejects a mapping with a key that is not a `str`, a dataclass field whose read raises
         `AttributeError`, a cyclic container (the walk tracks the `id()` of each active ancestor container), and
         each other value.
      3. Nested containers flatten to their leaves. The result maps each output name to its leaf, in the order of
         the walk. A return value that is a leaf has the name `""`.
      4. The walk is structural: a tensor leaf is each `isinstance(value, torch.Tensor)`
         ([instance_a.md](../instance_a.md) section 5.4.1.2), and the walk does not apply `is_supported_tensor()`
         or a dtype rule to it. Reasons: `compare_outputs()` uses this walk for `result` and makes an unsupported
         tensor a difference of its own name, while the other names are still compared (section 7.7.2.2); and
         `save_outputs()` applies `is_supported_tensor()` and the rule for `float4_e2m1fn_x2` and the `bits`
         dtypes itself (section 5.4.1). Steps 19 and 20 add these checks.
      5. A rejection raises `UnsupportedData` with a reason that names the output
         ([instance_a.md](../instance_a.md) section 5.4.1). The exception gives the output path of the rejected
         value and, for a key that is not a `str`, the output path of the mapping and the key. No source gives
         these members of the exception; they are an implementation need: `compare_outputs()` makes one
         difference from them (section 7.7.1).
   5. Walk over the inputs (FD30.3; [instance_a.md](../instance_a.md) section 5.3.7):
      1. One walk over `args` and `kwargs` checks each value against the permitted leaf types (E17.3) and the
         permitted containers (E17.4): `tuple`, `list`, `NamedTuple`, `dict`, `OrderedDict`, `defaultdict` and
         non-mapping dataclasses (section 5.3.5.3).
      2. Each tensor must satisfy `is_supported_tensor()` (section 5.4.1;
         [spec_update.md](../../spec_update.md) `files.md`: 13.1) and have a dtype of item 6.3
         ([spec_update.md](../../spec_update.md) `files.md`: 13.4).
      3. The walk rejects a cyclic container and a dataclass field whose read raises `AttributeError` (section
         5.3.2.2). It handles a mapping key that is not a `str` as the location of E17.4 says: section 5.3.7
         rejects such a key with a condition, and [spec_update.md](../../spec_update.md) (`files.md`: 13.4)
         requires `str` keys without a condition. Each rejection raises `UnsupportedData` with a reason that names
         the input (section 5.5.1).
      4. It keeps one object for an object that the inputs contain several times, with a memo keyed by `id()`
         (FD30.1).
      5. It names each value with the syntax of the output names of TM40, relative to the arguments: for example
         `args[0]`, `kwargs["hidden_states"]` and `kwargs["x"][1].hidden`.
   6. Interface of the walks ([plan.md](../plan.md) section 3.4.1). The step designs the functions of the walks so
      that these later uses need no change of their signatures:
      1. Step 19: the tensors of the inputs with their names, for the checks and the data pointers; the flat
         mapping of the outputs.
      2. Step 20: the names of the inputs of a read; the flat mapping of `result`.
      3. Step 44: the distinct storages of the input tensors, the first place of each tensor object, and a copy
         of the input structure with replaced tensors ([instance_a.md](../instance_a.md) sections 5.3.4, 5.3.5.3
         and 7.5).
      4. Step 39: the walk for the cast, if the location of E17.6 permits this use.
      5. The names and the signatures of the walk follow the location of E17.6.
   7. Rebuild of the input structure, only if the location of E17.6 gives the function to this step: one function
      makes a copy of the input structure with replaced tensors. It memoizes containers and tensors by `id()`
      (FD30.1) and makes each container with the rule of its kind ([instance_a.md](../instance_a.md) section
      5.3.5.3; E17.4; E17.5). Steps 39 and 44 then only call it. If the location of E17.6 names another module or
      another step, this step has no rebuild.
   8. The module imports torch. It uses no rank log, no pytest and no xfuser
      ([instance_a.md](../instance_a.md) sections 2.3 and 2.3.4; HL100).
   9. Not in this step:
      1. the neg-bit check and the storage divisibility check of the inputs, which `save_inputs()` does (Step 19;
         [instance_a.md](../instance_a.md) sections 5.3.2.4 and 5.3.2.5);
      2. the checks of the output tensors in `save_outputs()` (Step 19) and in `compare_outputs()` (Step 20);
      3. the overlap check and the clones of FD30.5 (Step 44), and the cast of the tensors (Step 39).
7. **Estimated production code lines.** About 140. About 180 if the location of E17.6 gives the rebuild function
   to this step.
8. **Required tests.**
   1. `is_supported_tensor()`: true for a plain tensor and a `torch.nn.Parameter`; false for a sparse tensor, a
      nested tensor (also one made with `layout=torch.strided`), a tensor on the device `meta`, quantized tensors
      (`torch.qint8`, `torch.quint4x2`), a sub-byte integer dtype (`torch.int1`), a plain `torch.Tensor` subclass
      and a `__torch_dispatch__` wrapper subclass.
   2. Walk over the outputs: a bare leaf (name `""`); nested `tuple`, `list`, mapping, named tuple and dataclass;
      a class that is a dataclass and a mapping takes the mapping branch; the keys `a"b` and `é` give the names of
      [test_definition.md](../test_definition.md) section 5.2.2.3; an unsupported tensor leaf (for example a
      sparse tensor) is a leaf of the result and no rejection. Rejections, each with the output path: a key that
      is not a `str`, a cyclic container, a `field(init=False)` attribute that is not initialized, and another
      object (for example a `set`).
   3. Walk over the inputs: each of the 15 dtypes of item 6.3 passes; `torch.float8_e4m3fn`, `torch.complex32`,
      `torch.bits8`, `torch.qint8` and `torch.int4` are rejected; each kind of value that FD30.3 does not permit
      is rejected ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.4): an `nn.Module`, a tensor
      subclass other than `torch.nn.Parameter`, a sparse tensor, a nested tensor, a tensor on the device `meta`,
      a leaf type outside E17.3 and a container outside E17.4; a cyclic container; a dataclass field that is not
      initialized; a mapping key that is not a `str`, with the result that the location of E17.4 defines; each
      leaf type of E17.3 passes; an object at two places is one object of the walk; the names of the examples of
      item 6.5.5.
   4. Rebuild, only if item 6.7 applies: each container kind of E17.4 gives a container of the same type (a
      `NamedTuple`, a `defaultdict` with its `default_factory`, a non-mapping dataclass with the result of E17.5);
      an object at two places is one object of the result; the inputs of the caller are unchanged; a tensor that
      the caller does not replace is the same object.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_data_files_walks.py`, started as Step 01 defines.
   2. Checklist:
      1. the leaf types and the container matching are those at the locations of E17.3 and E17.4;
      2. the walk over the outputs is structural (item 6.4.4), with the mapping check before the dataclass check;
      3. the walk over the inputs applies `is_supported_tensor()`;
      4. the functions of the walks serve the uses of item 6.6 and have the names and the signatures of the
         location of E17.6;
      5. the step has the rebuild function exactly when the location of E17.6 gives it to this step;
      6. no rank-log, xfuser or pytest import.
