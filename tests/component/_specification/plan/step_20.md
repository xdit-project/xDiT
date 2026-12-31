# Step 20: `data_files.py`: reads and comparison of the outputs

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Add the `torch.load()` helper, `ReadInputs`, `read_inputs()`, `read_outputs()` and
   `compare_outputs()` to `harness/data_files.py`, without the alignment check of [requirements_FD.md](../requirements_FD.md): FD30.4 (Step 44).
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 14
   (`forced_weights_only_value()`), Step 16 (`RngStates`), Step 17 (gate: E17.2, E17.7 and Q20.1-Q20.4), Step 18
   (`flatten_outputs()`), Step 19.
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_data_files_read_compare.py` (suggested; [harness_tests.md](../harness_tests.md): 2.1.1).
4. **Authoritative references.**
   1. Requirements: FD30.1-FD30.2, FD30.4, [requirements_RL.md](../requirements_RL.md): RL100.6, [requirements_HL.md](../requirements_HL.md): HL100.
   2. Up-to-date specification: [instance_a_7_3.md](../instance_a_7_3.md): 7.3.1, [instance_a_7_4.md](../instance_a_7_4.md): 7.4, [instance_a_7_5.md](../instance_a_7_5.md): 7.5, [instance_a_7_7.md](../instance_a_7_7.md): 7.7;
      [test_definition_5_2.md](../test_definition_5_2.md): 5.2; [files_new_3.md](../files_new_3.md): 3.2.
   3. [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 21.1, 24.5, 24.7.
   4. Facts: [torch-bitwise-equality.md](../_facts/torch-bitwise-equality.md),
      [torch-byte-view-edge-cases.md](../_facts/torch-byte-view-edge-cases.md),
      [byte-view-one-element-stride.md](../_facts/byte-view-one-element-stride.md),
      [weights-only-env-override.md](../_facts/weights-only-env-override.md),
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md),
      [quantized-byte-view-crash.md](../_facts/quantized-byte-view-crash.md).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q20.1: Option 1. `alignment_warnings(read, args, kwargs) -> list[str]` exists from this step on and returns an empty list.
      Step 27 calls it, and Step 44 changes only its body and its docstring (item: 6.6).
   2. Q20.2: None. `read_inputs()` does not check the content of the file (instance_a_7_4.md: 7.4.3.1).
   3. Q20.3: The reads have no validation, so they need no exception type for it. An exception of `open()` or `torch.load()` leaves the
      read as it is, except for the `RuntimeError` that names `TORCH_FORCE_WEIGHTS_ONLY_LOAD` (instance_a_7_4.md: 7.4.3.1, 7.4.4).
   4. Q20.4: The wording after the prefix `output <name>: ` is free, under the rule of instance_a_7_7.md: 7.7.5.
6. **Scope and key invariants.**
   1. One helper for both reads (instance_a_7_4.md: 7.4.3-7.4.4): it opens `path` with
      `open(path, "rb")` and gives the file object to `torch.load(file, weights_only=False)`. A missing file thus
      raises `FileNotFoundError` before `torch.load()`. When `torch.load()` raises an `Exception` and
      `forced_weights_only_value(os.environ)` returns a value, the helper raises `RuntimeError` with a message
      that names the variable and its value and ends with the type and the message of the exception of
      `torch.load()`, with that exception as its cause (`raise ... from`).
   2. `ReadInputs`: a dataclass with the fields `args: tuple`, `kwargs: dict`, `rng_states: RngStates` and
      `data_ptrs: dict[str, int]` (instance_a_7_4.md: 7.4.1).
   3. `read_inputs(path) -> ReadInputs` (instance_a_7_4.md: 7.4.1):
      1. It gives no `map_location` to `torch.load()`, so each tensor gets the device of the run (FD30.1).
      2. It makes `ReadInputs` from the values of the four keys of the inputs file (files_new_3.md: 3.2.1).
   4. `read_outputs(path) -> dict[str, object]` (instance_a_7_4.md: 7.4.2): it gives `map_location="cpu"` to `torch.load()`
      and returns the root `dict` of the file: the mapping from the output names of [requirements_TM.md](../requirements_TM.md): TM40 to the leaves (files_new_3.md: 3.2.2).
      The two reads do not check the content of the file, and an exception leaves them as it is, except in the case of `TORCH_FORCE_WEIGHTS_ONLY_LOAD` (item: 6.1; instance_a_7_4.md: 7.4.3.1).
   5. `compare_outputs(expected, result) -> list[str]` (instance_a_7_7.md: 7.7):
      1. It does not check the entries of `expected` (instance_a_7_7.md: 7.7.1).
      2. It flattens `result` with `flatten_outputs()` of Step 18, which also converts NumPy arrays and PIL images. If the walk rejects a value, the function
         returns one difference, the reason of the `UnsupportedData` (instance_a_7_7.md: 7.7.1).
      3. Order (instance_a_7_7.md: 7.7.2): first `expected` in insertion order, with a difference for a name that `result`
         does not have, or the comparison of the two leaves; then `result` in insertion order, with a difference
         for each name that `expected` does not have.
      4. Leaves of one name (instance_a_7_7.md: 7.7.2.1): both are tensors (`isinstance()` of `torch.Tensor`), or both are
         other leaves of the same type (`type(a) is type(b)`). Otherwise the leaves differ.
      5. A tensor of `result` that fails `is_supported_tensor()` is a difference of its name. The other names are
         still compared (instance_a_7_7.md: 7.7.2.2).
      6. Two tensors are equal when they have the same dtype, the same sizes and the same byte view, compared in
         this order. The byte view is the code of instance_a_7_7.md: 7.7.2.3. It clones a tensor whose flat view has a stride other than 1, because `.contiguous()` does not change the stride of a tensor with one element. The function builds the byte
         views only when the dtypes and the sizes are equal, makes each on the CPU (`.cpu()` only for a device
         tensor), and compares them with `torch.equal()` (instance_a_7_7.md: 7.7.2.3). It copies one device tensor at a time
         and keeps no copy (instance_a_7_7.md: 7.7.6).
      7. If `isinstance(a, float)`, the leaves are equal when `struct.pack("<d", a) == struct.pack("<d", b)`. Two
         other leaves are equal when `a == b` (instance_a_7_7.md: 7.7.2.4).
      8. Each text starts with `output <name>: `, where `<name>` is `repr()` of the output name, and names the
         first property that differs, with its values in the run and in the replay where they exist. For two
         `float` leaves with different bytes and the same `repr()`, the text gives their bytes in hexadecimal
         (instance_a_7_7.md: 7.7.5). The other wording is free.
      9. The function does not compare the properties of instance_a_7_7.md: 7.7.3 (for example the strides, the device, the
         conj and neg bits, `torch.nn.Parameter` against `torch.Tensor`, `requires_grad`, the types of the
         containers, and empty containers).
   6. `alignment_warnings(read, args, kwargs) -> list[str]` (instance_a_7_5.md: 7.5) returns an empty list in this step. Step 27 calls it,
      and Step 44, which implements the check of FD30.4, changes only its body and its docstring. Until Step 44, a replay gets no alignment warning. The docstring says that the check is not implemented yet.
   7. The module imports torch, NumPy, PIL, `device.py` and `weights_only_env.py`. It uses no rank log, no pytest and no
      xfuser (instance_a_2_3.md: 2.3, instance_a_7_7.md: 7.7.7; HL100).
   8. Not in this step: the failure statuses of the reads (Step 27); the reads of the pytest part (Step 71); the
      GPU tests of the reads and the comparison ([step_50.md](step_50.md): 8.1-8.3).
7. **Estimated production code lines.** About 100.
8. **Required tests.** All on CPU.
   1. Round trips with the saves of Step 19
      (su_harness_tests_new_file.md: 21.1):
      a slice at a storage offset, a transpose, an expanded tensor (stride 0), a flat view of the same storage, a
      conj view, a `torch.nn.Parameter`, and a tensor, a container, a generator and a PIL image that are each at two places. After the read: the same dtype, device,
      sizes, strides, storage offset, storage size and storage bytes; one shared storage; one object for each
      of the four objects at two places, with the state of the generator and the content of the image; the random-number states and the data pointers of the save. Outputs: the flat mapping
      with the dtype, the sizes and the values of each output (FD30.2).
   2. Read failures: a missing file (`FileNotFoundError`); a file that `torch.load()` rejects, for example an empty file: the exception of `torch.load()` leaves the read unchanged.
   3. `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` and a file with a type that the weights-only unpickler rejects, for
      example a `torch.Generator` (weights-only-env-override.md: fact 3): the
      `RuntimeError` names the variable and its value, ends with the type and the message of the error of
      `torch.load()`, and has that error as its cause. The test of a rank that reads with the variable set
      (su_harness_tests_new_file.md: 24.7) is in Step 48, and Step 27 has a test
      of the failure status inside the test process.
   4. `compare_outputs()` (su_harness_tests_new_file.md: 24.5): the same NaN
      payload is equal; distinct NaN payloads differ, and for `float` leaves the text has their bytes in
      hexadecimal; 0.0 and -0.0 differ; each of these as a tensor, a Python `float` and a `numpy.float64`; other
      strides, a conj view, `torch.nn.Parameter` against a plain tensor and another `requires_grad` are equal; a
      `list` in place of a `tuple` and an extra empty container that changes no output name are equal; another dtype, other sizes, another leaf type,
      a missing name and an extra name (in the order of item: 6.5.3), a value that the walk rejects (a key that is
      not a `str`, a cyclic container, a dataclass field that is not initialized, an array that torch cannot represent), and a tensor of `result` that
      fails `is_supported_tensor()` (sparse, nested, `meta`, quantized, sub-byte integer, a `torch.Tensor`
      subclass) are differences, and no case ends the process; a one-element tensor with a stride other than 1 (`torch.tensor(1.).expand(1)`) is compared without an exception; a NumPy array and a PIL image in `result` are equal to the tensors in `expected` that `save_outputs()` made from the same values.
   5. `alignment_warnings()` returns an empty list for the result of a read.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest cpu/test_data_files_read_compare.py`, started in `xDiT/tests/component/harness/harness_tests/` (harness_tests.md: 3.3.1).
   2. Checklist:
      1. the reads follow instance_a_7_4.md: 7.4 and files_new_3.md: 3.2, without checks of the content;
      2. `compare_outputs()` follows instance_a_7_7.md: 7.7, with the per-name check of item: 6.5.5;
      3. one device tensor at a time is copied to the CPU;
      4. the step has no check of FD30.4;
      5. no rank-log, xfuser or pytest import.
