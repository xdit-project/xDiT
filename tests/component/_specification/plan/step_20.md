# Step 20: `data_files.py`: reads and comparison of the outputs

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Add the `torch.load()` helper, `ReadInputs`, `read_inputs()`, `read_outputs()` and
   `compare_outputs()` to `harness/data_files.py`, without the alignment check of FD30.4 ([requirements_FD.md](../requirements_FD.md)) (Step 44).
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 14
   (`forced_weights_only_value()`), Step 16 (`RngStates`), Step 17 (gate: E17.2, E17.7 and Q20.1-Q20.4), Step 18
   (the walks, which hold the rules of the leaf types and of the containers), Step 19.
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_data_files_read_compare.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: FD30.1, FD30.2, FD30.4, RL100.6 ([requirements_RL.md](../requirements_RL.md)), HL100 ([requirements_HL.md](../requirements_HL.md)).
   2. Up-to-date specification: [instance_a_7_3.md](../instance_a_7_3.md): 7.3.1, [instance_a_7_4.md](../instance_a_7_4.md): 7.4, [instance_a_7_5.md](../instance_a_7_5.md): 7.5, [instance_a_7_7.md](../instance_a_7_7.md): 7.7;
      [test_definition_5_2.md](../test_definition_5_2.md): 5.2.
   3. [spec_update.md](../../spec_update.md) (`files.md`: 9 and 18; `harness_tests.md (new file)`: 21.1, 24.5 and
      24.7).
   4. Facts: [torch-bitwise-equality.md](../_facts/torch-bitwise-equality.md),
      [torch-byte-view-edge-cases.md](../_facts/torch-byte-view-edge-cases.md),
      [weights-only-env-override.md](../_facts/weights-only-env-override.md),
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md),
      [quantized-byte-view-crash.md](../_facts/quantized-byte-view-crash.md).
   5. Gate locations: the table of Step 17 for E17.2 and E17.7.
   6. Design basis: none.
5. **Answers to single-step questions.**
   1. Q20.1: not answered (asked in Step 17).
   2. Q20.2: not answered (asked in Step 17).
   3. Q20.3: not answered (asked in Step 17).
   4. Q20.4: not answered (asked in Step 17).
6. **Scope and key invariants.**
   1. One helper for both reads (instance_a_7_4.md: 7.4.3-7.4.4): it opens `path` with
      `open(path, "rb")` and gives the file object to `torch.load(file, weights_only=False)`. A missing file thus
      raises `FileNotFoundError` before `torch.load()`. When `torch.load()` raises an `Exception` and
      `forced_weights_only_value(os.environ)` returns a value, the helper raises `RuntimeError` with a message
      that names the variable and its value and ends with the type and the message of the exception of
      `torch.load()`, with that exception as its cause (`raise ... from`).
   2. `ReadInputs`: a dataclass with the fields `args: tuple`, `kwargs: dict`, `rng_states: RngStates` and
      `data_ptrs: dict[str, int]` (instance_a_7_4.md: 7.4.1).
   3. `read_inputs(path, *, cpu_mode: bool | None = None) -> ReadInputs` (instance_a_7_4.md: 7.4.1):
      1. It gives no `map_location` to `torch.load()`, so each tensor gets the device of the run (FD30.1).
      2. It checks the form of the payload (E17.2; instance_a_7_4.md: 7.4.3).
      3. It validates that `data_ptrs` has an `int` entry for each input tensor name of the walk over `args` and
         `kwargs` (walk of Step 18; the names of E17.2).
      4. It validates that `rng_states` is a 2-tuple `(cpu_state, cuda_state)`, that the CPU state is a 1-D CPU
         `uint8` tensor of valid size (E17.7), and, when `cpu_mode` is given, that `cuda_state` is `None` in CPU
         mode or a 1-D CPU `uint8` tensor in GPU mode. Q20.2 covers `cpu_mode` `None`.
      5. Each failure raises (Q20.3), so that RL100.2 gives a read failure status (Step 27).
   4. `read_outputs(path) -> dict[str, object]` (instance_a_7_4.md: 7.4.2): it gives `map_location="cpu"` to `torch.load()`;
      it returns the mapping from the output names of TM40 ([requirements_TM.md](../requirements_TM.md)) to the leaves, whatever the form on disk is (E17.2);
      it validates that each key is a `str`, that each tensor leaf satisfies `is_supported_tensor()`, and that
      each other leaf is a leaf type of TM40 (`float`, `int`, `bool`, `str` or `None`).
   5. `compare_outputs(expected, result) -> list[str]` (instance_a_7_7.md: 7.7):
      1. First it validates each entry of `expected` (each key is a `str`, each tensor satisfies
         `is_supported_tensor()`, each other value is a leaf type of TM40) and raises `UnsupportedData` for an
         invalid entry, also when the key sets differ (instance_a_7_7.md: 7.7.1).
      2. It flattens `result` with the walk over the outputs of Step 18. If the walk rejects a value, the function
         returns one difference that names the output path of that value, and for a key that is not a `str` the
         output path of the mapping and the key (instance_a_7_7.md: 7.7.1).
      3. Order (instance_a_7_7.md: 7.7.2): first `expected` in insertion order, with a difference for a name that `result`
         does not have, or the comparison of the two leaves; then `result` in insertion order, with a difference
         for each name that `expected` does not have.
      4. Leaves of one name (instance_a_7_7.md: 7.7.2.1): both are tensors (`isinstance()` of `torch.Tensor`), or both are
         other leaves of the same type (`type(a) is type(b)`). Otherwise the leaves differ.
      5. A tensor of `result` that fails `is_supported_tensor()` is a difference of its name. The other names are
         still compared (instance_a_7_7.md: 7.7.2.2).
      6. Two tensors are equal when they have the same dtype, the same sizes and the same byte view, compared in
         this order. The byte view is
         `t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)`. The function builds the byte
         views only when the dtypes and the sizes are equal, makes each on the CPU (`.cpu()` only for a device
         tensor), and compares them with `torch.equal()` (instance_a_7_7.md: 7.7.2.3). It copies one device tensor at a time
         and keeps no copy (instance_a_7_7.md: 7.7.6).
      7. If `isinstance(a, float)`, the leaves are equal when `struct.pack("<d", a) == struct.pack("<d", b)`. Two
         other leaves are equal when `a == b` (instance_a_7_7.md: 7.7.2.4).
      8. Each text starts with `output <name>: `, where `<name>` is `repr()` of the output name, and names the
         first property that differs, with its values in the run and in the replay where they exist. For two
         `float` leaves with different bytes and the same `repr()`, the text gives their bytes in hexadecimal
         (instance_a_7_7.md: 7.7.5). The wording follows Q20.4.
      9. The function does not compare the properties of instance_a_7_7.md: 7.7.3 (for example the strides, the device, the
         conj and neg bits, `torch.nn.Parameter` against `torch.Tensor`, `requires_grad`, the types of the
         containers, and empty containers).
   6. `alignment_warnings()` has the form of the answer to Q20.1 in this step. With option 1, the step adds the
      function `alignment_warnings(read, args, kwargs) -> list[str]` that returns an empty list, Step 27 calls it,
      and Step 44 changes only its body. With option 2, the step adds no function, and Step 44 adds the function,
      its call in `replay.py` and the two replay tests that Q20.1 names. Step 44 implements the check of FD30.4
      (instance_a_7_5.md: 7.5). Until Step 44, a replay gets no alignment warning.
   7. The module imports torch, `device.py` and `weights_only_env.py`. It uses no rank log, no pytest and no
      xfuser (instance_a_2_3.md: 2.3, instance_a_7_7.md: 7.7.7; HL100).
   8. Not in this step: the failure statuses of the reads (Step 27); the reads of the pytest part (Step 71); the
      behaviors that need a GPU (Step 50): the device of the tensors of `read_inputs()`, and a device tensor in
      `expected`.
7. **Estimated production code lines.** About 125.
8. **Required tests.** All on CPU.
   1. Round trips with the saves of Step 19
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.1):
      a slice at a storage offset, a transpose, an expanded tensor (stride 0), a flat view of the same storage, a
      conj view, a `torch.nn.Parameter`, and one object at two places. After the read: the same dtype, device,
      sizes, strides, storage offset, storage size and storage bytes; one shared storage; one object for the
      object at two places; the random-number states and the data pointers of the save. Outputs: the flat mapping
      with the dtype, the sizes and the values of each output (FD30.2).
   2. Read failures, with files that the test writes with `torch.save()`: a missing file (`FileNotFoundError`); a
      file that `torch.load()` rejects; a payload of another form; `data_ptrs` without an entry or with a value
      that is not an `int`; `rng_states` of a wrong form, and a `cuda_state` that does not match `cpu_mode`; an
      outputs file with a key that is not a `str`, with a tensor that fails `is_supported_tensor()`, and with
      another leaf type.
   3. `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` and a file with a type that the weights-only unpickler rejects, for
      example a `torch.Generator` ([weights-only-env-override.md](../_facts/weights-only-env-override.md)): the
      `RuntimeError` names the variable and its value, ends with the type and the message of the error of
      `torch.load()`, and has that error as its cause. Without the variable, the error of `torch.load()` for a
      corrupt file leaves the helper unchanged (the file with the `torch.Generator` loads without the variable, so
      it cannot show this). The test of a rank that reads with the variable set
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.7) is in Step 48, and Step 27 has a test
      of the failure status inside the test process.
   4. `compare_outputs()` ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.5): the same NaN
      payload is equal; distinct NaN payloads differ, and for `float` leaves the text has their bytes in
      hexadecimal; 0.0 and -0.0 differ; each of these as a tensor, a Python `float` and a `numpy.float64`; other
      strides, a conj view, `torch.nn.Parameter` against a plain tensor and another `requires_grad` are equal; a
      `list` in place of a `tuple` and empty containers are equal; another dtype, other sizes, another leaf type,
      a missing name and an extra name (in the order of item: 6.5.3), a value that the walk rejects (a key that is
      not a `str`, a cyclic container, a dataclass field that is not initialized), and a tensor of `result` that
      fails `is_supported_tensor()` (sparse, nested, `meta`, quantized, sub-byte integer, a `torch.Tensor`
      subclass) are differences, and no case ends the process; an invalid entry of `expected` raises
      `UnsupportedData`, also under a key that `result` does not have.
   5. Only with option 1 of Q20.1: `alignment_warnings()` returns an empty list for the result of a read.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_data_files_read_compare.py`, started as Step 01 defines.
   2. Checklist:
      1. the reads follow instance_a_7_4.md: 7.4 and the locations of E17.2 and E17.7;
      2. `compare_outputs()` follows instance_a_7_7.md: 7.7, with the per-name check of item: 6.5.5;
      3. one device tensor at a time is copied to the CPU;
      4. the step has no check of FD30.4;
      5. no rank-log, xfuser or pytest import.
