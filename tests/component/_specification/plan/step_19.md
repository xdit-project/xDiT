# Step 19: `data_files.py`: save of the inputs and the outputs (best case)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Add the content identifiers, `save_inputs()` and `save_outputs()` to
   `harness/data_files.py`, without the handling of [requirements_FD.md](../requirements_FD.md): FD30.5 (Step 44).
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 17
   (gate: E17.1, E17.2 and Q19.1), Step 18.
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_data_files_save.py` (suggested; [harness_tests.md](../harness_tests.md): 2.1.1).
4. **Authoritative references.**
   1. Requirements: [requirements_TD.md](../requirements_TD.md): TD75.4, [requirements_RL.md](../requirements_RL.md): RL60.2, RL60.4, FD30.1-FD30.3, FD30.5.
   2. Up-to-date specification: [files_new_3.md](../files_new_3.md): 3.1-3.2, [instance_a_5_3.md](../instance_a_5_3.md): 5.3, [instance_a_5_4.md](../instance_a_5_4.md): 5.4, [instance_a_5_5.md](../instance_a_5_5.md): 5.5.2.
   3. Facts: [save-nondivisible-storage.md](../_facts/save-nondivisible-storage.md),
      [dtypes-save-and-byte-view.md](../_facts/dtypes-save-and-byte-view.md),
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md),
      [save-payload-boundaries.md](../_facts/save-payload-boundaries.md).
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q19.1: Yes. The user accepts the state of item: 6.5 for the milestones M1 (Step 31) and M2 (Step 41). The order of
      Steps 31, 41 and 44 stays.
6. **Scope and key invariants.**
   1. The three content identifiers, as constants of `data_files.py`: `INPUTS_CONTENT_ID = "inputs.pt"`, `OUTPUTS_CONTENT_ID = "outputs.pt"` and `REPLAY_CONTENT_ID = "replay.pt"`
      (files_new_3.md: 3.1, instance_a_2_3.md: 2.3).
   2. `save_inputs(path, args, kwargs, rng_states) -> list[str]` (instance_a_5_3.md: 5.3):
      1. Checks before the save, each with `UnsupportedData`: `input_tensors()` of Step 18 (types, cycles, dataclass
         fields, `is_supported_tensor()`, dtypes); the neg bit of each input tensor (`t.is_neg()`, instance_a_5_3.md: 5.3.2.4); and the storage divisibility (`t.untyped_storage().nbytes() % t.element_size() != 0`) for the
         dtypes `torch.float16`, `torch.bfloat16`, `torch.float32`, `torch.float64`, `torch.int16`,
         `torch.int32`, `torch.int64`, `torch.complex64` and `torch.complex128` (instance_a_5_3.md: 5.3.2.5).
      2. The file holds a `dict` with the keys `args`, `kwargs`, `rng_states` and `data_ptrs`. `data_ptrs` has the data pointer of each distinct input tensor object of the run, under
         the name that `input_tensors()` gives it (files_new_3.md: 3.2.1, instance_a_5_3.md: 5.3.1, 5.3.6).
      3. One `torch.save()` call writes the file, so that the storage sharing among the inputs stays (FD30.1;
         instance_a_5_3.md: 5.3.1.1).
   3. `save_outputs(path, result)` (instance_a_5_4.md: 5.4):
      1. It walks `result` with `flatten_outputs()` of Step 18, which also converts NumPy arrays and PIL images. Before it opens the file, it raises
         `UnsupportedData` for a rejection of the walk, for an output tensor that fails `is_supported_tensor()`,
         and for an output tensor with the dtype `torch.float4_e2m1fn_x2` or a `bits` dtype (`torch.bits8`,
         `torch.bits16`, `torch.bits1x8`, `torch.bits2x4`, `torch.bits4x2`) (instance_a_5_4.md: 5.4.1).
      2. Compaction: it detaches each output tensor and puts it on the CPU as a plain `torch.Tensor`. It clones
         the tensor on the CPU when its storage is oversized (`storage.nbytes() > t.numel() * t.element_size()`),
         when the storage size is not divisible (`storage.nbytes() % t.element_size() != 0`), or when its storage
         has the same `data_ptr()` as the storage of another output tensor of another dtype (instance_a_5_4.md: 5.4.2; FD30.2).
      3. One `torch.save()` call writes the flat `dict` from the output names to the leaves (files_new_3.md: 3.2.2).
   4. Write rule of both functions (instance_a_5_3.md: 5.3.8, instance_a_5_4.md: 5.4.2): the file is opened
      with the mode `"xb"`, and the file object goes to `torch.save()`. If the write raises after `open()`
      succeeded, the function unlinks `path`, ignores an `OSError` of the unlink, and lets the exception of the
      write leave. It never unlinks after `FileExistsError`.
   5. FD30.5 is not in this step. Step 44 implements the overlap check and the clones
      (instance_a_5_3.md: 5.3.4-5.3.5). Until Step 44:
      1. `save_inputs()` has the signature of instance_a_5_3.md: 5.3 and returns an empty list.
      2. For views of one storage with different dtypes, and for different storages that start at the same
         address with different dtypes, `torch.save()` raises `RuntimeError` (instance_a_5_3.md: 5.3.5.1). item: 6.4 removes the
         file and lets the exception leave. The capture (Step 25) makes each `Exception` of a save the reason of
         UNSUPPORTED, with `traceback=` (instance_a_5_5.md: 5.5.2). Thus such a call is UNSUPPORTED until Step 44.
         Exception: views with only the dtypes `torch.uint8`, `torch.uint16`, `torch.uint32` and `torch.uint64` stay on one storage, and the call gets no warning until Step 44 (save-payload-boundaries.md: fact 1).
      3. Different storages that overlap in memory are saved as separate storages (instance_a_5_3.md: 5.3.4.3). The call
         gets no warning until Step 44, so the loss of this memory sharing in the replay is not reported.
      4. The data pointers of item: 6.2.2 are in the file from this step on, because the inputs file has them for FD30.4 (instance_a_5_3.md: 5.3.6) and `ReadInputs` has the field
         ([instance_a_7_4.md](../instance_a_7_4.md): 7.4.1). Step 44 changes no signature and no payload: it adds the overlap check, the clones on
         a copy of the input structure and the warnings inside `save_inputs()`
         (plan.md: 3.4.1).
      5. The user accepts the state of item: 6.5.2-6.5.3 for the milestones M1 and M2, which run before Step 44 (Q19.1).
   6. The reasons of `UnsupportedData` follow the rule of instance_a_5_5.md: 5.5.1.
   7. No rank log, no pytest and no xfuser (instance_a_2_3.md: 2.3; [requirements_HL.md](../requirements_HL.md): HL100).
   8. Not in this step: the reads (Step 20); the basenames and the check of their length, which the capture does
      (Step 25; instance_a_5_3.md: 5.3.2.1); the saves from CUDA tensors, which Step 50
      tests.
7. **Estimated production code lines.** About 100.
8. **Required tests.** All on CPU.
   1. `save_inputs()`: returns an empty list; `UnsupportedData` for an input with the neg bit, for a storage size
      that is not divisible with each dtype of item: 6.2.1, and for each rejection of the walk; a `torch.uint16`
      tensor with a storage size that is not divisible passes; no file exists after `UnsupportedData`; one
      `torch.save()` call for one file.
   2. `save_outputs()`: `UnsupportedData` and no file for a rejection of the walk, for an output tensor that
      fails `is_supported_tensor()` (quantized, `torch.int1`, sparse, nested, `meta`, a `torch.Tensor` subclass
      other than `torch.nn.Parameter`), and for `torch.float4_e2m1fn_x2` and `torch.bits8`; compaction of a
      slice of a larger storage (the saved storage has `numel() * element_size()` bytes), of a storage size that
      is not divisible, and of two outputs of different dtypes on one storage, with equal and with different storage offsets (for example, on a storage of 8 bytes, a `torch.float32` view of 2 elements, and a `torch.int16` view of the element 1 that is expanded to 4 elements: only the comparison of the storage pointers finds this case); a `torch.nn.Parameter` and a
      tensor with `requires_grad` are plain tensors in the file; a NumPy array and a PIL image in `result` are tensors in the file.
   3. Write rule: a file that exists gives `FileExistsError` and keeps its content; a `torch.save()` that fails
      after the open (a test double) leaves no file, and its exception leaves the function; an `OSError` of the
      unlink is ignored.
   4. The round trips of the saved files are tests of Step 20.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest cpu/test_data_files_save.py`, started in `xDiT/tests/component/harness/harness_tests/` (harness_tests.md: 3.3.1).
   2. Checklist:
      1. the content identifiers and the payloads are those of files_new_3.md: 3.1-3.2;
      2. the inputs of the caller are unchanged;
      3. one `torch.save()` call for each file;
      4. the checks of the outputs run before the open;
      5. the removal of a partial file is exact (item: 6.4);
      6. the step has no code of FD30.5.
