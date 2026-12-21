# Step 19: `data_files.py`: save of the inputs and the outputs (best case)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Add the content identifiers, `save_inputs()` and `save_outputs()` to
   `harness/data_files.py`, without the handling of FD30.5 ([requirements_FD.md](../requirements_FD.md)) (Step 44).
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 17
   (gate: E17.1, E17.2 and Q19.1), Step 18.
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_data_files_save.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: TD75.4 ([requirements_TD.md](../requirements_TD.md)), RL60.2 ([requirements_RL.md](../requirements_RL.md)), RL60.4, FD30.1-FD30.3, FD30.5.
   2. Up-to-date specification: [instance_a_5_3.md](../instance_a_5_3.md): 5.3, [instance_a_5_4.md](../instance_a_5_4.md): 5.4, [instance_a_5_5.md](../instance_a_5_5.md): 5.5.2.
   3. [spec_update.md](../../spec_update.md) (`files.md`: 9, 12 and 18).
   4. Facts: [save-nondivisible-storage.md](../_facts/save-nondivisible-storage.md),
      [dtypes-save-and-byte-view.md](../_facts/dtypes-save-and-byte-view.md),
      [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md).
   5. Gate locations: the table of Step 17 for E17.1 and E17.2.
   6. Design basis: none.
5. **Answers to single-step questions.**
   1. Q19.1: not answered (asked in Step 17).
6. **Scope and key invariants.**
   1. The three content identifiers of E17.1, as constants of `data_files.py`
      (instance_a_2_3.md: 2.3).
   2. `save_inputs(path, args, kwargs, rng_states) -> list[str]` (instance_a_5_3.md: 5.3):
      1. Checks before the save, each with `UnsupportedData`: the walk of Step 18 (types, cycles, dataclass
         fields, `is_supported_tensor()`, dtypes); the neg bit of each input tensor (`t.is_neg()`, instance_a_5_3.md: 5.3.2.4); and the storage divisibility (`t.untyped_storage().nbytes() % t.element_size() != 0`) for the
         dtypes `torch.float16`, `torch.bfloat16`, `torch.float32`, `torch.float64`, `torch.int16`,
         `torch.int32`, `torch.int64`, `torch.complex64` and `torch.complex128` (instance_a_5_3.md: 5.3.2.5).
      2. The file holds `args`, `kwargs`, `rng_states` and the data pointer of each input tensor of the run with
         the name of the input, in the payload of E17.2 (instance_a_5_3.md: 5.3.1, 5.3.6).
      3. One `torch.save()` call writes the file, so that the storage sharing among the inputs stays (FD30.1;
         instance_a_5_3.md: 5.3.1.1).
   3. `save_outputs(path, result)` (instance_a_5_4.md: 5.4):
      1. It walks `result` with the walk over the outputs of Step 18. Before it opens the file, it raises
         `UnsupportedData` for a rejection of the walk, for an output tensor that fails `is_supported_tensor()`,
         and for an output tensor with the dtype `torch.float4_e2m1fn_x2` or a `bits` dtype (`torch.bits8`,
         `torch.bits16`, `torch.bits1x8`, `torch.bits2x4`, `torch.bits4x2`) (instance_a_5_4.md: 5.4.1).
      2. Compaction: it detaches each output tensor and puts it on the CPU as a plain `torch.Tensor`. It clones
         the tensor on the CPU when its storage is oversized (`storage.nbytes() > t.numel() * t.element_size()`),
         when the storage size is not divisible (`storage.nbytes() % t.element_size() != 0`), or when the tensor
         shares `data_ptr()` with another output tensor of another dtype (instance_a_5_4.md: 5.4.2; FD30.2).
      3. One `torch.save()` call writes the file in the payload of E17.2.
   4. Write rule of both functions (instance_a_5_3.md: 5.3.8, instance_a_5_4.md: 5.4.2): the file is opened
      with the mode `"xb"`, and the file object goes to `torch.save()`. If the write raises after `open()`
      succeeded, the function unlinks `path`, ignores an `OSError` of the unlink, and lets the exception of the
      write leave. It never unlinks after `FileExistsError`.
   5. FD30.5 is not in this step. Step 44 implements the overlap check, the clones and the rebuild
      (instance_a_5_3.md: 5.3.4-5.3.5). Until Step 44:
      1. `save_inputs()` has the signature of instance_a_5_3.md: 5.3 and returns an empty list.
      2. For views of one storage with different dtypes, and for different storages that start at the same
         address with different dtypes, `torch.save()` raises `RuntimeError` (instance_a_5_3.md: 5.3.5.1). item: 6.4 removes the
         file and lets the exception leave. The capture (Step 25) makes each `Exception` of a save the reason of
         UNSUPPORTED, with `traceback=` (instance_a_5_5.md: 5.5.2). Thus such a call is UNSUPPORTED until Step 44.
      3. Different storages that overlap in memory are saved as separate storages (instance_a_5_3.md: 5.3.4.3). The call
         gets no warning until Step 44, so the loss of this memory sharing in the replay is not reported.
      4. The data pointers of item: 6.2.2 are in the file from this step on, because `read_inputs()` requires them
         ([instance_a_7_4.md](../instance_a_7_4.md): 7.4.1.1). Step 44 changes no signature and no payload: it adds the overlap check, the clones on
         a copy of the input structure and the warnings inside `save_inputs()`
         (plan.md: 3.4.1).
      5. Q19.1 asks the user to accept the state of item: 6.5.2-6.5.3 for the milestones M1 and M2.
   6. The reasons of `UnsupportedData` follow the rule that Step 18 records (Q18.1).
   7. No rank log, no pytest and no xfuser (instance_a_2_3.md: 2.3; HL100 ([requirements_HL.md](../requirements_HL.md))).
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
      is not divisible, and of two outputs of different dtypes on one data pointer; a `torch.nn.Parameter` and a
      tensor with `requires_grad` are plain tensors in the file.
   3. Write rule: a file that exists gives `FileExistsError` and keeps its content; a `torch.save()` that fails
      after the open (a test double) leaves no file, and its exception leaves the function; an `OSError` of the
      unlink is ignored.
   4. State until Step 44: for two views of one storage with two dtypes, the `RuntimeError` of `torch.save()`
      leaves `save_inputs()` and no file stays. Step 44 replaces this test.
   5. The round trips of the saved files are tests of Step 20.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_data_files_save.py`, started as Step 01 defines.
   2. Checklist:
      1. the content identifiers and the payloads are those at the locations of E17.1 and E17.2;
      2. the inputs of the caller are unchanged;
      3. one `torch.save()` call for each file;
      4. the checks of the outputs run before the open;
      5. the removal of a partial file is exact (item: 6.4);
      6. the step has no code of FD30.5.
