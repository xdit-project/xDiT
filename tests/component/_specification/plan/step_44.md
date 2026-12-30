# Step 44: Overlapping and multi-dtype storages ([requirements_FD.md](../requirements_FD.md): FD30.5) and alignment warnings (FD30.4)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `code`. Complete `save_inputs()` of `harness/data_files.py` with the memory sharing that the
   data files cannot keep (FD30.5): the detection of storages that overlap, and the clones for views of one storage
   with different dtypes. Implement `alignment_warnings()`
   (FD30.4). After this step, such inputs give a DUMPED call with warnings. Before it, they give an UNSUPPORTED call or no warning ([step_19.md](step_19.md): 6.5).
2. **Prerequisites.** Step 16 (`device.alignment()`). Step 18 (`input_tensors()` and `rebuild_inputs()`). Step 19 (`save_inputs()`, which writes the data pointers). Step 20 (`read_inputs()`, `ReadInputs`, and
   `alignment_warnings()`, which returns an empty list until this step). Step 27 (the replay, which calls `alignment_warnings()`). Step 39 (`InstanceB.cast_inputs_of_a()`, for the test of item: 8.9). Step 13 (gate: E13.4, the form of `warnings=` that carries the texts of this
   step). Step 17 (gate: E17.2-E17.6). Step 42 (gate: only
   the answer to Q44.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_data_files_sharing.py` (suggested; location from Step 01).
   3. `<harness tests>/test_data_files_alignment.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: FD30.1, FD30.4-FD30.6, [requirements_RL.md](../requirements_RL.md): RL60, [requirements_HL.md](../requirements_HL.md): HL100, HL140.
   2. Up-to-date specification: [instance_a_2_8.md](../instance_a_2_8.md): 2.8.3.7, [instance_a_5_3.md](../instance_a_5_3.md): 5.3 (the text before instance_a_5_3.md: 5.3.1, and
      instance_a_5_3.md: 5.3.4-5.3.7), [instance_a_5_5.md](../instance_a_5_5.md): 5.5.1, [instance_a_7_2.md](../instance_a_7_2.md): 7.2.2.3, [instance_a_7_5.md](../instance_a_7_5.md): 7.5; [files_new.md](../files_new.md): 3.2.1, 3.3-3.4.
   3. Facts: [save-nondivisible-storage.md](../_facts/save-nondivisible-storage.md).
   4. Handover notes: [su_instance_b.md](../../su_instance_b.md): 19.6;
      [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 21.2-21.3, 21.5-21.6, 22.11.
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q44.1: not answered (asked in Step 42).
6. **Scope and key invariants.**
   1. **Storages that overlap** (instance_a_5_3.md: 5.3.4):
      1. the check uses the distinct storages of the input tensors of the run, counted by the storage behind the
         Python object (`storage._cdata`), not by the Python object;
      2. for each device, it sorts the byte ranges `[data_ptr, data_ptr + nbytes)` by their start addresses and
         skips the storages of 0 bytes. It keeps the largest end so far: a range that starts below that end joins
         the current group, and another range starts the next group. A comparison of neighbors only is not enough;
      3. for each group of two or more storages, `save_inputs()` adds one warning that names the inputs on these
         storages. The save keeps these storages as separate storages;
      4. the check runs before the clones of item: 6.2, on the storages of the run.
   2. **Views of one storage with different dtypes** (instance_a_5_3.md: 5.3.5):
      1. `save_inputs()` groups the input tensors as `torch.save()` does: by the data pointer of the storage, without
         the data pointer 0. Thus different storages that start at the same address are in one group;
      2. in a group with several dtypes, the dtype with the largest total `nbytes` of its distinct storages keeps
         its storages. The first dtype in the order of the walk wins a tie;
      3. for each other dtype, `save_inputs()` clones each distinct storage one time, keyed by `(dtype,
         storage._cdata)`, with `UntypedStorage.clone()`, and makes each tensor again on the clone with
         `torch.empty(0, dtype=t.dtype, device=t.device).set_(clone, t.storage_offset(), t.size(), t.stride())`.
         The tensors of one dtype keep their storage sharing and their storage sizes (FD30.1);
      4. if `t.is_conj()`, the tensor of the save is `.conj()` of the tensor that `set_()` makes. If `type(t)` is
         `torch.nn.Parameter`, it is `torch.nn.Parameter(tensor, requires_grad=t.requires_grad)`. `requires_grad`
         of a plain `torch.Tensor` and `t.__dict__` are ignored (su_instance_b.md: 19.6);
      5. `save_inputs()` adds a warning that names the inputs of the kept dtype and the inputs of each dtype with a
         clone;
      6. an exception of a clone leaves `save_inputs()`, so the capture makes the call UNSUPPORTED
         (instance_a_5_3.md: 5.3.5.5, instance_a_5_5.md: 5.5.1). A save that raises returns no warnings
         (instance_a_5_3.md: 5.3).
   3. **Rebuild** (instance_a_5_3.md: 5.3.5.3). `rebuild_inputs()` of Step 18 puts the tensors of item: 6.2 in the place of the tensors of
      the run, in a copy of the input structure that only the save uses. The inputs of the call stay unchanged,
      because the component runs on them in RL60.3.
   4. This step adds no second copy of the rules of the containers ([index.md](../index.md): 2.1.6), and it does not change the interface of `rebuild_inputs()`, which `cast_inputs_of_a()` (Step 39) also uses.
   5. **Data pointers** (instance_a_5_3.md: 5.3.6). The inputs file holds the data pointer of
      each input tensor of the run, taken before the clones of item: 6.2. This step keeps that order.
   6. **`alignment_warnings(read, args, kwargs) -> list[str]`** (instance_a_7_5.md: 7.5):
      1. it walks `args` and `kwargs` with the walk of the inputs, so the tensors get the names of the save. It
         checks each tensor object one time, with the name of its first place in the walk;
      2. it checks only a tensor that has at least one element and that is an object of the read: the walk of
         `read.args` and `read.kwargs` reaches the same object. Thus it skips a tensor with 0 elements and a tensor
         that the cast of B makes (FD30.4);
      3. for a checked tensor `t`, `a` is `device.alignment(t.device)`, `r_run` is `read.data_ptrs[name] % a`, and
         `r_replay` is `t.data_ptr() % a`. If they differ, the function adds a warning that names the input, both
         remainders and `a`;
      4. a name that is missing in `read.data_ptrs` raises. This shows a defect, for example of `cast_inputs_of_a()`, and the exception ends the rank
         ([instance_a_7_3.md](../instance_a_7_3.md): 7.3.5, instance_a_7_5.md: 7.5.4).
   7. The signature `save_inputs(path, args, kwargs, rng_states) -> list[str]` and the payload of the inputs file
      (files_new.md: 3.2.1) do not change in this step: the data pointers are in the file from Step 19 on. The capture (Step 25) already puts the warnings that
      `save_inputs()` returns into the record of the call (FD30.6). Step 27 holds the call of `alignment_warnings()` in `replay.py`, the test of its warnings in the record that ends the procedure, and the defect test for an exception of the function ([step_27.md](step_27.md): 6.3.3, 8.7, 8.9).
      This step changes only the body and the docstring of the function, which says until now that the check is not implemented, and no line of `replay.py`.
   8. The texts of the warnings follow the answer to Q44.1. A text names the inputs with the names of
      instance_a_5_3.md: 5.3.7.
   9. `data_files.py` uses no rank log, no pytest and no xfuser (HL100; instance_a_2_3.md: 2.3).
   10. Limitation that Step 84 documents: in the replay, tensors of different dtypes or of different storages do not
       share memory (FD30.5).
   11. Not in this step: the check of the 512-byte alignment on a GPU (Step 82); the tests of the data files that
       need a GPU (Step 50); the cast of the inputs of A (Step 39).
7. **Estimated production code lines.** About 110: the overlap check about 30, the groups, the clones and the
   tensors on the clones about 50, and `alignment_warnings()` about 30.
8. **Required tests.** All tests run on the CPU, also inside `torch.inference_mode()`, because the rank runs the
   saves and the replays inside it ([instance_a_2_6.md](../instance_a_2_6.md): 2.6.1.4).
   1. Overlap: three storages with the ranges of the form [0, 100), [10, 20) and [30, 40) are one group with one
      warning; storages of 0 bytes are not in a group; storages that do not overlap give no warning; two storages
      that overlap (a slice of an `UntypedStorage`) give a warning and are separate storages after the read
      (su_harness_tests_new_file.md: 21.2-21.3).
   2. Views of one storage with two dtypes (su_harness_tests_new_file.md: 21.2):
      no exception of `torch.save()`; one warning; after the read, the tensors of each dtype are on their own shared
      storage, with the sizes, the strides, the storage offsets and the values of the run; the dtype with the largest
      total `nbytes` keeps its storages; the tie rule; one clone for each `(dtype, storage)` pair. One example has the dtypes `torch.uint8` and `torch.uint16`: `torch.save()` raises no exception for this pair without the clone, but the clone and the warning are the same.
   3. Two storages that start at the same address with different dtypes: the warnings of item: 8.1-8.2, and separate
      storages after the read (su_harness_tests_new_file.md: 21.2).
   4. A cloned input with the conj bit: the read gives the conj bit and the values of the input. A cloned input of
      the type `torch.nn.Parameter`: the read gives this type and `requires_grad` of the input
      (su_harness_tests_new_file.md: 22.11).
   5. After `save_inputs()`, the inputs of the call are the same objects on the same storages. The rebuild keeps
      one object for an object that the inputs contain two times, for each container of files_new.md: 3.4.
   6. The data pointers in the file are those of the run, also for a tensor that the save clones.
   7. An exception of a clone (the test replaces `UntypedStorage.clone`) leaves `save_inputs()`, and no file
      exists after it.
   8. `alignment_warnings()`: remainders that differ give one warning with the input name, both remainders and the
      alignment; equal remainders give none; a tensor with 0 elements has no check; a tensor that is not an object
      of the read has no check; a tensor object in two places has one check, with the name of its first place; a
      name that is missing in `read.data_ptrs` raises. The test makes the difference of the remainders with a
      `ReadInputs` object whose `data_ptrs` it changes.
   9. No alignment check for the tensors that the cast makes (su_harness_tests_new_file.md: 21.5; instance_a_7_5.md: 7.5.2.2): the test reads an inputs
      file, calls `InstanceB.cast_inputs_of_a()` (Step 39) on the arguments of the read, and changes `data_ptrs` of the
      read so that each remainder differs. `alignment_warnings()` gives a warning for each tensor that the cast did not
      make, and none for a tensor that the cast made. The test does this for a cast that changes the element size (`bfloat16` to `float32`) and for a cast that does not (`bfloat16` to `float16`).
   10. Inputs with views of one storage with two dtypes and with two storages that overlap: one call of `save_inputs()`
       returns both warnings (su_harness_tests_new_file.md: 21.6). The test of
       the records is in Step 48.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_data_files_sharing.py
      <harness tests>/test_data_files_alignment.py`, with the packaging of Step 01. Then the test files of Steps
      19, 20 and 27, to show that the best-case path did not change.
   2. Checklist:
      1. the overlap check runs before the clones and finds overlaps that are not between neighbors;
      2. the inputs of the call are not mutated;
      3. the clones use `rebuild_inputs()` of Step 18, without a second copy of the rules of the containers;
      4. the data pointers come from before the clones;
      5. the texts of the warnings are those of the answer to Q44.1;
      6. `alignment_warnings()` finds the tensors of the cast by identity only, without a copy of the mantissa rule
         (instance_a_7_5.md: 7.5.2.2);
      7. no rank log, no pytest and no xfuser in `data_files.py`;
      8. `replay.py` and the test file of Step 27 are unchanged;
      9. the test file of Step 19 has no test of the state before this step.
