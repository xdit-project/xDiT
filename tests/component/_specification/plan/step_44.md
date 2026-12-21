# Step 44: Overlapping and multi-dtype storages (FD30.5) and alignment warnings (FD30.4)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `code`. Complete `save_inputs()` of `harness/data_files.py` with the memory sharing that the
   data files cannot keep (FD30.5 ([requirements_FD.md](../requirements_FD.md))): the detection of storages that overlap, and the clones for views of one storage
   with different dtypes, with the rebuild of the input structure for the save. Implement `alignment_warnings()`
   (FD30.4). After this step, such inputs give a DUMPED call with warnings in place of an UNSUPPORTED call.
2. **Prerequisites.** Step 16 (`device.alignment()`). Step 18 (the walk over the inputs, with the names and the
   memo). Step 19 (`save_inputs()`, which writes the data pointers). Step 20 (`read_inputs()`, `ReadInputs`, and
   `alignment_warnings()` in the form of the answer to Q20.1). Step 27 (the replay, with both options of Q20.1:
   with option 1 it calls `alignment_warnings()`; with option 2 this step adds the call to `replay.py` and two
   tests to the test file of Step 27). Step 39 (`InstanceB.cast_inputs_of_a()`, for the test of item 8.9, and the
   rebuild at the location of E17.6). Step 13 (gate: E13.4, the form of `warnings=` that carries the texts of this
   step). Step 17 (gate: E17.2, E17.3, E17.4, E17.5, E17.6; the answer to Q20.1 in Step 20). Step 42 (gate: only
   the answer to Q44.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/data_files.py` (mandated: [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness/replay.py` (mandated: [instance_a.md](../instance_a.md) section 2.3), only if
      Q20.1 has option 2 (item 6.7.2).
   3. `<harness tests>/test_data_files_sharing.py` (suggested; location from Step 01).
   4. `<harness tests>/test_data_files_alignment.py` (suggested; location from Step 01).
   5. `<harness tests>/test_data_files_save.py` (the test file of Step 19): this step removes the test of Step 19.8.4,
      which the test of item 8.2 replaces.
   6. `<harness tests>/test_replay.py` (the test file of Step 27), only if Q20.1 has option 2: this step adds the
      tests of item 8.11.
4. **Authoritative references.**
   1. Requirements: FD30.1, FD30.4, FD30.5, FD30.6, RL60 ([requirements_RL.md](../requirements_RL.md)), HL100 ([requirements_HL.md](../requirements_HL.md)), HL140.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.8.3.7, 5.3 (the text before item 1, and
      items 4-7), 5.5.1, 7.2.2.3 and 7.5; the definitions that the location table of Step 17 names for E17.2, E17.4,
      E17.5 and E17.6.
   3. Facts: [save-nondivisible-storage.md](../_facts/save-nondivisible-storage.md).
   4. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 13.3, 18; `instance_b.md`: 19.6;
      `harness_tests.md (new file)`: 21.2, 21.3, 21.5, 21.6, 22.11, and 24.6 only with option 2 of Q20.1).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q44.1: not answered (asked in Step 42).
6. **Scope and key invariants.**
   1. **Storages that overlap** ([instance_a.md](../instance_a.md) section 5.3.4):
      1. the check uses the distinct storages of the input tensors of the run, counted by the storage behind the
         Python object (`storage._cdata`), not by the Python object;
      2. for each device, it sorts the byte ranges `[data_ptr, data_ptr + nbytes)` by their start addresses and
         skips the storages of 0 bytes. It keeps the largest end so far: a range that starts below that end joins
         the current group, and another range starts the next group. A comparison of neighbors only is not enough;
      3. for each group of two or more storages, `save_inputs()` adds one warning that names the inputs on these
         storages. The save keeps these storages as separate storages;
      4. the check runs before the clones of item 2, on the storages of the run.
   2. **Views of one storage with different dtypes** ([instance_a.md](../instance_a.md) section 5.3.5):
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
         of a plain `torch.Tensor` and `t.__dict__` are ignored ([spec_update.md](../../spec_update.md)
         `instance_b.md`: 19.6);
      5. `save_inputs()` adds a warning that names the inputs of the kept dtype and the inputs of each dtype with a
         clone;
      6. an exception of a clone leaves `save_inputs()`, so the capture makes the call UNSUPPORTED
         ([instance_a.md](../instance_a.md) sections 5.3.5.5 and 5.5.1). A save that raises returns no warnings
         ([instance_a.md](../instance_a.md) section 5.3).
   3. **Rebuild** ([instance_a.md](../instance_a.md) section 5.3.5.3). The tensors of item 2 replace the tensors of
      the run in a copy of the input structure that only the save uses. The inputs of the call stay unchanged,
      because the component runs on them in RL60.3. The rebuild keeps one object for each container and each tensor
      that the inputs contain several times, with a memo keyed by `id()` (FD30.1). It uses the rule of each
      container of the closed set: `tuple`, `list`, `NamedTuple` with `type(obj)(*items)`, `dict`, `OrderedDict`,
      `defaultdict` with its `default_factory`, and a dataclass that is not a mapping. The rule for such a
      dataclass, also for a field with `field(init=False)` and for `__post_init__()`, is the definition of E17.5.
      The matching of the container types is the definition of E17.4.
   4. The harness has one copy of the container rules of the rebuild ([index.md](../index.md) section 2.1.6).
      `cast_inputs_of_a()` (Step 39) needs the same rebuild before this step. The location of E17.6 names the
      module of the rebuild and the step that implements it first. This step uses that code and adds no second
      copy. If the code needs a change for the clones, this step keeps its interface for Step 39
      ([plan.md](../plan.md) section 3.4.1).
   5. **Data pointers** ([instance_a.md](../instance_a.md) section 5.3.6). The inputs file holds the data pointer of
      each input tensor of the run, taken before the clones of item 2. This step keeps that order.
   6. **`alignment_warnings(read, args, kwargs) -> list[str]`** ([instance_a.md](../instance_a.md) section 7.5):
      1. it walks `args` and `kwargs` with the walk of the inputs, so the tensors get the names of the save. It
         checks each tensor object one time, with the name of its first place in the walk;
      2. it checks only a tensor that has at least one element and that is an object of the read: the walk of
         `read.args` and `read.kwargs` reaches the same object. Thus it skips a tensor with 0 elements and a tensor
         that the cast of B makes (FD30.4);
      3. for a checked tensor `t`, `a` is `device.alignment(t.device)`, `r_run` is `read.data_ptrs[name] % a`, and
         `r_replay` is `t.data_ptr() % a`. If they differ, the function adds a warning that names the input, both
         remainders and `a`;
      4. a name that is missing in `read.data_ptrs` raises. `read_inputs()` validated the names of the read, so
         this shows a defect of the contract of `cast_inputs_of_a()`, and the exception ends the rank
         ([instance_a.md](../instance_a.md) sections 7.3.5 and 7.5.4).
   7. The signature `save_inputs(path, args, kwargs, rng_states) -> list[str]` and the payload of the inputs file
      (E17.2) do not change in this step: the data pointers are in the file from Step 19 on
      ([spec_update.md](../../spec_update.md) `files.md`: 18). The capture (Step 25) already puts the warnings that
      `save_inputs()` returns into the record of the call (FD30.6). For `alignment_warnings()`, the answer to
      Q20.1 (Step 17; Step 20.5) decides which step holds three things: the call of the function in
      `replay.py`; the test of the warnings in the record that ends the procedure
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.6); and the defect test for an
      exception of the function ([instance_a.md](../instance_a.md) section 7.3.5):
      1. option 1 (Step 20 holds the function with the signature of [instance_a.md](../instance_a.md) section 7.5
         and an empty result): Step 27 holds the call and the two tests (Step 27.6.3.3, Step 27.8.7 and Step 27.8.9).
         This step replaces only the body of the function and changes no line of `replay.py`;
      2. option 2 (no function before this step): this step adds the function. It adds the call to RL100.2
         of the procedure in `replay.py`, after the read and the cast and outside their `try`
         ([instance_a.md](../instance_a.md) section 7.2.2.3; Step 27.6.3.3 and Step 27.6.6), and the rank appends
         the warnings to the list of the warnings of the call. It adds the two tests of item 8.11 to the test file
         of Step 27. It changes no other line of `replay.py` ([plan.md](../plan.md) section 3.4.1).
   8. The texts of the warnings follow the answer to Q44.1. A text names the inputs with the names of
      [instance_a.md](../instance_a.md) section 5.3.7.
   9. `data_files.py` uses no rank log, no pytest and no xfuser (HL100; [instance_a.md](../instance_a.md) section
      2.3).
   10. Limitation that Step 84 documents: in the replay, tensors of different dtypes or of different storages do not
       share memory (FD30.5).
   11. Not in this step: the check of the 512-byte alignment on a GPU (Step 82); the tests of the data files that
       need a GPU (Step 50); the cast of the inputs of A (Step 39).
7. **Estimated production code lines.** About 110-150: the overlap check about 30, the groups, the clones and the
   tensors on the clones about 50, `alignment_warnings()` about 30, and up to about 40 for a change of the rebuild
   code of E17.6 for the clones. With option 2 of Q20.1, the call in `replay.py` adds about 3 lines.
8. **Required tests.** All tests run on the CPU, also inside `torch.inference_mode()`, because the rank runs the
   saves and the replays inside it ([instance_a.md](../instance_a.md) section 2.6.1.4).
   1. Overlap: three storages with the ranges of the form [0, 100), [10, 20) and [30, 40) are one group with one
      warning; storages of 0 bytes are not in a group; storages that do not overlap give no warning; two storages
      that overlap (a slice of an `UntypedStorage`) give a warning and are separate storages after the read
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.2, 21.3).
   2. Views of one storage with two dtypes ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.2):
      no exception of `torch.save()`; one warning; after the read, the tensors of each dtype are on their own shared
      storage, with the sizes, the strides, the storage offsets and the values of the run; the dtype with the largest
      total `nbytes` keeps its storages; the tie rule; one clone for each `(dtype, storage)` pair. This test takes the
      place of the test of Step 19.8.4 for the state before this step (the `RuntimeError` of `torch.save()`
      leaves `save_inputs()`): this step removes that test from the test file of Step 19 (item 3.5).
   3. Two storages that start at the same address with different dtypes: the warnings of items 1 and 2, and separate
      storages after the read ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.2).
   4. A cloned input with the conj bit: the read gives the conj bit and the values of the input. A cloned input of
      the type `torch.nn.Parameter`: the read gives this type and `requires_grad` of the input
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.11).
   5. After `save_inputs()`, the inputs of the call are the same objects on the same storages. The rebuild keeps
      one object for an object that the inputs contain two times, for each container of the closed set, with the
      dataclass cases of E17.5.
   6. The data pointers in the file are those of the run, also for a tensor that the save clones.
   7. An exception of a clone (the test replaces `UntypedStorage.clone`) leaves `save_inputs()`, and no file
      exists after it.
   8. `alignment_warnings()`: remainders that differ give one warning with the input name, both remainders and the
      alignment; equal remainders give none; a tensor with 0 elements has no check; a tensor that is not an object
      of the read has no check; a tensor object in two places has one check, with the name of its first place; a
      name that is missing in `read.data_ptrs` raises. The test makes the difference of the remainders with a
      `ReadInputs` object whose `data_ptrs` it changes.
   9. No alignment check for the tensors that the cast makes ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 21.5; [instance_a.md](../instance_a.md) section 7.5.2.2): the test reads an inputs
      file, calls `InstanceB.cast_inputs_of_a()` (Step 39) on the arguments of the read, and changes `data_ptrs` of the
      read so that each remainder differs. `alignment_warnings()` gives a warning for each tensor that the cast did not
      make, and none for a tensor that the cast made.
   10. Inputs with views of one storage with two dtypes and with two storages that overlap: one call of `save_inputs()`
       returns both warnings ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.6). The test of
       the records is in Step 48.
   11. Only with option 2 of Q20.1 (item 6.7.2), in the test file of Step 27 and with the stand-ins of the tests of
       Step 27:
       1. with a stand-in for `alignment_warnings()` that returns two warnings, both are in the record that ends
          the procedure, PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE have none, and the next record of the
          call has none ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.6 and 24.6;
          [instance_a.md](../instance_a.md) section 7.2.8);
       2. an exception of `alignment_warnings()` leaves `replay_phase()`, and the call has no failure status
          ([instance_a.md](../instance_a.md) section 7.3.5).

       With option 1 of Q20.1, Step 27 holds these two tests (Step 27.8.7 and Step 27.8.9).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_data_files_sharing.py
      <harness tests>/test_data_files_alignment.py`, with the packaging of Step 01. Then the test files of Steps
      19, 20 and 27, to show that the best-case path did not change and, with option 2 of Q20.1, to run the tests
      of item 8.11.
   2. Checklist:
      1. the overlap check runs before the clones and finds overlaps that are not between neighbors;
      2. the inputs of the call are not mutated;
      3. the harness has one copy of the container rules of the rebuild, at the location of E17.6;
      4. the data pointers come from before the clones;
      5. the texts of the warnings are those of the answer to Q44.1;
      6. `alignment_warnings()` finds the tensors of the cast by identity only, without a copy of the mantissa rule
         ([instance_a.md](../instance_a.md) section 7.5.2.2);
      7. no rank log, no pytest and no xfuser in `data_files.py`;
      8. the work on `alignment_warnings()` follows the answer to Q20.1 (item 6.7): with option 1, `replay.py` and
         the test file of Step 27 are unchanged; with option 2, `replay.py` has only the call as its change, and
         the test file of Step 27 has the two tests of item 8.11;
      9. the test file of Step 19 has no test of the state before this step (item 8.2).
