# Step 82: GPU test of the alignment

Plan rules: [plan.md](../plan.md). Stage overview: [stage_8_wan22_and_closure.md](stage_8_wan22_and_closure.md).

1. **Type and goal.** `test`. The step adds the test of the alignment of 512 bytes of the device allocator
   (FD30.4 ([requirements_FD.md](../requirements_FD.md))), which needs a GPU.
2. **Prerequisites.** Step 16 (`device.alignment()`), Steps 19 and 20 (`save_inputs()`, `read_inputs()`), Step 44
   (`alignment_warnings()`). Gates: Step 01 (E01.2.1.4: the place of the tests that need a GPU), Step 46 (E46.2,
   E46.5) and Step 80 (Q82.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/harness_tests/gpu/test_gpu_alignment.py` (suggested;
      [harness_tests.md](../harness_tests.md), section 2.1.2).
4. **Authoritative references.**
   1. Requirements: HL140 ([requirements_HL.md](../requirements_HL.md)), FD30.1, FD30.4.
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.8.3.7 and 7.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 16, 21.3).
   4. Entities: E46.2 (its table gives the items 16 and 21.3 to this step) and E46.5 (Step 46).
5. **Answers to single-step questions.**
   1. Q82.1: not answered (asked in Step 80).
6. **Scope and key invariants.**
   1. `device.alignment()` gives 512 bytes for a `cuda` device, from the allocator of torch 2.13 and a probe with
      ROCm ([instance_a.md](../instance_a.md) section 2.8.3.7). The test checks this value against the real
      allocator of the device. Its assertions follow the answer of Q82.1.
   2. The test needs one GPU. Reason for the GPU: the alignment is a property of the device allocator, and the
      tests of the harness run on CPU unless the tested behavior needs a GPU (HL140;
      [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 16).
   3. The module makes no device tensor during the import or the collection, so that a collection without a GPU
      works.
   4. The selection of this test, and its exclusion from the CPU run of the tests of the harness, follow E46.5.
   5. **Limits of the step.** The CPU tests of the alignment warning (other remainders, tensors with 0 elements)
      belong to Step 44. The other GPU-only tests of the data files belong to Step 50.
7. **Estimated production code lines.** 0 (test code only).
8. **Required tests.** The assertions of the answer of Q82.1.
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `/opt/brr/brr run --gpus 1 -- python -m pytest gpu/test_gpu_alignment.py`
      ([harness_tests.md](../harness_tests.md), section 3.3), with the selection of E46.5.
   2. Command: the CPU run of the tests of the harness, as E46.5 defines it, does not run this test.
   3. Checklist: the test passed on a GPU and is not counted when it is skipped or deselected; no assertion only
      repeats the constant of `device.alignment()`; the collection works without a GPU.
