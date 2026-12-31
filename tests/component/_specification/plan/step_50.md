# Step 50: Data-file tests that need a GPU

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `test`. Test, on one GPU, the behavior of `harness/data_files.py` that a CPU test cannot
   show: a device tensor in `expected` of `compare_outputs()`, the device and layout of input tensors, the device and state of a CUDA generator after a read,
   and `save_outputs()` of device tensors.
2. **Prerequisites.** Step 19 (`save_inputs()`, `save_outputs()`). Step 20 (`read_inputs()`, `read_outputs()`,
   `compare_outputs()`). Step 44, if the answer to Q50.1 adds the tests of [requirements_FD.md](../requirements_FD.md): FD30.5. Step 01 (gate: E01.2.1.4:
   the place of the tests that need a GPU). Step 17 (gate: E17.2, the payload that the tests read back, and E17.3, the CUDA generator input). Step 46
   (gate: E46.2, E46.5; Q50.1 answered).
3. **Target files.**
   1. `xDiT/tests/component/harness/harness_tests/gpu/test_data_files.py` (suggested;
      [harness_tests.md](../harness_tests.md): 2.1.2).
4. **Authoritative references.**
   1. Requirements: [requirements_HL.md](../requirements_HL.md): HL140, HL100, FD30.1-FD30.2, [requirements_RL.md](../requirements_RL.md): RL100.6.
   2. Up-to-date specification: [instance_a_5_4.md](../instance_a_5_4.md): 5.4.2, [instance_a_7_4.md](../instance_a_7_4.md): 7.4.1-7.4.2, [instance_a_7_7.md](../instance_a_7_7.md): 7.7.2.3; the
      definition that the location table of Step 46 names for E46.5.
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 16, 24.5.
   4. Repository guidance: none. The testing skill does not apply ([index.md](../index.md): 1.4).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q50.1: not answered (asked in Step 46).
6. **Scope and key invariants.**
   1. The tests call the functions of `data_files.py` in one process. They start no rank and need no fake runner.
      Reason: these functions use no rank log, so a script can call them (HL100;
      [instance_a_2_3.md](../instance_a_2_3.md): 2.3.4).
   2. The reason that each test needs a GPU (su_harness_tests_new_file.md: 16):
      1. `compare_outputs()` copies a device tensor of `expected` to the CPU for the byte view
         (instance_a_7_7.md: 7.7.2.3);
      2. `read_inputs()` gives no `map_location` to `torch.load()`, so each tensor gets the device that it had in
         the run (FD30.1; instance_a_7_4.md: 7.4.1). A CUDA generator is restored on its saved device index. Its next draws must be checked on that device ([files_new_3.md](../files_new_3.md): 3.3.2);
      3. `save_outputs()` detaches each output tensor and copies it to a plain CPU `torch.Tensor`
         (instance_a_5_4.md: 5.4.2).
   3. The tests run on 1 GPU through the scheduler: `/opt/brr/brr run --gpus 1 -- <command>`. They write only into
      the temporary directory of pytest.
   4. A CPU run of the tests of the harness does not run these tests, by the selection of E46.5. A test that did
      not run is not a validation: the report of the step
      gives the hardware, the command, and the numbers of passed, skipped and deselected tests.
   5. Not in this step: the alignment of 512 bytes on a GPU (Step 82); the real model (Steps 31, 41, 61, 83).
7. **Estimated production code lines.** 0 (test code only; about 100 lines).
8. **Required tests.**
   1. `compare_outputs()` with a `cuda` tensor in `expected` and a `cuda` tensor in `result`, and with a `cuda`
      tensor on one side only: equal values give no difference, a different value gives the difference of the
      bytes, and no case raises (su_harness_tests_new_file.md: 24.5).
   2. `save_inputs()` of `cuda` input tensors (a slice at a storage offset, and two views of one storage), then
      `read_inputs()`: each tensor is on the same `cuda` device, with the dtype, the sizes, the strides, the storage
      offset and the values of the run, and the two views share one storage (FD30.1). Also a `torch.Generator` on `cuda` at two places of the inputs, after a draw from this generator:
      after the read, both places hold one generator on the same device, and its next random numbers are those that the generator of the run gives from the saved state.
   3. `save_outputs()` of `cuda` output tensors, also a `torch.nn.Parameter`, then `read_outputs()`: each leaf is a
      plain CPU `torch.Tensor` with the dtype, the sizes and the values of the output (FD30.2). The test also reads the file with
      `torch.load(file, weights_only=False)` without `map_location` and checks that each tensor is on the CPU, because `read_outputs()` moves each tensor to the CPU and thus hides a `cuda` tensor in the file.
   4. The tests that the answer to Q50.1 adds.
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `/opt/brr/brr run --gpus 1 -- python -m pytest gpu/test_data_files.py` (harness_tests.md: 3.3), with the selection of E46.5.
   2. Checklist:
      1. each test has the reason why it needs a GPU;
      2. the CPU run of the tests of the harness does not collect or does not run these tests, as E46.5 defines;
      3. the tests ran on a GPU, and the report shows no skipped test;
      4. the tests write no file outside the temporary directory of pytest.
