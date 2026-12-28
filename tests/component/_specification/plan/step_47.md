# Step 47: Fake runner: fault injection

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `test`. Extend the fake runner of Step 22 with the control of the faults of E46.1 and with the
   content of E46.4 that Step 22 does not hold, so that the tests of Steps 48, 49, 59 and 79 can make each failure
   path on a selected rank and call, on CPU, without a model ([requirements_HL.md](../requirements_HL.md): HL20, HL140).
2. **Prerequisites.** Step 22 (the fake runner with the contract of the runner). Step 16 (`device.py`, whose
   synchronization the fake runner replaces). Step 30 (the best-case test of A on several ranks, which starts torchrun
   with the fake runner and the code of E23.6.2.3). Step 40 (the content of the fake runner for B). Step 01 (gate:
   E01.1, E01.2). Step 17 (gate: E17.8). Step 32 (gate: E32.7). Step 46 (gate: E46.1,
   E46.2, E46.4, E46.5).
3. **Target files.**
   1. `xDiT/tests/component/harness/testing/fake_runner.py` (mandated: [harness_tests.md](../harness_tests.md): 2.5.4; the same module as in Step 22).
   2. `<harness tests>/test_fake_runner_faults.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL20, HL140, HL160, [requirements_RL.md](../requirements_RL.md): RL65, [requirements_IA.md](../requirements_IA.md): IA80.
   2. Up-to-date specification: [instance_a_2_2.md](../instance_a_2_2.md): 2.2.6, [instance_a_2_8.md](../instance_a_2_8.md): 2.8, [instance_a_3_3.md](../instance_a_3_3.md): 3.3.4.2, [instance_a_4.md](../instance_a_4.md): 4.3, [instance_a_5_5.md](../instance_a_5_5.md): 5.5.5, [instance_a_5_6.md](../instance_a_5_6.md): 5.6, [instance_a_7_3.md](../instance_a_7_3.md): 7.3, [instance_a_8.md](../instance_a_8.md): 8.4; [component_paths_5.md](../component_paths_5.md): 5.5.6; the definitions that the location
      tables name for E46.1 and E46.4 (Step 46), E17.8 (Step 17) and E32.7 (Step 32).
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 5, 11, 15-16, 22.6;
      [su_processes.md](../../su_processes.md): 16.
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. The fake runner keeps the contract of the runner: `config`, `model`, `print_args()`, `preprocess_args()`,
      `initialize()`, `run()` and `cleanup()`; `config` has the fields of `xFuserArgs` that the support check reads;
      when `initialize()` returns, the default process group is initialized with `gloo`, and the runner sets no
      device (instance_a_2_2.md: 2.2.6.1). An enabled fault can break the part of this contract that it tests, for example
      a fault that lets `initialize()` return without an initialized process group (instance_a_4.md: 4.3).
   2. Without a setting of the control, the fake runner behaves as it does at the end of Step 40. Reason: the tests
      of Steps 30 and 40 use it for the best case.
   3. The step implements the channel, the addresses and the faults that the definition of E46.1 lists, and the content
      of E46.4. The components and the calls of Step 22 (harness_tests.md: 6) stay. The fake
      runner keeps what the weight cast of B needs to find its components (E32.7) and the content that Step 40 added for
      B. The step builds a fault only if a test of Step 48, 49, 59 or 79 uses it. If the definition of E46.1 lists
      a fault that no test of these steps uses, the agent tells the user before it writes that fault.
   4. The module of the fake runner factory replaces the synchronization of `device.py` when the control asks for a
      failure of RL65.2, RL65.3 or RL65.4 (the tests of [step_48.md](step_48.md): 8.3.2-8.3.3, 8.5.4 use them). It has
      the failure of RL65.1 only if the location of E46.2.1.5 asks for a test of RL65.1 in a rank process
      (step_48.md: 8.3.4); otherwise only the tests of Steps 25 and 27, which start no rank, test RL65.1. The
      replacement happens in the rank process, when the rank imports the module in phase=initialization, and it
      replaces the attribute of the module `device`, because `capture.py` and `replay.py` call the function through
      the module (su_harness_tests_new_file.md: 22.6;
      instance_a_2_8.md: 2.8.3). It replaces another function only if the definition of
      E46.1 permits it.
   5. A fault applies only at its address. A rank, a call or an instance that the control does not name runs
      without the fault.
   6. The fake runner makes no CUDA call (HL140; su_harness_tests_new_file.md: 16). It imports no vendor package. Reason: the fake runner also runs in B,
      and B blocks the vendor packages ([requirements_IB.md](../requirements_IB.md): IB10.4).
   7. The fault "code of the pipeline catches an exception that is not an `Exception`" leaves a call open, with
      ABOUT_TO_START as its last status (component_paths_5.md: 5.5.6;
      instance_a_8.md: 8.4.2). The test that uses it is the cleanup scenario of Step 59
      ([step_59.md](step_59.md): 6.7: the open call gets the call-level CRASHED or HANGED). The unit test of the rule is in
      Step 57.
   8. Not in this step: the tests that use the faults (Steps 48, 49, 59, 79).
7. **Estimated production code lines.** 0 (test code only; about 200 lines of the fake runner and 100 lines of
   tests).
8. **Required tests.**
   1. For each fault of E46.1: the fault acts at its address and not at another rank, call, phase or instance. A test
      runs at the lowest level that shows this: in one process where the fault needs no rank process, and with the code
      of E23.6.2.3 (Step 29) that runs torchrun with a time limit otherwise. The ranks get the master address, the
      master port and the environment of E17.8.
   2. Without a setting of the control, the tests of Steps 22, 30 and 40 pass without a change.
   3. The replacement of the synchronization of `device.py` works in a rank process in CPU mode: a rank with the
      fault of RL65.3 ends with the exit code 1. The test starts this rank directly, as the tests of Step 28 do. Reason: the exit code of torchrun does not show the exit code of a rank ([torchrun-rank-exit-code.md](../_facts/torchrun-rank-exit-code.md): fact 1).
   4. The control rejects a setting that it does not know with an error that names the setting. Reason: a test
      with a wrong setting would pass without its fault.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_fake_runner_faults.py`, with the packaging of Step 01, and
      the test file of Step 22.
   2. Checklist:
      1. the channel, the addresses and the faults are those of the location of E46.1; the content is that of the
         location of E46.4;
      2. the contract of instance_a_2_2.md: 2.2.6.1 holds without a fault, and with a fault except for the part that the fault breaks;
      3. the only replaced functions are those that E46.1 permits;
      4. no CUDA call; `gloo` only;
      5. no process stays alive after a test;
      6. each fault has a test that uses it in Step 48, 49, 59 or 79 (item: 6.3-6.4, 6.7).
