# Step 22: Minimal fake runner

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `test`. Build the fake runner for `XDITTEST_RUNNER_FACTORY` with the content of [harness_tests.md](../harness_tests.md): 6: a runner on CPU with `gloo` for the best case. Also build the helpers of harness_tests.md: 5.5 for the start of ranks. Step 47 adds the fault injection.
2. **Prerequisites.** Step 01 (gate: E01.1 for the import of the fake runner module in a rank, E01.2 for the
   location of the test helpers and for the marker of a test that starts a `gloo` rank), Step 16
   (`device.configure_mode()` in the smoke test), Step 17 (gate: Q22.1 and E17.8), Step 21.
3. **Target files.**
   1. `xDiT/tests/component/harness/testing/fake_runner.py` (mandated: harness_tests.md: 2.5.4). `XDITTEST_RUNNER_FACTORY=harness.testing.fake_runner:<factory>` names its factory.
   2. `xDiT/tests/component/harness/testing/rendezvous.py` (mandated: harness_tests.md: 5.5): `free_port()` and `single_rank_env()`.
   3. `xDiT/tests/component/harness/harness_tests/cpu/test_fake_runner.py` (suggested; harness_tests.md: 2.1.1), for the tests of item: 8.1.
   4. `xDiT/tests/component/harness/harness_tests/cpu/test_rendezvous.py` (suggested; harness_tests.md: 2.1.1), for the tests of item: 8.2.
4. **Authoritative references.**
   1. Requirements: [requirements_HL.md](../requirements_HL.md): HL20, HL140.
   2. Up-to-date specification: [instance_a_2_2.md](../instance_a_2_2.md): 2.2.5-2.2.6, [instance_a_2_8.md](../instance_a_2_8.md): 2.8, [instance_a_4.md](../instance_a_4.md): 4.3, [instance_a_5_1.md](../instance_a_5_1.md): 5.1.4, [instance_a_8.md](../instance_a_8.md): 8.2;
      [index.md](../index.md): 3.1.1; harness_tests.md: 5-6.
   3. [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 5, 11, 16.
   4. Facts: [torchrun-master-port-zero.md](../_facts/torchrun-master-port-zero.md).
   5. Gate locations: the table of Step 01 for E01.1 and E01.2.
   6. Design basis: none.
5. **Answers to single-step questions.**
   1. Q22.1: Option 2. `model` has the components of harness_tests.md: 6.1, and `run()` makes the calls of harness_tests.md: 6.2.
6. **Scope and key invariants.**
   1. The module has a factory that `XDITTEST_RUNNER_FACTORY=<module>:<qualified name>` names
      (instance_a_2_2.md: 2.2.6). The tests of the harness can build components themselves
      (HL20; su_harness_tests_new_file.md: 5).
   2. Contract (instance_a_2_2.md: 2.2.6.1): `factory(args)` gets the `dict` of the parsed
      flags and returns an object with the attributes `config` and `model` and the methods `print_args(args)`,
      `preprocess_args(args) -> dict`, `initialize(input_args)`, `run(input_args)` and `cleanup()`, with the
      meaning of the members of `xFuserModelRunner` with these names.
      1. The fake runner makes `config` with `xFuserArgs.from_runner_args(args)`, as instance_a_2_2.md: 2.2.6.1.1 permits.
         Thus the support check of Step 43 can read it without a change of the fake runner.
      2. `model` is the runner model object (index.md: 3.1.1): the component paths of the
         test cases start at it. Its components are those of harness_tests.md: 6.1.
      3. `initialize()` initializes the default process group of `torch.distributed` with the backend `gloo` and
         sets no device (instance_a_2_2.md: 2.2.6.1.3;
         su_harness_tests_new_file.md: 16). The rank number and the world size
         of the group are those that torchrun gives to the rank (instance_a_2_2.md: 2.2.5), so the check of instance_a_4.md: 4.3
         passes.
      4. `run(input_args)` makes the calls of harness_tests.md: 6.2 on each rank. The rank program ignores its return
         value (instance_a_5_1.md: 5.1.4).
      5. `cleanup()` releases what `initialize()` made, as `cleanup()` of `xFuserModelRunner` destroys the
         distributed state (instance_a_8.md: 8.2).
   3. The flags of a configuration with the fake runner are flags of the xDiT runner (instance_a_2_2.md: 2.2.6.1.4): the
      fake runner defines no flag of its own.
   4. The fake runner makes no CUDA call (instance_a_2_8.md: 2.8.2.4; HL140).
   5. Best case: with the same inputs and the same random-number states, a component gives bitwise the same
      outputs, and each rank makes the same calls in the same order. One block draws random numbers from the default CPU generator (harness_tests.md: 6.4). Thus a fidelity check of Step 27 can pass
      and the replay lists of Step 26 are equal.
   6. `rendezvous.py` has `free_port() -> int` and `single_rank_env() -> dict[str, str]` with the behavior of harness_tests.md: 5.2, 5.5. It imports no torch and no xfuser.
   7. Not in this step:
      1. the fault injection, the control of the faults (E46.1), the content of E46.4 beyond harness_tests.md: 6,
         and the replacement of the functions of `device.py` in the rank process
         (su_harness_tests_new_file.md: 22.6), which are in Step 47;
      2. what the fake runner holds for the weight cast and the replays of B (E32.7 of Step 32 and Q40.1 of Step
         36), which Step 40 adds;
      3. the runs with several ranks under torchrun (Step 30 has such runs).
7. **Estimated production code lines.** 0 (test code; about 150 lines of test support code).
8. **Required tests.**
   1. Smoke test in a child process with one rank, through the functions of Step 21. The child process gets the environment of the test with the variables of `single_rank_env()` (harness_tests.md: 5.2). The test calls
      `load_factory("<fake runner module>:<factory>")`,
      `parse_flags()`, `build_runner()` and `load_model()`. It checks: the attributes and the methods of item: 6.2; after `load_model()`, `torch.distributed.is_initialized()` is true, `get_backend()` is `"gloo"`,
      `get_rank()` is 0 and `get_world_size()` is 1; `device.configure_mode()` returns `True`;
      `runner.run(input_args)` makes the calls of harness_tests.md: 6.2 in this order; `pipe` and `second_pipe` hold the same `transformer` object; two calls of a component with the same inputs and
      the same random-number states give bitwise equal outputs; a call of the block that draws random numbers changes the state of the default CPU generator, and the same call with another selected state gives other outputs; `cleanup()` returns; at the end,
      `torch.cuda.is_initialized()` is false and `sys.modules` has no `xfuser.runner`.
   2. `free_port()`: the returned port is in the range of harness_tests.md: 5.5.1, and a socket can bind it. When the first two binds fail, it returns the port of the third attempt; when three binds fail, it raises (test doubles make the failures). `single_rank_env()`: the variables and the values of harness_tests.md: 5.2.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest cpu/test_fake_runner.py cpu/test_rendezvous.py`, started in `xDiT/tests/component/harness/harness_tests/` (harness_tests.md: 3.3.1).
   2. Checklist:
      1. the fake runner meets each item of instance_a_2_2.md: 2.2.6.1;
      2. `gloo` only, and no CUDA call;
      3. no fault injection and no flag of its own;
      4. the rank processes can import the module by the name that `XDITTEST_RUNNER_FACTORY` gives, with the
         mechanism of the location of E01.1;
      5. the smoke test sets each variable of harness_tests.md: 5.2 explicitly;
      6. the components and the calls are those of harness_tests.md: 6.
