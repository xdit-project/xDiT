# Step 81: Test module `test_c_wan22_i2v.py` and the collect-only check

Plan rules: [plan.md](../plan.md). Stage overview: [stage_8_wan22_and_closure.md](stage_8_wan22_and_closure.md).

1. **Type and goal.** `code`. The step adds the test module of the two configurations of
   [index.md](../index.md) section 2.2.3, and it checks the collection of the module.
2. **Prerequisites.** Steps 63 and 64 (`harness.configuration`, `harness.Tolerance`, `harness.Deadlines`,
   `harness.Reference`), Step 74 (plugin) and Step 77 (`test_c` and the fixtures). Gates: Step 62 (E62.4) and Step 80
   (Q81.1).
3. **Target files.**
   1. `xDiT/tests/component/test_c_wan22_i2v.py`. The directory and the pattern `test_c_<model>.py` are mandated
      ([test_definition.md](../test_definition.md) section 1.2); the part `wan22_i2v` is suggested.
4. **Authoritative references.**
   1. Requirements: UC3 ([requirements_UC.md](../requirements_UC.md)), UC4, TD10 ([requirements_TD.md](../requirements_TD.md)), TD20, TD30, TD60, TD90, PI50 ([requirements_PI.md](../requirements_PI.md)), PI60.1.
   2. Up-to-date specification: [index.md](../index.md) section 2.2.3; [test_definition.md](../test_definition.md)
      sections 1.2, 1.5, 1.8, 2.1, 2.2 and 3.3.
   3. Entities: E62.4 (Step 62). The module is collected with the plugin that Step 74 loads as E62.4 defines; the
      module itself has no code for the load.
5. **Answers to single-step questions.**
   1. Q81.1: not answered (asked in Step 80).
6. **Scope and key invariants.**
   1. The module is the example of [test_definition.md](../test_definition.md) section 2.1, which "defines the
      configurations of index.md, section 2.2.3":
      1. the classes `TestWan22Default` with the entry `wan2_2.default.gfx950` and `TestWan22QuantGemmQuantAttn`
         with the entry `wan2_2.quantgemm_quantattn.gfx950`;
      2. `yaml_path` is the CI file of the development machine, `/app/.ci/benchmark_configs/wan2_2.yaml`
         ([test_definition.md](../test_definition.md) section 2.2.1);
      3. `overrides={"args": {"num_inference_steps": 5}}` in both configurations
         ([index.md](../index.md) section 2.2.3; [test_definition.md](../test_definition.md) section 3.3);
      4. the components and their output names: `pipe.transformer` with `[0]`, `pipe.transformer.blocks[0]` with
         `""`, `pipe.transformer_2:5` with `[0]`, and `pipe.vae.decode` with `[0]`
         ([test_definition.md](../test_definition.md) sections 2.1.2, 2.1.3 and 5.2.4);
      5. the two configurations share their values through plain Python values
         ([test_definition.md](../test_definition.md) section 1.6).
   2. The tolerances, the fidelity check override flags, the deadlines and the parameters of B follow the answer of
      Q81.1. Step 83 sets the final values with the user.
   3. The module imports only `harness` and the standard library. The collection builds no model, imports no xDiT
      runtime and starts no GPU work ([test_definition.md](../test_definition.md) section 1.8).
   4. The collection gives 8 cases, with the node IDs `<module path>::<class name>::test_c[<configuration
      name>/<component path>]` ([test_definition.md](../test_definition.md) section 1.5; PI50). The four component
      paths have only characters that PI50.1 keeps unchanged.
   5. **Limits of the step.** The step starts no instance. The collect-only check is a command of item 9 and not a
      test file of the harness, because it needs the CI file of the development machine.
7. **Estimated production code lines.** About 40 lines of the test module; no harness code.
8. **Required tests.** The collect-only check of item 9.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest --collect-only -q xDiT/tests/component/test_c_wan22_i2v.py`, started as the
      packaging of Step 01 defines. Expected: exit code 0 and exactly these 8 test case IDs, 4 in each class:
      `wan2_2.default.gfx950/<path>` and `wan2_2.quantgemm_quantattn.gfx950/<path>` for the paths of item 6.1.4.
   2. Command: the same collection through `pytest.main()` in one fresh interpreter, followed by a check that
      `sys.modules` has no `torch` and no `xfuser` module and none of their submodules. The check holds for the
      imports that this collection causes.
   3. Checklist: the entries, the override, the class names, the component paths and the output names are those of
      [test_definition.md](../test_definition.md) section 2.1; the values of Q81.1 are those of its answer; the
      module has no import of torch or xfuser.
