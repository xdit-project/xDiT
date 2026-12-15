# Step 03: Spike A on Wan2.2

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `spike`. The harness rests on risky assumptions, and version 1 must validate them first
   ([index.md](../index.md), section 2.1.1). This spike validates on the real model, before harness code depends
   on them, that the calls of the real objects can be intercepted, that their inputs and outputs can be saved and
   read with `torch.save()` and `torch.load()` (FD30), and that a replay in the same process gives a result that
   can be compared. It gives facts to the gate steps 17, 23 and 46.
2. **Prerequisites.** Step 01: E01.4 is defined, and Q03.1-Q03.6 are answered. This step needs no harness code.
3. **What runs.**
   1. One throwaway script, `harness/_temp/spike_wan22.py` ([harness_tests.md](../harness_tests.md), section
      4.1). No harness code is required.
   2. The configuration `wan2_2.default.gfx950` as [test_definition.md](../test_definition.md), section 2.1,
      defines it: the YAML file, the entry, and the override `num_inference_steps: 5`
      ([index.md](../index.md), section 2.2.3). The entry sets `ulysses_degree: 8`
      ([wan2_2.yaml:23-39](../../../../../.ci/benchmark_configs/wan2_2.yaml#L23-L39)). The run uses 8 GPUs.
   3. The script hooks a few component calls of this configuration, dumps the inputs and the outputs of these
      calls with `torch.save()`, reads them back, replays the calls in the same process, and compares the
      outputs. The answers of item 8 fix the details.
4. **Permission and command rules.**
   1. Ask the user for permission before each run ([plan.md](../plan.md), section 3.5.1). The command (Q03.3,
      Q03.4), started in `xDiT/tests/component/`:

      ```bash
      /opt/brr/brr run --gpus 8 -- env HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 timeout --kill-after=60s 20m \
          torchrun --standalone --nproc_per_node=8 harness/_temp/spike_wan22.py
      ```

      The script imports no harness code, so it needs no `PYTHONPATH`.
   2. The plain `timeout` is necessary, because no launcher enforces a deadline ([plan.md](../plan.md), section
      3.5.2). It is inside the `brr` command, so that the wait for the GPUs does not count.
   3. The script writes its dumps into `harness/_temp/data/spike/rank<r>/`, one directory for each rank `<r>`
      ([harness_tests.md](../harness_tests.md), section 4.4.1).
   4. The spike does not change the xDiT source code. If it needs such a change, stop and ask the user (HL90;
      [plan.md](../plan.md), section 3.5.4).
5. **Questions to answer.** The spike is complete when it answers each question for each hooked call on each rank
   that Q03.1 names. A negative answer is also a result.
   1. Does the interception work on the real objects? For each hooked element: which rule and which mechanism of
      [component_paths.md](../component_paths.md), section 3.2, applies, and does it agree with section 5.6.3?
      Does the interception see each call? [test_definition.md](../test_definition.md), section 3.3.4, expects 4
      calls of `pipe.transformer` and 6 calls of `pipe.transformer_2`.
   2. Which Python types do the inputs and the outputs have? For the arguments and for the return value of each
      hooked call: the type of each container and of each leaf; for a tensor, also its class, dtype, device and
      layout.
   3. Do `torch.save()` and `torch.load()` save and restore this data?
   4. What does the replay give: the same outputs or other outputs, on each rank?
6. **What to record and where.**
   1. Record the answers of item 5 in the facts database [_facts/](../_facts/), as its `_rules.md` says: a fact
      file, and its section in [_facts/index.md](../_facts/index.md) ([plan.md](../plan.md), section 3.5.3). The
      fact file also gives the command, the xDiT commit, the versions of torch and diffusers, and the answers to
      Q03.1-Q03.6 that the run used.
   2. The edit of the facts database goes through the modification gate of the user.
   3. These gate steps use the facts: Step 17 uses the types of the leaves and of the containers of the inputs
      and the outputs for E17.3 and E17.4. Step 23 uses the result of the interception and of the replays for the
      questions of Step 31. Step 46 uses the facts for Q51.1.
   4. The dumps stay in `harness/_temp/data/spike/`, because Step 04 replays them
      ([harness_tests.md](../harness_tests.md), section 4.5).
7. **What to do on failure.**
   1. A run that ends with an error, or that the `timeout` stops, is a result. Record what failed, with the
      message and the place, as item 6 says, report it to the user, and stop. The user decides how to continue.
   2. Do not change xDiT, the configuration, or the questions of item 5 to make the spike pass.
   3. If a failure shows that a requirement or a specification statement cannot hold, report this to the user
      with the evidence. A change of a requirement or of a decision is the decision of the user only
      ([plan.md](../plan.md), section 3.4.2).
   4. After each run, also after a failed run or a run that `timeout` stopped, check that no process of the run is
      left, for example with `pgrep -f spike_wan22.py`. Report each leftover process to the user.
8. **Answers to single-step questions.**
   1. Q03.1: the spike hooks `pipe.transformer`, `pipe.transformer.blocks[0]`, `pipe.transformer.blocks[0].attn1`,
      `pipe.transformer.blocks[0].attn2`, `pipe.transformer.blocks[-1]`, `pipe.transformer_2`,
      `pipe.transformer_2.blocks[0]`, `pipe.transformer_2.blocks[0].attn1`, `pipe.transformer_2.blocks[0].attn2`,
      `pipe.transformer_2.blocks[-1]` and `pipe.vae.decode` (user decision). All 8 ranks hook, dump, read back and
      replay these calls, in the same order.
   2. Q03.2: yes. The forced settings of TD90 apply ([test_definition.md](../test_definition.md), section 3.2.2).
   3. Q03.3: the command of item 4.1 starts the ranks with torchrun. Each rank:
      1. calls `setup_logging()` of the xDiT runner;
      2. builds its flags inline, without harness code: the entry, the override `num_inference_steps: 5`, the
         forced settings of TD90, and the flag rules of CI ([test_definition.md](../test_definition.md), section
         3.1.6);
      3. parses the flags with the parser of the xDiT runner ([test_definition.md](../test_definition.md),
         section 3.1.7) and builds the runner with `xFuserModelRunner(vars(ns))`;
      4. calls `print_args()`, `preprocess_args()` and `initialize()` of the runner;
      5. installs the hooks: a forward pre-hook and a forward hook on each module, and a `functools.wraps` wrapper
         for `pipe.vae.decode`;
      6. calls `run()` once under `torch.inference_mode()`, without `save()`;
      7. waits at a barrier, then runs the replays with the hooks inactive;
      8. calls `cleanup()`.
   4. Q03.4: 20 minutes (user decision).
   5. Q03.5: the bitwise comparison of RL100.6, and, for each tensor that differs, its maximum absolute deviation in
      float64. Before each replay, the spike sets the CPU and CUDA random-number states that the pre-hook saved,
      and after the replay it puts back the states that were active before. It synchronizes the device and waits at
      a barrier before and after each replay. It restores no other state.
   6. Q03.6: the hooks catch each `Exception` of their own work. The spike records the types of all inputs. It does
      not save a call whose inputs contain an `nn.Module`. If a save or a load fails, it records "not dumped" or
      "not replayed" with the path, the type and the text of the exception, and continues.
