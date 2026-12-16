# Step 04: Spike B on Wan2.2

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `spike`. This spike validates on the real model that the reference instance of IB10 can
   exist for the configuration: xDiT builds and runs with the vendor packages blocked (IB10.4), with the default
   attention backends (IB80) and with fp32 weights (IB10.1, IB20), that B computes in fp32, which the dtype audit
   of IB30 checks, and that the dump of A can be replayed in it. It gives facts to the gate steps 23, 32, 42 and
   46, and to Step 45.
2. **Prerequisites.** Step 01: E01.4 is defined, and Q04.1-Q04.7 are answered. Step 03: its facts are recorded,
   and its dumps exist.
3. **What runs.**
   1. The script of Step 03, `harness/_temp/spike_wan22.py`, extended.
   2. The configuration of Step 03.3.2, with these changes: the vendor packages are blocked, the attention
      backends are the defaults of B ([test_definition.md](../test_definition.md), sections 4.2 and 4.3), the
      weights are fp32, and the dtype audit of IB30 is active around the run and the replays.
   3. The script builds and runs xDiT in this form. It reads the dumps of A that Step 03 wrote into
      `harness/_temp/data/spike/rank<r>/`, replays each dumped call, and compares the results of B with the
      outputs of A in the dumps. B writes no dumps ([harness_tests.md](../harness_tests.md), section 4.4.1). The
      answers of item 8 fix the details.
4. **Permission and command rules.** The rules of Step 03.4 apply, with the limit of Q04.6 (`40m` in place of
   `20m`).
5. **Questions to answer.** The spike is complete when it answers each question. A negative answer is also a
   result.
   1. Does B build and run? If it does not: which import, which check or which call fails?
   2. How much memory does each rank need? The memory that the fp32 weights need on each rank is not measured: an
      estimate of about 112 GB for the fp32 transformer weights of each rank is not verified.
   3. What do the casts give: the dtypes of the weights after the load and after the cast (IB20), the modules with
      weights that `runner.model.pipe.components` does not reach, and the result of the cast of the inputs of A
      (IB18)?
   4. Does the replay of the dump of A run in B, and what does it give?
   5. Do the run and the replays of B compute in fp32 (IB30)? Which operations get floating tensors less precise
      than fp32, and which operations are not in the `aten` namespace? The audit sees only the operations that go
      through the PyTorch dispatcher; a kernel that bypasses the dispatcher, for example a Triton kernel launched
      from Python, stays unseen. Under `torch.inference_mode()`, in which B runs, the audit sees a composite
      operation, for example `aten::linear`, as one operation, and not the operations inside it
      ([known_limitations.md](../known_limitations.md), section "The dtype audit of B is partial and never fails a
      case").
6. **What to record and where.**
   1. Record the answers of item 5 as Step 03.6 says, with the answers to Q04.1-Q04.7 that the run used.
   2. These gate steps use the facts: Step 23 uses the load dtype and the cast of the weights (IB20) for E23.1.
      Step 32 uses the blocked packages for E32.2, the settings of B for E32.1, and the places of the weights for
      E32.7. Step 42 uses the result of the build and the run of B with the vendor packages blocked. Step 46 uses
      the facts for Q51.1. Step 45 also uses the results of the audit for IB30.
   3. The memory of the ranks and the result of the build and the run are also evidence for M2 (Step 41).
   4. When the step is complete, delete `harness/_temp/data/spike/` ([harness_tests.md](../harness_tests.md),
      section 4.5). After a failed run, keep the dumps.
7. **What to do on failure.** The rules of Step 03.7 apply. If B cannot build or run without a change of
   xDiT, stop and ask the user (HL90; [plan.md](../plan.md), section 3.5.4).
8. **Answers to single-step questions.**
   1. Q04.1: in B mode only, before the first `import torch`, the script sets `sys.modules[name] = None` for each
      blocked package, so that its import raises `ImportError`. Blocked: `aiter`, `flash_attn`,
      `flash_attn_interface`, `flex_block_attn`, `sageattention`, `sol_attn`, `transformer_engine`,
      `spas_sage_attn`, `flashinfer` and `flydsl`. Not blocked: `triton`, `yunchang` and `torch_npu`. Risk:
      `torch/__init__.py` raises `RuntimeError` at lines 3030-3034 if a blocked package registers a
      `torch.backends` entry point; locally, none does.
   2. Q04.2: the settings of A, with `attention_backend: sdpa_efficient` and without `cross_attention_backend`.
      The script sets the matrix precision of IB10.1 before the build.
   3. Q04.3: the runner loads the weights in bf16. After `initialize()`, the script casts each floating parameter
      and buffer with a type less precise than fp32 (IB18) with `t.data = t.data.to(torch.float32)`, under
      `torch.inference_mode(t.is_inference())`, because a cast of an inference tensor outside inference mode
      breaks each later forward ([_facts/inference-param-cast-outside.md](../_facts/inference-param-cast-outside.md)).
      It casts each tensor once. The cast covers:
      1. each `nn.Module` in `runner.model.pipe.components`;
      2. each `nn.Module` that a walk of the attributes (`vars()`) of `runner.model`, two levels deep, finds and
         that item 8.3.1 does not reach, as `_set_eval_mode()` of the xDiT runner walks them
         ([base_model.py:608-640](../../../../xfuser/model_executor/models/runner_models/base_model.py#L608-L640)).

      For each module, the script records the counts of the dtypes and of the inference tensors after the load and
      after the cast, and it records the modules of item 8.3.2 separately. It also records the tensors that are
      plain attributes and not parameters or buffers.
   4. Q04.4: on each rank, the device values `max_memory_allocated()`, `max_memory_reserved()` and `mem_get_info()`
      at 4 points: after `initialize()`, after the cast, after the run, and after the replays. The script resets
      the peaks after each point. At the end, it records the host value `ru_maxrss`.
   5. Q04.5: the inputs of A get a plain `.to(torch.float32)` (IB18). The script records the layouts of the
      inputs. Each replay uses the random-number states of A. For each call and rank, the script records the
      maximum absolute deviation in float64, the relative L2 deviation and the cosine similarity between the
      result of B and the output of A. B reads the dumps of A and writes none.
   6. Q04.6: 40 minutes (user decision).
   7. Q04.7: a `TorchDispatchMode` audit is active only around `runner.run()` and around each replay call, not
      around the reads of the dumps, the casts, the comparisons and the collectives of the script
      ([_facts/dispatch-mode-harness-ops.md](../_facts/dispatch-mode-harness-ops.md)). An operation is imprecise
      if a floating tensor of its inputs or outputs has a type less precise than fp32 (IB18). For the run and for
      each replay, the audit records the count of all operations that it saw, each imprecise operation with its
      dtypes and its count, and each operation outside the `aten` namespace with its count. A finding does not
      stop the run: the script records it, prints a summary, and the spike reports it (item 5).
