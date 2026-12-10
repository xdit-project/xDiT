# Phase 06: Instance B profile and extension points

Master index: [plan.md](../plan.md). [instance_b.md](../instance_b.md) is outdated; implement from
[requirements.md](../requirements.md) (IB10–IB80, RL80–RL120, FD30.1), [instance_a.md](../instance_a.md) sections
2.3, 2.4, 6.4, 7.5, and [spec_update.md](../../spec_update.md) (`instance_b.md`). Resolve all listed open questions
with the user before coding each affected step.

## Step 24: Layer-3 B settings and `InstanceB` setup / IB80 checks

1. **Goal.** Extend the settings module (Step 06) with the layer-3 B xDiT settings builder (`expected_flags` and
   `expected_fields` for B) and start `harness/instance_b.py` with `InstanceB.__init__()`, `process_setup()`,
   `pre_build_support_reasons()`, and `support_reasons()`.
2. **Prerequisites.** Steps 05, 06, 11, 17, 19.
3. **Target files.**
   1. `xDiT/tests/component/harness/settings.py` (suggested, extending Step 06).
   2. `xDiT/tests/component/harness/instance_b.py` (mandated by [instance_a.md](../instance_a.md) section 2.3).
   3. `xDiT/tests/component/harness_tests/test_instance_b_setup.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IB10, IB15, IB70, IB80, RL40).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 3.2.3–3.2.4, 4;
      [instance_a.md](../instance_a.md) sections 2.2.3–2.2.4, 2.3.3, 2.4, 3.4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 1, 2, 9, 11, 13.1–13.2, 15, 16);
      [bugs.md](../../bugs.md) (5).
5. **Open questions to ask the user before coding.**
   1. Complete list of layer-3 settings of B (which keys are set vs removed, including `gemm_quantization`,
      `gemm_config`, advanced precision-target settings from [bugs.md](../../bugs.md) 5, `use_fp8_gemms`/
      `use_fp4_gemms`/`use_int8_gemms`/`use_fp8_text_encoder`, `use_fp8_comms`, `cache_method`/`use_teacache`/
      `use_fbcache`, backend-specific attention options, `attention_a2a*`, `ulysses_a2a`/`ulysses_sdma_*`,
      `attention_backend`, `cross_attention_backend`) and their argparse `dest` names for `expected_fields`
      ([spec_update.md](../../spec_update.md) `instance_b.md`: 9, 11).
   2. Exact schema and validation rules for `RankInput.reference` inside `InstanceB.__init__()` (at least `"dtype"`;
      whether any additional keys are carried; [spec_update.md](../../spec_update.md) `instance_b.md`: 11).
   3. Confirm the blocked vendor package list (initial hint in [instance_b.md](../instance_b.md) section 2.1:
      `aiter`, `flash_attn`, `flash_attn_interface`, `sageattention`, `spas_sage_attn`, `flashinfer`, `flydsl`,
      `transformer_engine`, never blocking `yunchang`) and whether anything should be done for
      `linear_branch.py` temporarily setting `allow_tf32 = True` ([spec_update.md](../../spec_update.md)
      `instance_b.md`: 15).
6. **Scope and key invariants.**
   1. Layer-3 settings builder applies B's overrides on top of layer 2, sets `attention_backend =
      reference.self_attention_backend`, sets `cross_attention_backend = reference.cross_attention_backend` when
      provided or removes `cross_attention_backend` when `None` (IB80), and produces B's `expected_flags` and
      `expected_fields` ([test_definition.md](../test_definition.md) section 3.2).
   2. `harness/instance_b.py` imports **no** `torch` and **no** `xfuser` at module level
      ([instance_a.md](../instance_a.md) section 2.3.3).
   3. `process_setup()`: blocks vendor packages via `sys.modules[name] = None` **before** importing `torch`, then
      imports `torch` and, when the reference dtype is `float32`, sets `torch.backends.cuda.matmul.allow_tf32 = False`,
      `torch.backends.cudnn.allow_tf32 = False`, and `torch.set_float32_matmul_precision("highest")` (IB10.1, IB10.4).
   4. `pre_build_support_reasons(actual, pre_facts)` and `support_reasons(config, facts)`: read `SupportFacts` and
      report IB80 reasons whenever a selected attention backend declares a fallback or requires a blocked vendor
      package (RL40).
7. **Estimated production code lines.** ~140.
8. **Required tests.**
   1. Layer-3 settings builder: verifies every confirmed setting set/removed, `cross_attention_backend` removed when
      `None` and set when provided, `expected_flags` and `expected_fields` match.
   2. `InstanceB.__init__()` validation on valid and invalid `RankInput.reference`.
   3. Subprocess tests of `process_setup()`: `import harness.instance_b` loads no `torch`/`xfuser`; after
      `process_setup()`, importing any blocked vendor package raises `ImportError`, `yunchang` is not blocked, and
      fp32 matmul flags are set for `"float32"` (and not forced when reference dtype is `"bfloat16"`/`"float16"`).
   4. `pre_build_support_reasons()` and `support_reasons()` against `SupportFacts` with fallback backend, blocked
      vendor backend, and clean `sdpa_efficient`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_instance_b_setup.py`.
   2. Checklist: all three open questions confirmed with user; vendor packages blocked strictly before `import torch`;
      zero module-level `torch`/`xfuser`/`pytest` imports.

## Step 25: `InstanceB` weight cast (IB20) and `TorchDispatchMode` audit (IB30)

1. **Goal.** Implement `after_load()`, `model_execution_context()`, and `pause_audit()` on `InstanceB` in
   `harness/instance_b.py`.
2. **Prerequisites.** Step 24.
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated).
   2. `xDiT/tests/component/harness_tests/test_instance_b_cast_audit.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IB18, IB20, IB30).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.4, 4, 5.1.4, 5.2, 7.2.4;
      [dispatch-mode-harness-ops.md](../_facts/dispatch-mode-harness-ops.md).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 5, 6, 13.3–13.4, 14, 17).
5. **Open questions to ask the user before coding.**
   1. Load dtype (IB20): confirm whether xDiT's default load dtypes suffice for version 1 or whether `instance_a.md`
      needs an additional extension point during `phase=loading` to control load dtype when A uses a dtype more
      precise than bf16 ([spec_update.md](../../spec_update.md) `instance_b.md`: 5, 14).
   2. Exact warning output format and custom-op rule for the IB30 `TorchDispatchMode` audit (for example: printing to
      stdout/stderr or `warnings.warn`, deduplication/rate-limiting if any, and which namespaces count as custom calls;
      [spec_update.md](../../spec_update.md) `instance_b.md`: 6, 13.4, 17).
   3. Confirm the mantissa-bit ordering used for IB18 across floating-point dtypes (for example `torch.finfo(d).nmant`
      or explicit precision table, noting `bfloat16` has 7 mantissa bits and `float16` has 10 mantissa bits).
6. **Scope and key invariants.**
   1. Mantissa rule helper (IB18): cast floating-point tensors whose mantissa precision is strictly lower than the
      reference dtype; never cast boolean, integer, or higher/equal-precision floating-point tensors. Reuse this helper
      in Step 27.
   2. `after_load(runner)`: walks all components/modules on `runner.model` and casts floating-point parameters and
      buffers in place according to IB18/IB20, working inside `torch.inference_mode()`.
   3. `model_execution_context()` activates a `TorchDispatchMode` subclass that checks returned tensors for
      lower-precision floating-point dtypes (IB18) and non-`aten` custom ops (IB30), printing warnings without failing.
   4. `pause_audit()` is a re-entrant context manager (depth counter) suspending audit warnings while harness capture
      code runs inside `runner.run()` ([instance_a.md](../instance_a.md) section 2.4).
7. **Estimated production code lines.** ~125.
8. **Required tests.**
   1. Mantissa rule helper across `float32`, `float64`, `float16`, `bfloat16`, `int64`, `bool` for each reference dtype
      (`float32`, `bfloat16`, `float16`).
   2. `after_load()` inside `torch.inference_mode()`: casts bf16 parameters and buffers to fp32, preserves fp64/fp32
      and int/bool buffers, converts all components on `runner.model`.
   3. `model_execution_context()` + `pause_audit()`: warns on low-precision op output and custom non-`aten` op, stays
      silent on reference/higher-precision `aten` ops, stays silent inside nested `pause_audit()` calls, and resumes
      warning after exiting the outermost `pause_audit()`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_instance_b_cast_audit.py`.
   2. Checklist: all three open questions confirmed with user; `pause_audit()` is re-entrant; `after_load()` works
      under `torch.inference_mode()`; still no module-level `torch`/`xfuser` imports.

## Step 26: `InstanceB` RL80 and RL120 hooks

1. **Goal.** Implement `after_run_shared()`, `lists_of_a()`, and `dumped_call_settled()` on `InstanceB` in
   `harness/instance_b.py`.
2. **Prerequisites.** Steps 01, 04, 12, 24.
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated).
   2. `xDiT/tests/component/harness_tests/test_instance_b_after_run.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL80, RL120, HLS17 rows 26–27).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.4, 6.4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 12, 13.5–13.7).
5. **Open questions to ask the user before coding.**
   1. Confirm failure behavior of `dumped_call_settled(call_id, paths)` if deleting a file fails (for example `OSError`
      or `FileNotFoundError`: raise and end the rank per [instance_a.md](../instance_a.md) section 2.4.2 vs warn/ignore
      since TD150 cleans up after B; [spec_update.md](../../spec_update.md) `instance_b.md`: 13.5).
6. **Scope and key invariants.**
   1. `after_run_shared(rank)` reads `<config_dir>/<rank_log_name("A", rank)>` once via the shared rank-log reader
      (Step 12), filters `status == "DUMPED"` validating `str` `"call"` and `"case"` and unique `call_id` into
      `local_state = [(call_id, case_id), ...]` in file order, collects `status == "CASE_CALLS_MISMATCH"` call IDs, and
      returns `((dumped_call_ids, mismatched_call_ids), local_state)` ([instance_a.md](../instance_a.md) section 6.4.1).
   2. `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases)` delegates to
      `calls_of_a()` and `calls_not_found()` of `harness/replay_lists.py` and returns `ListsOfA(calls, not_appropriate,
      not_found)` ([instance_a.md](../instance_a.md) section 6.4.2).
   3. `dumped_call_settled(call_id, paths)` deletes the files in `paths` (RL120) with the user-confirmed error policy.
7. **Estimated production code lines.** ~75.
8. **Required tests.**
   1. `after_run_shared()` on rank logs of A with `DUMPED`, `CASE_CALLS_MISMATCH`, launcher-terminated truncated line,
      duplicate `call_id` (raises), and missing file (raises).
   2. `lists_of_a()` combining gathered rank logs of A with `final_replay_list`, `recorded_calls`, and
      `case_level_cases`.
   3. `dumped_call_settled()` deleting existing files and exercising the confirmed error behavior.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_instance_b_after_run.py`.
   2. Checklist: matches [instance_a.md](../instance_a.md) section 6.4; single read of rank `rank`'s A log; no
      module-level `torch`/`xfuser` imports.

## Step 27: `InstanceB.cast_inputs_of_a()` layout-preserving cast

1. **Goal.** Implement `cast_inputs_of_a(args, kwargs)` on `InstanceB` in `harness/instance_b.py` preserving sizes,
   strides, storage offsets, and storage sharing counted in elements (FD30.1) and preserving uncast tensor object
   identity for `alignment_warnings()` ([instance_a.md](../instance_a.md) sections 2.4 and 7.5).
2. **Prerequisites.** Steps 14, 24.
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_b.py` (mandated).
   2. `xDiT/tests/component/harness_tests/test_instance_b_cast_inputs.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IB18, RL100 step 2, FD30.1, FD30.4).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.4, 5.3.5.3, 7.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 13.8, 19; `harness_tests.md`: 21.5).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Never mutate `args`, `kwargs`, or any container/tensor inside them.
   2. Walk `args` and `kwargs` using the closed FD30.3 container set (Step 14) with a memo keyed by `id()` so repeated
      objects remain one object in the result (FD30.1).
   3. For every tensor whose dtype the IB18 mantissa rule casts: cast each distinct underlying storage (`storage._cdata`)
      once (1-D view of `nbytes // element_size` elements -> `.to(reference_dtype)`), rebuild each view with
      `torch.empty(0, dtype=reference_dtype, device=t.device).set_(cast_storage, t.storage_offset(), t.size(),
      t.stride())`, restore `t.is_conj()` via `.conj()`, and restore `torch.nn.Parameter(new,
      requires_grad=t.requires_grad)` when `type(t) is torch.nn.Parameter` ([spec_update.md](../../spec_update.md)
      `instance_b.md`: 19.2 and 19.6).
   4. Keep every tensor that is **not** cast as the exact same object (`is`) so `alignment_warnings()` identifies cast
      tensors solely by object identity ([instance_a.md](../instance_a.md) section 7.5).
   5. Works inside `torch.inference_mode()`.
7. **Estimated production code lines.** ~135.
8. **Required tests.**
   1. Layouts of [spec_update.md](../../spec_update.md) (`harness_tests.md`: 21.1 and 21.5) inside
      `torch.inference_mode()`: slice at nonzero storage offset, transposed view, stride-0 expanded view, two views
      sharing one storage (still share one cast storage), `conj` view, `nn.Parameter` with `requires_grad`, repeated
      object identity across containers.
   2. Uncast tensors (fp32/fp64/int/bool when reference is fp32) remain the exact same objects (`is`), original `args`
      and `kwargs` are completely unmutated, and `alignment_warnings(read, cast_args, cast_kwargs)` skips cast tensors
      while still checking uncast tensors.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_instance_b_cast_inputs.py`.
   2. Checklist: matches [instance_a.md](../instance_a.md) sections 2.4 and 7.5 and
      [spec_update.md](../../spec_update.md) (`instance_b.md`: 19); zero mutation of input containers; `set_()` preserves
      element-counted offset/strides/sharing.
