# Phase 05: Shared rank program and Instance A

Master index: [plan.md](../plan.md). This phase implements the complete rank program shared by A and B
([instance_a.md](../instance_a.md)). Only Steps 17–18 have open questions from the outdated
[unsupported.md](../unsupported.md); Steps 19–23 are fully specified by [instance_a.md](../instance_a.md).

## Step 17: Pure pre-build and post-build support checks

1. **Goal.** Implement `harness/support.py` with `SupportFacts`, `pre_build_unsupported_reasons()`, and
   `unsupported_reasons()` as pure functions with zero external dependencies.
2. **Prerequisites.** None.
3. **Target files.**
   1. `xDiT/tests/component/harness/support.py` (mandated by [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness_tests/test_support.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL40, TD90, TD200, HL100).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 3.2.4;
      [instance_a.md](../instance_a.md) sections 2.3 and 3.4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`unsupported.md`: 1, 2, 6–11; `harness_tests.md`: 17, 19).
5. **Open questions to ask the user before coding.**
   1. Exact field names/types of `SupportFacts` and exact mapping of every `actual`/`runner.config` attribute to the
      unsupported conditions listed in [instance_a.md](../instance_a.md) section 3.4.1–3.4.2 and
      [spec_update.md](../../spec_update.md) (`unsupported.md`: 1, 7–10): `profile`, `cache_method`/`use_teacache`/
      `use_fbcache`, `use_hybrid_attn_schedule`, `use_hybrid_gemm_schedule`, `solattn_beta_schedule`,
      `use_sparseattn_head_balance`/`use_spargeattn_head_balance`, `enable_group_cpu_offload`/
      `enable_sequential_cpu_offload`, `pipefusion_parallel_degree > 1`, `fully_shard_degree > 1`, and
      `Sparsity.VSA`/`Sparsity.H3`.
6. **Scope and key invariants.**
   1. `SupportFacts` is a frozen dataclass storing backend metadata (for self and optional cross attention: resolved
      backend name, declared `Sparsity` name or `None`, whether `Spec` declares a fallback, and required vendor package
      names) without importing `xfuser` or `torch`.
   2. `pre_build_unsupported_reasons(actual, pre_facts, expected, expected_fields)` checks expected settings
      (`actual[f] == expected[f]` with missing-field detection) and every explicit pre-build unsupported condition,
      returning all reasons (not stopping at the first).
   3. `unsupported_reasons(config, facts)` checks all post-build unsupported conditions on `runner.config` and `facts`,
      returning all reasons.
   4. Zero dependencies: no `torch`, `xfuser`, rank log, or `pytest`.
7. **Estimated production code lines.** ~130.
8. **Required tests.**
   1. Expected-settings comparison: matching values, mismatched value, missing field in either parse, converted value
      objects comparing by `==`.
   2. Every pre-build and post-build unsupported condition individually and in combination (confirming all reasons are
      returned together), plus a clean supported configuration returning `[]`.
   3. Subprocess import check verifying `import harness.support` imports no `torch`, `xfuser`, or `pytest`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_support.py`.
   2. Checklist: `SupportFacts` and flag mappings confirmed with user; returns all reasons; zero external imports.

## Step 18: xDiT runner adapter and factory loader

1. **Goal.** Implement `harness/xdit_runner.py` wrapping `xfuser.runner`, `FlexibleArgumentParser`, `xFuserArgs`,
   `XDITTEST_RUNNER_FACTORY` loading, and `SupportFacts` extraction from `xfuser.core.attention.registry`.
2. **Prerequisites.** Step 17.
3. **Target files.**
   1. `xDiT/tests/component/harness/xdit_runner.py` (mandated by [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness_tests/test_xdit_runner.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL20, HL100, HL140, TD50).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) section 3.1.7;
      [instance_a.md](../instance_a.md) sections 2.2.6, 2.3, 3.1–3.4, 4.2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`xdit_changes.md`: 7; `unsupported.md`: 10).
5. **Open questions to ask the user before coding.**
   1. Confirm exact lookup behavior in `pre_build_support_facts(actual)` and `support_facts(config)` when an attention
      backend name is unknown/unrecognized vs unset (whether it returns empty/unknown metadata so xDiT or `IB80` handles
      it; [instance_a.md](../instance_a.md) section 3.4.2.2; [test_definition.md](../test_definition.md) section 4).
6. **Scope and key invariants.**
   1. `setup_logging(custom_factory: bool)`: calls `xfuser.runner.setup_logging()` when `custom_factory` is False, and
      `logging.basicConfig(level=logging.INFO)` directly when True (avoiding premature `xfuser.runner` import and its
      `os.environ` mutation when `RANK` is unset).
   2. `load_factory(spec: str | None)`: returns `xfuser.runner.xFuserModelRunner` when `spec is None`; otherwise splits
      on exactly one `:`, rejects empty/relative module names or empty qualnames with `ValueError`, imports module,
      walks `.split(".")` via `getattr()`, and checks `callable(factory)`.
   3. `parse_flags(flags)`: uses `xFuserArgs.add_runner_args(FlexibleArgumentParser(description="xFuser Arguments")).parse_args(flags)`.
   4. `build_runner(namespace, factory=None)`: defaults `factory` to `xFuserModelRunner`, calls `factory(vars(namespace))`
      and `runner.print_args(vars(namespace))`. Does not read `XDITTEST_RUNNER_FACTORY` (HL100).
   5. `pre_build_support_facts(actual)` and `support_facts(config)`: read only `actual`/`config` and
      `xfuser.core.attention.registry` (no private `xFuserModelRunner` attributes).
   6. `load_model(runner, namespace)`: runs `input_args = runner.preprocess_args(vars(namespace))`,
      `runner.initialize(input_args)`, returns `input_args`.
   7. Uses neither rank log nor `pytest`.
7. **Estimated production code lines.** ~135.
8. **Required tests.**
   1. `load_factory()`: valid `pkg.mod:Factory` and nested qualname, invalid specs (`""`, no `:`, two `:`, relative
      `.mod:F`, empty module/qualname, non-callable target -> `ValueError`).
   2. `parse_flags()`: valid xDiT runner flags, hyphenated flag spellings, `--help` raising `SystemExit(0)`, bad flag
      raising `SystemExit(2)`.
   3. `build_runner()` and `load_model()` with a minimal fake runner factory verifying call order and arguments.
   4. `pre_build_support_facts()` and `support_facts()` against real `xfuser.core.attention.registry` backends (such as
      `sdpa_efficient`, `cudnn`, `aiter_mxfp6`, and a `VSA`/`H3` backend).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_xdit_runner.py`.
   2. Checklist: matches [instance_a.md](../instance_a.md) sections 2.2.6, 3.1–3.4, and 4.2; `build_runner()` never
      reads `os.environ`; no rank-log or `pytest` imports.

## Step 19: `ExtensionPoints` base class

1. **Goal.** Implement `harness/extension_points.py` with the `ExtensionPoints` base class defining all ten extension
   points and their default Instance A behavior.
2. **Prerequisites.** Steps 04, 11, 17.
3. **Target files.**
   1. `xDiT/tests/component/harness/extension_points.py` (mandated by [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness_tests/test_extension_points.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IA10, IB10, RL80, RL100, RL120).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.3, 2.4.
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. `ExtensionPoints.__init__(self, rank_input: RankInput)` stores `self._rank_input = rank_input`.
   2. Implement exact signatures and Instance-A defaults for all ten methods in [instance_a.md](../instance_a.md)
      section 2.4.1: `process_setup()`, `pre_build_support_reasons(actual, facts) -> []`,
      `support_reasons(config, facts) -> []`, `after_load(runner)`, `model_execution_context() -> nullcontext()`,
      `pause_audit() -> nullcontext()`, `after_run_shared(rank) -> (None, None)`,
      `lists_of_a(final_replay_list, gathered_shared, local_state, recorded_calls, case_level_cases) -> ListsOfA([], {}, [])`,
      `dumped_call_settled(call_id, paths)`, and `cast_inputs_of_a(args, kwargs) -> (args, kwargs)`.
   3. Document the exact contract for `InstanceB` in each method's docstring ([instance_a.md](../instance_a.md)
      section 2.4.1).
   4. Import no `torch`, `xfuser`, or `pytest` at module level.
7. **Estimated production code lines.** ~80.
8. **Required tests.**
   1. Default return values and context-manager behavior of all ten methods on `ExtensionPoints(rank_input)`.
   2. Subprocess import check verifying `import harness.extension_points` imports no `torch`, `xfuser`, or `pytest`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_extension_points.py`.
   2. Checklist: every method name, parameter list, and default matches [instance_a.md](../instance_a.md) section 2.4.1;
      zero `torch`/`xfuser`/`pytest` imports.

## Step 20: `phase=run` capture observer and runner

1. **Goal.** Implement `harness/capture.py` with `Capture` and `run_phase()` handling path checks, interception
   logging, pipeline execution, RL60 capture, RL65 synchronizations, and RL70 `duration_excluded`.
2. **Prerequisites.** Steps 01, 10, 12, 13, 15, 19.
3. **Target files.**
   1. `xDiT/tests/component/harness/capture.py` (mandated by [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness_tests/test_capture.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP85.6, CP140, IA20, IA30, RL60, RL65, RL70, FD30.6, FD40,
      HLS17 rows 1–4, 18).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) section 5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 22).
5. **Open questions to ask the user before coding.** None (depends on decisions confirmed in Steps 12 and 15).
6. **Scope and key invariants.**
   1. `run_phase()`: calls `resolve_paths(runner.model, cases)`, logs `UNRESOLVABLE_PATH` in `cases` order, constructs
      `Capture` and `CallTracker`, logs CP85.6 records (and prints them to stdout on rank 0), runs
      `runner.run(input_args)` inside `with points.model_execution_context():` and `with tracker.counting():` (even if
      all cases failed resolution), and returns `(capture, tracker, unresolvable_cases)`.
   2. `Capture.call_started()` and `call_ended()` wrap bodies in `with points.pause_audit():` and call `device.*`
      through the `device` module object (not bound imports) so HL140 tests can monkey-patch them.
   3. Exact RL60/RL65 order: RL65.3 sync (on failure: `add_note(...)` + `end_with_exception()`), RL60.1 `ABOUT_TO_START`
      with `files=[[in], [out]]`, inside `writer.excluded()` get RNG states (outside call-problem try/except) then
      `check_basename_length()` + `save_inputs()` catching `Exception` as formatted `(reason, traceback_text)` without
      retaining the `Exception` object; on return: RL65.1 sync (failure becomes call exception), on exception log
      `CALL_EXCEPTION` (merging step-2 problem into reason if any) + RL65.2 sync (failure -> `end_with_exception()`) +
      re-raise RL65.1 exception, else on step-2 problem log `UNSUPPORTED`, else inside `writer.excluded()` call
      `save_outputs()` and log `DUMPED` or `UNSUPPORTED`. Flush call warnings into the ending record and clear them.
   4. Any other internal `Exception` inside `call_started()`/`call_ended()` calls `end_with_exception(exc, writer)`.
   5. Expose `unseen_cases`, `call_to_case`, `replay_list`, and `dumped_paths(call_id)`.
7. **Estimated production code lines.** ~145.
8. **Required tests.**
   1. All capture scenarios of [spec_update.md](../../spec_update.md) (`harness_tests.md`: 22.1–22.10) on CPU using
      fake runner / fake `device` functions: normal capture (`ABOUT_TO_START` + `DUMPED` with matching `files=`),
      `UNRESOLVABLE_PATH` order, CP85.6 records + rank-0 stdout, unselected calls unlogged, nested `CALL_EXCEPTION`,
      step-2 problem + call exception merged into `CALL_EXCEPTION`, RL65.1 sync failure raising to caller, RL65.2/RL65.3
      sync failure ending rank with note, `UNSUPPORTED` for >255-byte basename / bad input / bad output / existing file,
      `duration_excluded` counting only saves, warnings flushed once.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_capture.py`.
   2. Checklist: matches [instance_a.md](../instance_a.md) section 5 step-for-step; no `Exception` objects stored in
      tokens ([stored-exception-keeps-locals.md](../_facts/stored-exception-keeps-locals.md)); `device.*` called
      through module; no `pytest` import.

## Step 21: `phase=after_run` coordination

1. **Goal.** Implement `harness/after_run.py` with `after_run_phase()` handling `NOT_REACHED`, the single
   `all_gather_object()`, `CASE_CALLS_MISMATCH`, `lists_of_a()`, and `CALL_A_NOT_FOUND`.
2. **Prerequisites.** Steps 04, 12, 19, 20.
3. **Target files.**
   1. `xDiT/tests/component/harness/after_run.py` (mandated by [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness_tests/test_after_run.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL80, RL120, IA30, HLS17 rows 19, 20, 26).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) section 6.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 23).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Follow [instance_a.md](../instance_a.md) section 6.1 strictly in order:
      1. Log `NOT_REACHED` for each case in `capture.unseen_cases` (in `cases` order).
      2. Build `replay_items = [(call_id, call_to_case[call_id]) ...]` and call `points.after_run_shared(rank)`.
      3. Run one `torch.distributed.all_gather_object(gathered, (replay_items, local_shared))` on the default process
         group.
      4. Call `compare_replay_lists([pair[0] for pair in gathered])`.
      5. Log `CASE_CALLS_MISMATCH` for each mark in `comparison.marks[rank]` (omitting `reason` when `mark.reason is
         None`) and immediately call `points.dumped_call_settled(mark.call_id, capture.dumped_paths(mark.call_id))`.
      6. Call `points.lists_of_a(comparison.final, [pair[1] for pair in gathered], local_state, recorded_calls,
         case_level_cases)` where `case_level_cases = unresolvable_cases | set(unseen_cases)`.
      7. Log `CALL_A_NOT_FOUND` for each `(call_id, case_id)` in `lists.not_found`.
      8. Return `(comparison.final, lists.calls, lists.not_appropriate)`.
   2. Note: the pre-`after_run` and end-of-`after_run` barriers live in `instance_rank.py` (Step 23) around
      `start_phase("after_run")` and `start_phase("replay")`.
   3. No `pytest` import.
7. **Estimated production code lines.** ~80.
8. **Required tests.**
   1. Unit tests with mocked `all_gather_object` verifying exact record ordering (`NOT_REACHED` -> `CASE_CALLS_MISMATCH`
      with `reason` only on current-call mark -> `CALL_A_NOT_FOUND`), `dumped_call_settled()` calls, `case_level_cases`
      union, and A vs mock-B return tuples.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_after_run.py`.
   2. Checklist: single `all_gather_object()` call; `reason` omitted (never `null`) when `mark.reason is None`; no
      warnings field on `NOT_REACHED`; matches [instance_a.md](../instance_a.md) section 6.1.

## Step 22: `phase=replay` fidelity checks and A-input replays

1. **Goal.** Implement `harness/replay.py` with `replay_phase()` and the lock-step single-call RL100 procedure for both
   fidelity checks and B's replays of A's inputs.
2. **Prerequisites.** Steps 01, 10, 12, 13, 16, 19, 20.
3. **Target files.**
   1. `xDiT/tests/component/harness/replay.py` (mandated by [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness_tests/test_replay.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (IA40, IA50, IB50, RL65, RL90, RL100, RL120, FD30.4, FD30.6,
      HLS17 rows 5–15, 27).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) section 7;
      [stored-exception-keeps-locals.md](../_facts/stored-exception-keeps-locals.md).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 24.2–24.4, 24.6, 24.8–24.9).
5. **Open questions to ask the user before coding.** None (uses content IDs and record fields confirmed in Steps 12
   and 15).
6. **Scope and key invariants.**
   1. Run fidelity checks over `final` in order; directly after each call's procedure, if `call_id in not_appropriate`,
      log `CALL_A_NOT_APPROPRIATE` (formatting reason naming missing-DUMPED and/or CASE_CALLS_MISMATCH ranks of A,
      omitting any empty part) and call `points.dumped_call_settled()`. Then run replays of A's inputs over `calls` in
      order.
   2. Implement the exact 7-step RL100 procedure of [instance_a.md](../instance_a.md) section 7.2:
      1. Step 1: `PRE_FIDELITY` or `PRE_REPLAY` with `file=<replay_basename>`.
      2. Step 2: `read_inputs(..., cpu_mode=device.is_cpu_mode())` + `read_outputs()` (fidelity) or
         `points.cast_inputs_of_a()` (A-replay) + `alignment_warnings()`; release `read` wrapper before step 4; on read
         or cast failure log failure status, run RL65.2 sync, call `dumped_call_settled()` for A-replay, clear locals,
         skip step 4, and still execute steps 3 and 5 barriers.
      3. Step 3 & Step 5: `device.synchronize()` (failure adds RL65.4 note + `end_with_exception()`) +
         `torch.distributed.barrier()`.
      4. Step 4: save RNG states -> `try` set RNG states -> `with points.model_execution_context(): result =
         target(*args, **kwargs)` + RL65.1 `device.synchronize()` -> `save_outputs()` (A-replay) -> on failure log
         status + RL65.2 sync before `finally: device.set_rng_states(saved)` -> then `dumped_call_settled()` for
         A-replay failure. Keep only formatted error strings, never `Exception` objects.
      5. Step 6 / Step 7: `compare_outputs()` -> `FIDELITY_PASSED`/`FIDELITY_FAILED`, or `REPLAYED` +
         `dumped_call_settled()`. Attach accumulated call warnings only on the ending record of the procedure.
   3. Call `device.*` through the `device` module; no `pytest` import.
7. **Estimated production code lines.** ~155 (kept in one cohesive procedure per plan sizing rule).
8. **Required tests.**
   1. Single-rank mocked-barrier tests covering every status of HLS17 rows 5–15 and 27: `FIDELITY_PASSED`,
      `FIDELITY_FAILED`, `FIDELITY_READ_FAILED`, `FIDELITY_EXCEPTION`, `REPLAY_READ_FAILED`, `REPLAY_CAST_FAILED`,
      `REPLAY_EXCEPTION`, `REPLAY_WRITE_FAILED`, `REPLAYED`, `CALL_A_NOT_APPROPRIATE` (missing-only, mismatch-only,
      both).
   2. Verify RNG states restored even after exception, step-2 failure skips step 4 yet runs steps 3 and 5 barriers,
      `model_execution_context()` wraps only `target(*args, **kwargs)`, `dumped_call_settled()` timing (after
      `CALL_A_NOT_APPROPRIATE`, `REPLAYED`, and RL65.2 + RNG restore on A-replay failures; never after fidelity
      statuses), RL65.2/RL65.4 `end_with_exception()` with note, alignment warnings only on ending record, and A
      writing no `PRE_REPLAY`/`CALL_A_NOT_APPROPRIATE`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_replay.py`.
   2. Checklist: matches [instance_a.md](../instance_a.md) section 7 verbatim; no stored `Exception` objects; no
      dangling tensor references between calls; `device.*` called via module.

## Step 23: Shared rank entrypoint (`harness/instance_rank.py`)

1. **Goal.** Implement `harness/instance_rank.py` orchestrating startup, `process_setup()` import ordering, all six
   phases, inter-phase barriers, `cleanup()`, `finished=true`, and top-level exception handling.
2. **Prerequisites.** Steps 11, 12, 13, 17, 18, 19, 20, 21, 22.
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_rank.py` (mandated by [instance_a.md](../instance_a.md) section 2.3).
   2. `xDiT/tests/component/harness_tests/test_instance_rank.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL10–RL50, RL80, RL90, RL125, RL130, IA80, HL120, HL140).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.1–2.3, 2.6–2.7, 3, 4, 6, 8.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 12, 17).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Module-level imports must include **zero** `torch`, `xfuser`, or `pytest` modules (import `xdit_runner`,
      `device`, `capture`, `after_run`, `replay`, `torch`, `torch.distributed` only inside functions after
      `points.process_setup()`). No other module imports `instance_rank.py`.
   2. `main()` sequence ([instance_a.md](../instance_a.md) sections 2.2.4, 2.6, 3, 4, 6, 8):
      1. Validate `len(sys.argv) == 2`, parse `RankInput.from_json(sys.argv[1])`, validate canonical decimal
         `LOCAL_RANK` (`0|[1-9][0-9]*`) and `LOCAL_WORLD_SIZE` (`[1-9][0-9]*`) with `W >= 1` and `0 <= rank < W`, read
         `os.environ.get("XDITTEST_RUNNER_FACTORY")` (preserving `""` if present). On failure print to stderr and
         return `1` before opening rank log.
      2. Open `RankLogWriter` (failure -> stderr + return `1`), write `started=true world_size=<W>`, and if
         `XDITTEST_RUNNER_FACTORY` is in `os.environ` write `runner_factory=<value>` and warn on stderr on rank 0.
      3. Instantiate `ExtensionPoints(rank_input)` (for `"A"`) or lazily import and instantiate `InstanceB(rank_input)`
         (for `"B"`, so Step 23's Instance-A tests pass before Phase 6 adds `harness/instance_b.py`).
      4. `phase=initialization`: `points.process_setup()`, enter `torch.inference_mode()`, `setup_logging()`,
         `load_factory()`, write `flags=`, parse `flags` and `expected_flags`, run pre-build support check (if reasons
         -> write instance `status=UNSUPPORTED` joined by `"; "` and return `1`), `build_runner()`, run post-build
         support check (if reasons -> write instance `status=UNSUPPORTED` and return `1`).
      5. `phase=loading`: `load_model()`, verify `torch.distributed.is_initialized()`, `get_rank() == rank`,
         `get_world_size() == W` (else raise `RuntimeError` with all four values), `device.configure_mode()`,
         `points.after_load(runner)`.
      6. `phase=run`: `run_phase()`, then `torch.distributed.barrier()` (still in `phase=run`).
      7. `phase=after_run`: `after_run_phase()`, then `torch.distributed.barrier()` (still in `phase=after_run`).
      8. `phase=replay`: `replay_phase()`, then `torch.distributed.barrier()` (still in `phase=replay`).
      9. `phase=cleanup`: `runner.cleanup()`, write `finished=true`, return `0`.
   3. `if __name__ == "__main__":` wraps `main()` catching `BaseException` -> `end_with_exception(exc, writer)` and
      passing intended return codes to `end_rank(code, writer)`.
7. **Estimated production code lines.** ~130.
8. **Required tests.**
   1. Subprocess import-isolation check: `import harness.instance_rank` loads zero `torch`/`xfuser`/`pytest` modules.
   2. Validation errors before log creation (`len(sys.argv) != 2`, bad JSON, bad `LOCAL_RANK`/`LOCAL_WORLD_SIZE`,
      pre-existing rank log) exit 1 without creating/corrupting rank log.
   3. Single-rank mocked/fake-runner lifecycle tests: full clean run ending with `finished=true` and exit 0;
      pre-build and post-build `UNSUPPORTED` returning 1 with no `exception=` record; `runner_factory=` logged and
      warned on rank 0 (including `""` failing `load_factory()`); uninitialized / mismatched rank or world_size
      raising `RuntimeError` -> `exception=` + exit 1; unhandled exception in a phase -> `exception=` + exit 1;
      `--help` in `flags` -> `SystemExit(0)` -> `exception=` + exit 1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_instance_rank.py`.
   2. Checklist: strict pre-`process_setup()` import isolation verified in fresh interpreter; all three inter-phase
      barriers placed under the exact phases specified in [instance_a.md](../instance_a.md) sections 6 and 8.1;
      `end_rank()`/`end_with_exception()` used for every exit path.
