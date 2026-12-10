# Phase 10: Integration tests, status permutations, and Wan2.2 end-to-end validation

Master index: [plan.md](../plan.md). Steps 41–43 are HL140 harness test suites (CPU-only, excluded from production
code-line budget). Step 44 adds the first real model test module for the two Wan2.2 configurations of
[index.md](../index.md) section 2.2.3 and runs GPU validation.

## Step 41: CPU-only fake runner (`XDITTEST_RUNNER_FACTORY`)

1. **Goal.** Build a reusable, configurable CPU-only fake runner for `XDITTEST_RUNNER_FACTORY` that follows the runner
   contract of [instance_a.md](../instance_a.md) section 2.2.6 and enables multi-rank `gloo` testing of every harness
   path and fault scenario without a real model or GPU (HL20, HL140).
2. **Prerequisites.** Steps 18, 23.
3. **Target files.**
   1. `xDiT/tests/component/harness_tests/fake_runner.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_fake_runner.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL20, HL140).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.2.6, 2.8.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 4, 5, 11, 16, 22.6).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Implements `config` (built via `xFuserArgs.from_runner_args(args)`), `model`, `print_args()`,
      `preprocess_args()`, `initialize()` (initializing the default `torch.distributed` process group with `gloo` on
      CPU), `run()`, and `cleanup()`.
   2. Includes a realistic component topology matching [spec_update.md](../../spec_update.md) (`harness_tests.md`: 4):
      two pipelines sharing a module, a pipeline invoked twice, a direct runner method call, `nn.Module` + callable
      non-module + bound-method components, and deterministic bf16/fp32 math so B produces higher-precision outputs.
   3. Supports per-rank / per-call fault injection controlled via environment variable or scenario config file:
      nondeterminism (fidelity failure on chosen rank/call), call exception, replay exception, rank crash (`os._exit`),
      hang (`time.sleep`), delayed rank exit from `run()` / `after_run()`, missing call on one rank (causing
      `CASE_CALLS_MISMATCH`), monkey-patched `device.synchronize()` failure (RL65.1–RL65.4), and cleanup crash/hang.
   4. Runs strictly on CPU with zero CUDA calls.
7. **Estimated production code lines.** 0 (test infrastructure).
8. **Required tests.**
   1. Smoke test instantiating the fake runner in a 1-rank `gloo` process and verifying contract compliance (`config`,
      `model`, `initialize()`, `run()`, `cleanup()`).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_fake_runner.py`.
   2. Checklist: satisfies every item of [instance_a.md](../instance_a.md) section 2.2.6.1; uses `gloo` only; no CUDA
      context created.

## Step 42: Multi-rank `gloo` rank-program and launcher integration tests

1. **Goal.** Add multi-rank (2-rank `gloo` under real `torchrun` and `harness.launcher`) integration tests verifying
   cross-rank behavior across all phases, deadlines, crashes, hangs, and environment guards (HL140).
2. **Prerequisites.** Steps 23, 24–27, 32, 41.
3. **Target files.**
   1. `xDiT/tests/component/harness_tests/test_rank_and_launcher.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, HL140, IA40–IA80, IB10–IB80, RL10–RL130, TD100–
      TD150, TD200).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2–8.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 1–3, 12–18, 22–24);
      [bugs.md](../../bugs.md) (0).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. Real `torchrun` + `harness.launcher` + 2-rank CPU `gloo` tests covering:
      1. Clean A -> B end-to-end execution (including IB18/IB20 cast, IB30 audit excluding harness ops, RL120/TD150 B
         dump deletion, `finished=true`).
      2. Random/targeted rank fidelity failure, replay exception, crash, and hang (short deadlines) verifying accurate
         rank logs, lock-step continuation on non-collective single-rank failure, and TD120/TD125 attribution.
      3. `phase=after_run`: differing replay lists (`CASE_CALLS_MISMATCH`), `NOT_REACHED`, `CALL_A_NOT_FOUND`,
         `CALL_A_NOT_APPROPRIATE` (both missing DUMPED and CASE_CALLS_MISMATCH in A), pre-`after_run` barrier holding
         fast rank under `run` deadline, end-of-`after_run` barrier holding fast rank under `after_run` deadline.
      4. `phase=cleanup`: crash and hang on fast rank after replay barrier giving instance-level `CRASHED`/`HANGED`
         without harming settled replay statuses.
      5. `$`/`$$`/`$local_rank`/`${local_rank}` round-trip through real `torchrun` into `RankInput`.
      6. `PYTHONOPTIMIZE`, `PET_VIRTUAL_LOCAL_RANK`, `PET_MAX_RESTARTS`, `TORCH_FORCE_WEIGHTS_ONLY_LOAD`, pre-existing
         rank log rejection, hyphenated forced setting (`UNSUPPORTED` pre-build), `profile: true` (`UNSUPPORTED`),
         RL65.1–RL65.4 device sync errors via fake runner.
7. **Estimated production code lines.** 0 (test code only).
8. **Required tests.** The integration tests listed in item 6.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_rank_and_launcher.py`.
   2. Checklist: covers all items of [spec_update.md](../../spec_update.md) (`harness_tests.md`: 12–18, 22–24) on CPU
      with real `torchrun` and 2 `gloo` ranks; leaves no orphan processes after hang/crash tests.

## Step 43: `pytester` workflow tests and HLS17 status-permutation tests

1. **Goal.** Add full pytest-level end-to-end tests (`pytester` + fake runner) and systematic status-permutation tests
   verifying that every combination of logged statuses across ranks produces the exact pytest outcome (HL140).
2. **Prerequisites.** Steps 34, 37, 40, 41.
3. **Target files.**
   1. `xDiT/tests/component/harness_tests/test_pytest_e2e.py` (suggested).
   2. `xDiT/tests/component/harness_tests/test_status_permutations.py` (suggested).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL15, HL140, HLS15–HLS40, TD70, TD85, PI10–PI60, PM10–PM90,
      TM60–TM70).
   2. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 2, 8, 9.5, 20).
5. **Open questions to ask the user before coding.** None.
6. **Scope and key invariants.**
   1. `test_pytest_e2e.py` (via `pytester` + 2-rank CPU fake runner):
      1. Fresh run passing -> metrics written, `pass=true` appended, data files deleted; `--xdit_allow_rerun` after all
         pass -> automatic fresh run; `--xdit_no_cache_passed` -> data kept and rerun re-executes checks.
      2. Fresh run with one failing case -> `--xdit_allow_rerun` skips passing cases (`"Passed in previous run"`),
         re-runs failing case with relaxed tolerance without launching A or B, then passes.
      3. `-k` selection with ASCII and non-ASCII (`+XX`) component paths, node-ID selection, collection errors stopping
         the session before GPU work, `--ff` triggering TD70 second-start error.
      4. Random-rank fidelity failure (with and without override flag -> PM80 warning vs failure), crash, hang, cleanup
         crash (PM85 warning), and FD30 warnings (PM90 warning) verified at pytest outcome level.
   2. `test_status_permutations.py`: parameterized/combinatorial tests over rank-log status combinations across A and B
      ranks (every HLS17 status, cross-rank asymmetries, override flag combinations, partial `pass=true`, illegal
      transitions, launcher failure) asserting exact PM10–PM90 outcomes and messages.
7. **Estimated production code lines.** 0 (test code only).
8. **Required tests.** The test suites listed in item 6.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest xDiT/tests/component/harness_tests/test_pytest_e2e.py xDiT/tests/component/harness_tests/test_status_permutations.py`.
   2. Checklist: covers both HL140 highlighted requirements (random-rank faults -> pytest outcomes; status permutations
      -> pytest outcomes); runs fully on CPU; clean temporary directories.

## Step 44: Wan2.2 test module and GPU verification

1. **Goal.** Create the first real model test module `xDiT/tests/component/test_c_wan22_i2v.py` for the two Wan2.2
   configurations of [index.md](../index.md) section 2.2.3, add the GPU-only 512-byte CUDA alignment test, and validate
   end-to-end execution on MI355X GPUs under `/opt/brr/brr`.
2. **Prerequisites.** Steps 40, 42, 43.
3. **Target files.**
   1. `xDiT/tests/component/test_c_wan22_i2v.py` (mandated naming pattern `test_c_<model>.py` per
      [test_definition.md](../test_definition.md) section 1.2).
   2. `xDiT/tests/component/harness_tests/test_gpu_alignment.py` (suggested; GPU-only 512-byte alignment check per
      [spec_update.md](../../spec_update.md) `harness_tests.md`: 21.3).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (UC1, UC3, HL90, HL140, TD30, TD90).
   2. Up-to-date specification: [index.md](../index.md) section 2.2.3–2.2.4, 2.2.7;
      [test_definition.md](../test_definition.md) sections 1.2, 2.1, 3.3.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md`: 16, 21.3; `xdit_changes.md`: 1–3).
5. **Open questions to ask the user before coding.**
   1. Exact component paths, initial/tuned tolerances, fidelity check overrides, and deadline overrides for
      `wan2_2.default.gfx950` and `wan2_2.quantgemm_quantattn.gfx950` in `test_c_wan22_i2v.py` (noting
      [test_definition.md](../test_definition.md) section 2.1 explicitly marks its example tolerances/overrides/
      deadlines as syntax illustrations only).
   2. Permission for 8-GPU `/opt/brr/brr` execution (both Wan2.2 configurations use `ulysses_degree: 8`, i.e., 8 GPUs)
      and how to handle any xDiT issue encountered when running instance B with vendor packages blocked (HL90).
6. **Scope and key invariants.**
   1. Define `TestWan22Default` (`wan2_2.default.gfx950`) and `TestWan22QuantGemmQuantAttn`
      (`wan2_2.quantgemm_quantattn.gfx950`) with `overrides={"args": {"num_inference_steps": 5}}` sharing common Python
      values ([test_definition.md](../test_definition.md) section 2.1).
   2. Add the 1-GPU CUDA 512-byte alignment test (`device.alignment(torch.device("cuda")) == 512` and
      `alignment_warnings()` on CUDA tensors; marked `@pytest.mark.accelerator`).
   3. Verify end-to-end collection (`--collect-only`, zero torch/xfuser imports), full CPU harness test suite pass,
      1-GPU alignment test pass, and (with user approval) 8-GPU Wan2.2 end-to-end run + `--xdit_allow_rerun`
      verification.
7. **Estimated production code lines.** ~50.
8. **Required tests.**
   1. Full CPU suite: `python -m pytest xDiT/tests/component/harness_tests/ -m "not accelerator"`.
   2. 1-GPU alignment test via `/opt/brr/brr run --gpus 1 -- python -m pytest xDiT/tests/component/harness_tests/test_gpu_alignment.py`.
   3. Collection check: `python -m pytest --collect-only xDiT/tests/component/test_c_wan22_i2v.py`.
   4. End-to-end 8-GPU Wan2.2 run (with user confirmation): `/opt/brr/brr run --gpus 8 -- python -m pytest xDiT/tests/component/test_c_wan22_i2v.py`.
9. **Verification command and reviewer checklist.**
   1. Commands: items 8.1–8.4 above.
   2. Checklist: `test_c_wan22_i2v.py` matches [index.md](../index.md) section 2.2.3 and user-confirmed components/
      tolerances; metrics files written cleanly; rerun skips passed cases; any xDiT blocker surfaced to user per HL90.
