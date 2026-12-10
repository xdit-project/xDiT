# xDiT component test harness: implementation plan

This document is the master implementation plan for version 1 of the xDiT component test harness. It breaks the
system into 44 bottom-up steps grouped into 10 phase files under [plan/](plan/). An implementing agent reads this
file plus only the phase file for the active step and the referenced specification sections, keeping context small.

## 1. Source-of-truth rules

1. **Authoritative documents.** Implement strictly from these current sources, in priority order:
   1. Requirements: [requirements.md](requirements.md) and
      [requirements_appendix_a.md](requirements_appendix_a.md).
   2. Up-to-date specification files: [index.md](index.md), [test_definition.md](test_definition.md),
      [component_paths.md](component_paths.md), and [instance_a.md](instance_a.md).
   3. Established evidence and notes: [_facts/index.md](_facts/index.md),
      [future_work/ci_refactoring.md](future_work/ci_refactoring.md), and [spec_update.md](../spec_update.md).
2. **Outdated specification files.** The remaining specification files ([instance_b.md](instance_b.md),
   [checks.md](checks.md), [statuses.md](statuses.md), [processes.md](processes.md),
   [pytest_integration.md](pytest_integration.md), [files.md](files.md), [unsupported.md](unsupported.md),
   [xdit_changes.md](xdit_changes.md), and [prototype_changes.md](prototype_changes.md)) are outdated and serve only
   as non-binding hints. Where they conflict with item 1, item 1 applies. Do not treat contradictions with those
   nine outdated files as blockers under [AGENTS.md](../AGENTS.md).
3. **No guessing on open points.** This plan does not invent unspecified schemas, field names, content identifiers,
   or defaults. Whenever a step lists items under **Open questions to ask the user before coding**, or whenever the
   implementing agent hits an unspecified detail, the agent must ask the user before writing code for that detail.
4. **Mandated vs. suggested file paths.** Target files explicitly fixed by the up-to-date specification are marked
   **(mandated)**. Internal module paths not fixed by the specification are marked **(suggested)**; the implementing
   agent may adjust suggested filenames if a cleaner layout emerges, while keeping all mandated paths and public APIs
   exact.

## 2. Global engineering invariants

1. **Import isolation** ([test_definition.md](test_definition.md) section 1.3 and 1.8;
   [instance_a.md](instance_a.md) section 2.3.3 and 2.3.4):
   1. `harness/__init__.py` exports public names lazily via PEP 562 `__getattr__` and imports no harness module,
      `torch`, `xfuser`, or `pytest` at module level.
   2. Collection-time modules (configuration decorator, path parser, naming, CI-shared helpers) import no `torch`
      and no `xfuser` at module level.
   3. Pre-`process_setup()` rank modules (`instance_rank.py`, `rank_input.py`, `extension_points.py`,
      `instance_b.py`, `rank_log.py`, `support.py`, `replay_lists.py`, `weights_only_env.py`, and the strict JSON /
      rank-log reader module) import no `torch` and no `xfuser` at module level.
   4. Benchmark-reusable modules (`component_paths.py`, `call_tracking.py`, `xdit_runner.py`, `support.py`,
      `data_files.py`, `device.py`, `weights_only_env.py`) use neither rank logs nor `pytest` (HL100).
2. **Strict JSON (HL160).** All JSON writes use `allow_nan=False`. String encoding/decoding of non-finite floats
   (`"NaN"`, `"Infinity"`, `"-Infinity"`) applies only to float-typed metric value fields in TM70 metrics files,
   never to string fields, rank logs, `RankInput`, or xDiT settings JSON.
3. **CI-shared code.** Duplicates of [run.py](../../../../.ci/run.py) stay isolated in `harness/ci_shared.py` and
   carry a docstring or comment naming the `run.py` counterpart and the section of
   [future_work/ci_refactoring.md](future_work/ci_refactoring.md) section 2.
4. **Harness tests (HL140).** All harness tests live under `xDiT/tests/component/harness_tests/` and run on CPU by
   default unless a behavior requires a GPU. Unit tests for each module are written in the same step as the module
   and are excluded from the step's production code-line estimate.
5. **No unnecessary restrictions.** Do not add restrictions beyond those mandated by the requirements, the up-to-date
   specification, or real implementation needs; document the rationale for any implementation-driven restriction.
6. **Code-size target.** Each step targets at most ~150 non-blank, non-comment production code lines (excluding
   docstrings, comments, blank lines, and tests). Two cohesive steps slightly exceed 150 lines (Step 22 and Step 28)
   to avoid artificial splits.

## 3. Implementer and reviewer workflow

1. **Pick the next step.** Select the earliest step in section 4 whose status is `pending` and whose prerequisites
   are all `done`.
2. **Read minimally.** Open only the phase file for that step plus the exact sections listed under its
   **Authoritative references** (and any prerequisite modules it integrates with).
3. **Resolve open questions first.** If the step lists items under **Open questions to ask the user before coding**,
   confirm those decisions with the user before writing code.
4. **Implement and test.** Update the step's status in section 4 to `in_progress`, implement the production code and
   the step's required tests, and run the step's verification command.
5. **Review loop.** Change status to `in_review` and hand off to the reviewer with the step ID, changed files,
   decisions confirmed by the user, and test results. The reviewer verifies every item in the step's **Reviewer
   checklist** against the authoritative references. Repeat fixes and re-review until the reviewer approves.
6. **Complete and advance.** Mark the step `done` in section 4 and proceed to the next ready step.

## 4. Master step tracker

Status values: `pending`, `in_progress`, `in_review`, `done`. "Est. code" counts non-blank, non-comment production
code lines only (tests excluded).

| Step | Phase | Title | Target files | Est. code | Prerequisites | Open Qs | Status | Phase file |
|---|---|---|---|---:|---|---|---|---|
| 01 | 01 | Appendix A codecs, names, and path helpers | `harness/names.py` (suggested) | 120 | None | no | pending | [phase_01_foundation.md](plan/phase_01_foundation.md) |
| 02 | 01 | CI-shared YAML loader and flag builders | `harness/ci_shared.py` (mandated) | 90 | None | no | pending | [phase_01_foundation.md](plan/phase_01_foundation.md) |
| 03 | 01 | Component path syntax parser | `harness/component_paths.py` (mandated) | 110 | None | no | pending | [phase_01_foundation.md](plan/phase_01_foundation.md) |
| 04 | 01 | Pure RL80 replay-list algorithms | `harness/replay_lists.py` (mandated) | 130 | None | no | pending | [phase_01_foundation.md](plan/phase_01_foundation.md) |
| 05 | 02 | Configuration types and parameter validation | `harness/config_types.py` (suggested) | 130 | 03 | no | pending | [phase_02_test_definition.md](plan/phase_02_test_definition.md) |
| 06 | 02 | Merged xDiT settings and layer-2 forced settings | `harness/settings.py` (suggested) | 120 | 01, 02 | no | pending | [phase_02_test_definition.md](plan/phase_02_test_definition.md) |
| 07 | 02 | TD70 registry, `@configuration`, lazy `__init__.py` | `harness/test_definition.py` (suggested), `harness/__init__.py` (mandated) | 145 | 01, 03, 05, 06 | no | pending | [phase_02_test_definition.md](plan/phase_02_test_definition.md) |
| 08 | 03 | Path resolution Stages 1–3 (`resolve_paths`) | `harness/call_tracking.py` (mandated) | 145 | 03 | no | pending | [phase_03_component_paths.md](plan/phase_03_component_paths.md) |
| 09 | 03 | Call interception mechanisms | `harness/call_tracking.py` (mandated) | 135 | 08 | no | pending | [phase_03_component_paths.md](plan/phase_03_component_paths.md) |
| 10 | 03 | `CallObserver`, `CallTracker`, counters, `<call_id>` | `harness/call_tracking.py` (mandated) | 135 | 08, 09 | no | pending | [phase_03_component_paths.md](plan/phase_03_component_paths.md) |
| 11 | 04 | Strict JSON helper, `weights_only_env`, `RankInput` | `harness/json_codec.py` (suggested), `harness/weights_only_env.py` (mandated), `harness/rank_input.py` (mandated) | 130 | None | yes | pending | [phase_04_logs_and_data.md](plan/phase_04_logs_and_data.md) |
| 12 | 04 | Rank log writer, process exit helpers, log reader | `harness/rank_log.py` (mandated), `harness/rank_log_reader.py` (suggested) | 145 | 01, 11 | yes | pending | [phase_04_logs_and_data.md](plan/phase_04_logs_and_data.md) |
| 13 | 04 | Device helpers and CPU/GPU mode | `harness/device.py` (mandated) | 75 | None | no | pending | [phase_04_logs_and_data.md](plan/phase_04_logs_and_data.md) |
| 14 | 04 | `data_files.py` part 1: tensor filter and walks | `harness/data_files.py` (mandated) | 140 | None | yes | pending | [phase_04_logs_and_data.md](plan/phase_04_logs_and_data.md) |
| 15 | 04 | `data_files.py` part 2: save inputs and outputs | `harness/data_files.py` (mandated) | 150 | 14 | yes | pending | [phase_04_logs_and_data.md](plan/phase_04_logs_and_data.md) |
| 16 | 04 | `data_files.py` part 3: reads, alignment, compare | `harness/data_files.py` (mandated) | 150 | 11, 13, 14, 15 | yes | pending | [phase_04_logs_and_data.md](plan/phase_04_logs_and_data.md) |
| 17 | 05 | Pure pre-build and post-build support checks | `harness/support.py` (mandated) | 130 | None | yes | pending | [phase_05_rank_program.md](plan/phase_05_rank_program.md) |
| 18 | 05 | xDiT runner adapter and factory loader | `harness/xdit_runner.py` (mandated) | 135 | 17 | yes | pending | [phase_05_rank_program.md](plan/phase_05_rank_program.md) |
| 19 | 05 | `ExtensionPoints` base class | `harness/extension_points.py` (mandated) | 80 | 04, 11, 17 | no | pending | [phase_05_rank_program.md](plan/phase_05_rank_program.md) |
| 20 | 05 | `phase=run` capture observer and runner | `harness/capture.py` (mandated) | 145 | 01, 10, 12, 13, 15, 19 | no | pending | [phase_05_rank_program.md](plan/phase_05_rank_program.md) |
| 21 | 05 | `phase=after_run` coordination | `harness/after_run.py` (mandated) | 80 | 04, 12, 19, 20 | no | pending | [phase_05_rank_program.md](plan/phase_05_rank_program.md) |
| 22 | 05 | `phase=replay` fidelity and A-input replays | `harness/replay.py` (mandated) | 155 | 01, 10, 12, 13, 16, 19, 20 | no | pending | [phase_05_rank_program.md](plan/phase_05_rank_program.md) |
| 23 | 05 | Shared rank entrypoint (`instance_rank.py`) | `harness/instance_rank.py` (mandated) | 130 | 11, 12, 13, 17, 18, 19, 20, 21, 22 | no | pending | [phase_05_rank_program.md](plan/phase_05_rank_program.md) |
| 24 | 06 | Layer-3 B settings and `InstanceB` setup/IB80 | `harness/settings.py` (suggested), `harness/instance_b.py` (mandated) | 140 | 05, 06, 11, 17, 19 | yes | pending | [phase_06_instance_b.md](plan/phase_06_instance_b.md) |
| 25 | 06 | `InstanceB` weight cast (IB20) and audit (IB30) | `harness/instance_b.py` (mandated) | 125 | 24 | yes | pending | [phase_06_instance_b.md](plan/phase_06_instance_b.md) |
| 26 | 06 | `InstanceB` RL80/RL120 hooks | `harness/instance_b.py` (mandated) | 75 | 01, 04, 12, 24 | yes | pending | [phase_06_instance_b.md](plan/phase_06_instance_b.md) |
| 27 | 06 | `InstanceB.cast_inputs_of_a` layout-preserving cast | `harness/instance_b.py` (mandated) | 135 | 14, 24 | no | pending | [phase_06_instance_b.md](plan/phase_06_instance_b.md) |
| 28 | 07 | PTY runner and child-subreaper supervisor | `harness/terminal.py` (suggested) | 180 | None | yes | pending | [phase_07_processes_and_launcher.md](plan/phase_07_processes_and_launcher.md) |
| 29 | 07 | Launcher pre-flight checks, env, `torchrun` args | `harness/launcher_args.py` (suggested) | 145 | 01, 02, 11, 12 | yes | pending | [phase_07_processes_and_launcher.md](plan/phase_07_processes_and_launcher.md) |
| 30 | 07 | Incremental deadline monitor (TD100, RL70) | `harness/deadlines.py` (suggested) | 135 | 01, 05, 12 | yes | pending | [phase_07_processes_and_launcher.md](plan/phase_07_processes_and_launcher.md) |
| 31 | 07 | Post-instance log processor (RL10, TD120–TD150) | `harness/post_run.py` (suggested) | 145 | 01, 12 | no | pending | [phase_07_processes_and_launcher.md](plan/phase_07_processes_and_launcher.md) |
| 32 | 07 | Launcher entrypoint (`harness/launcher.py`) | `harness/launcher.py` (mandated) | 110 | 23, 24–27, 29, 30, 31 | yes | pending | [phase_07_processes_and_launcher.md](plan/phase_07_processes_and_launcher.md) |
| 33 | 08 | HLS17 transition validator and log aggregator | `harness/statuses.py` (suggested) | 140 | 01, 12 | no | pending | [phase_08_statuses_checks_metrics.md](plan/phase_08_statuses_checks_metrics.md) |
| 34 | 08 | Outcome resolver (PM10–PM50, PM70–PM90) | `harness/statuses.py` (suggested) | 140 | 33 | yes | pending | [phase_08_statuses_checks_metrics.md](plan/phase_08_statuses_checks_metrics.md) |
| 35 | 08 | Metric computation, NaN/Inf guards, TM20 diff | `harness/checks.py` (suggested) | 125 | 05, 14 | yes | pending | [phase_08_statuses_checks_metrics.md](plan/phase_08_statuses_checks_metrics.md) |
| 36 | 08 | TM60/TM70 metrics file writer (HL160 floats) | `harness/metrics.py` (suggested) | 115 | 01, 11 | yes | pending | [phase_08_statuses_checks_metrics.md](plan/phase_08_statuses_checks_metrics.md) |
| 37 | 08 | `pytest-check` test runner and PI30 pass caching | `harness/checks.py` (suggested) | 140 | 12, 16, 34, 35, 36 | yes | pending | [phase_08_statuses_checks_metrics.md](plan/phase_08_statuses_checks_metrics.md) |
| 38 | 09 | Pytest CLI options, plugin hooks, `conftest.py` | `harness/plugin.py` (suggested), `tests/component/conftest.py` (mandated) | 135 | 01, 07, 12 | yes | pending | [phase_09_pytest_integration.md](plan/phase_09_pytest_integration.md) |
| 39 | 09 | Configuration fixture (`xdittest_configuration`) | `harness/fixtures.py` (suggested) | 140 | 06, 07, 12, 24, 28, 32, 38 | yes | pending | [phase_09_pytest_integration.md](plan/phase_09_pytest_integration.md) |
| 40 | 09 | Case fixture (`xdittest_case`), `test_c`, wiring | `harness/fixtures.py` (suggested), `harness/test_definition.py` (suggested) | 110 | 07, 34, 37, 39 | no | pending | [phase_09_pytest_integration.md](plan/phase_09_pytest_integration.md) |
| 41 | 10 | CPU-only fake runner (`XDITTEST_RUNNER_FACTORY`) | `harness_tests/fake_runner.py` (suggested) | 0 (test) | 18, 23 | no | pending | [phase_10_integration_and_e2e.md](plan/phase_10_integration_and_e2e.md) |
| 42 | 10 | Multi-rank `gloo` rank and launcher tests | `harness_tests/test_rank_and_launcher.py` (suggested) | 0 (test) | 23, 24–27, 32, 41 | no | pending | [phase_10_integration_and_e2e.md](plan/phase_10_integration_and_e2e.md) |
| 43 | 10 | `pytester` workflow and status-permutation tests | `harness_tests/test_pytest_e2e.py` (suggested), `harness_tests/test_status_permutations.py` (suggested) | 0 (test) | 34, 37, 40, 41 | no | pending | [phase_10_integration_and_e2e.md](plan/phase_10_integration_and_e2e.md) |
| 44 | 10 | Wan2.2 test module and GPU verification | `tests/component/test_c_wan22_i2v.py` (mandated pattern), `harness_tests/test_gpu_alignment.py` (suggested) | 50 | 40, 42, 43 | yes | pending | [phase_10_integration_and_e2e.md](plan/phase_10_integration_and_e2e.md) |

## 5. Parallelism and critical path

1. **Ready immediately with zero open questions:** Steps 01–10 (Phases 1–3) and Step 13 (`device.py`) have complete up-to-date specifications and no open questions.
2. **Independent branches:** Phase 3 (Steps 08–10) and Phase 2 (Steps 05–07) depend only on Phase 1 and can be executed in either order. Step 28 (`terminal.py`) has no code prerequisites.
3. **Key synchronization points:**
   1. Step 12 (rank-log format and reader) gates Steps 20–23, 26, 29–34, and 37–39.
   2. Steps 14–16 (`data_files.py`) gate Steps 20, 22, 27, and 37.
   3. Step 23 (`instance_rank.py`) and Steps 24–27 (`instance_b.py`) gate Step 32 (`launcher.py`) and Step 42.
   4. Step 40 (full pytest wiring) gates Steps 43–44.
