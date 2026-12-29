# xDiT component test harness: step tracker

Plan rules: [plan.md](../plan.md). This file lists the 85 steps of the plan in execution order, except Step 53, which comes before Step 29. Each step is in its
own file `step_NN.md`.

Status values: `pending`, `in_progress`, `in_review`, `done`. "Prerequisites" lists step numbers; a condition in
parentheses limits a prerequisite, and the step text gives the entities and questions that the step uses. "Gate"
names the gate steps that hold the shared entities and the single-step questions that the step uses.

## Stage 0: foundation and discovery ([stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md))

| Step | Type | Title | Prerequisites | Gate | Status |
|---|---|---|---|---|---|
| [01](step_01.md) | gate | Specification gate: packaging, and the single-step questions of Steps 02-12 | - | - | done |
| [02](step_02.md) | code | Package skeleton, `conftest.py`, and the names of Appendix A | 01 | 01 | done |
| [03](step_03.md) | spike | Spike A on Wan2.2 | 01 | 01 | done |
| [04](step_04.md) | spike | Spike B on Wan2.2 | 01, 03 | 01 | done |
| [05](step_05.md) | code | CI-shared YAML reader and flag builders | 01, 02 | 01 | done |
| [06](step_06.md) | code | Component path syntax parser | 01, 02 | 01 | done |
| [07](step_07.md) | code | Pure [requirements_RL.md](../requirements_RL.md): RL80 replay-list functions | 01, 02 | 01 | done |
| [08](step_08.md) | code | Merged xDiT settings and layer-2 forced settings | 01, 02, 05 | 01 | done |
| [09](step_09.md) | code | Call interception mechanisms | 01, 02 | 01 | done |
| [10](step_10.md) | code | `resolve_paths` stage 1 | 01, 02, 06, 09 | 01 | done |
| [11](step_11.md) | code | `resolve_paths` stages 2 and 3 | 01, 10 | 01 | done |
| [12](step_12.md) | code | `CallObserver`, `CallTracker`, counters, and `<call_id>` | 01, 09, 10, 11 | 01 | done |

## Stage 1: path to milestone M1 ([stage_1_instance_a.md](stage_1_instance_a.md))

| Step | Type | Title | Prerequisites | Gate | Status |
|---|---|---|---|---|---|
| [13](step_13.md) | gate | Specification gate: rank-log record format and `RankInput` JSON form | - | - | done |
| [14](step_14.md) | code | Strict JSON helper, `weights_only_env`, and `RankInput` | 01, 02, 13 | 01, 13 | done |
| [15](step_15.md) | code | Rank-log writer and process exit helpers | 01, 02, 13, 14 | 01, 13 | done |
| [16](step_16.md) | code | Device helpers and CPU mode | 01, 02, 13 | 01, 13 | done |
| [17](step_17.md) | gate | Specification gate: data-file format, and rank start in harness tests | 01, 03 | - | done |
| [18](step_18.md) | code | `data_files.py`: tensor filter and walks | 01, 02, 17 | 01, 17 | done |
| [19](step_19.md) | code | `data_files.py`: save of the inputs and the outputs (best case) | 01, 17, 18 | 01, 17 | done |
| [20](step_20.md) | code | `data_files.py`: reads and comparison of the outputs | 01, 14, 16, 17, 18, 19 | 01, 17 | done |
| [21](step_21.md) | code | xDiT runner adapter and factory loader | 01, 02, 17 | 01, 17 | done |
| [22](step_22.md) | test | Minimal fake runner | 01, 16, 17, 21 | 01, 17 | done |
| [23](step_23.md) | gate | Specification gate: extension-point contract | 01, 03, 04 | - | done |
| [24](step_24.md) | code | `ExtensionPoints` base class | 07, 14, 23 | 23 | done |
| [25](step_25.md) | code | `phase=run` capture | 01, 02, 10, 11, 12, 13, 14, 15, 16, 17, 19, 23, 24 | 01, 13, 17, 23 | pending |
| [26](step_26.md) | code | `phase=after_run` | 07, 13, 15, 23, 24, 25 | 13, 23 | pending |
| [27](step_27.md) | code | `phase=replay` | 02, 12, 13, 15, 16, 17, 19, 20, 23, 24, 25 | 13, 17, 23 | pending |
| [28](step_28.md) | code | Rank entrypoint `harness/instance_rank.py` | 01, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27 | 01, 13, 17, 23 | pending |
| [29](step_29.md) | code | torchrun command builder and milestone driver | 01, 05, 08, 13, 14, 22, 23, 28 (driver run), 53 (must be done before this step can start) | 01, 13, 23 | pending |
| [30](step_30.md) | test | A on the fake runner: several ranks, best case | 01, 13, 17, 22, 23, 28, 29 | 01, 13, 17, 23 | pending |
| [31](step_31.md) | milestone | Milestone M1: A on Wan2.2 | 01, 03, 23, 28, 29, 30 | 01, 23 | pending |

## Stage 2: path to milestone M2 (instance B) ([stage_2_instance_b.md](stage_2_instance_b.md))

| Step | Type | Title | Prerequisites | Gate | Status |
|---|---|---|---|---|---|
| [32](step_32.md) | gate | Specification gate: contract of B | 04 | - | pending |
| [33](step_33.md) | code | Layer-3 forced settings of B (pytest side) | 01, 05, 08, 32 | 01, 32 | pending |
| [34](step_34.md) | code | `InstanceB` process setup (rank side) | 01, 14, 17, 23, 24, 28, 32 | 01, 17, 23, 32 | pending |
| [35](step_35.md) | code | `InstanceB` weight cast ([requirements_IB.md](../requirements_IB.md): IB20) | 01, 23, 32, 34 | 01, 23, 32 | pending |
| [36](step_36.md) | gate | Specification gate: contract of the rank-log reader | 13, 23 (E36.6, Q41.1), 32 (E36.6) | - | pending |
| [37](step_37.md) | code | Rank-log reader, record model, tail and append helper | 01, 02, 13, 14, 15, 36 | 01, 13, 36 | pending |
| [38](step_38.md) | code | `InstanceB` RL80 and RL120 hooks | 01, 02, 07, 34, 36, 37 | 01, 36 | pending |
| [39](step_39.md) | code | `InstanceB.cast_inputs_of_a()` | 01, 17, 18, 32, 34, 35, 36 | 01, 17, 32, 36 | pending |
| [40](step_40.md) | test | Test: A, then B, on the fake runner | 01, 17, 22, 23, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 39 | 01, 17, 23, 32, 36 | pending |
| [41](step_41.md) | milestone | Milestone M2: B on Wan2.2 | 01, 04, 31, 32, 36, 40 | 01, 32, 36 | pending |

## Stage 3: hardening of the rank program ([stage_3_rank_hardening.md](stage_3_rank_hardening.md))

| Step | Type | Title | Prerequisites | Gate | Status |
|---|---|---|---|---|---|
| [42](step_42.md) | gate | Specification gate: support checks | 04, 17, 23, 32 | - | pending |
| [43](step_43.md) | code | Support checks, their calls in the rank program, and IB80 | 01, 05, 17, 21, 22, 23, 24, 28, 30, 34, 42 | 01, 17, 23, 42 | pending |
| [44](step_44.md) | code | Overlapping and multi-dtype storages ([requirements_FD.md](../requirements_FD.md): FD30.5) and alignment warnings (FD30.4) | 13, 16, 17, 18, 19, 20, 27, 39, 42 | 13, 17, 42 | pending |
| [45](step_45.md) | code | Dtype audit of B (IB30) | 24, 25, 27, 32, 34, 35, 42 | 32, 42 | pending |
| [46](step_46.md) | gate | Specification gate: harness test contract | 01, 03, 04, 17, 32, 36, 42 | - | pending |
| [47](step_47.md) | test | Fake runner: fault injection | 01, 16, 17, 22, 30, 32, 40, 46 | 01, 17, 32, 46 | pending |
| [48](step_48.md) | test | Rank program of A on several ranks: failure paths | 01, 17, 28, 29, 30, 37, 42, 43, 44, 46, 47 | 01, 17, 42, 46 | pending |
| [49](step_49.md) | test | Rank tests that are specific to B | 01, 17, 32, 33, 36, 40, 42, 43, 45, 46, 47 | 01, 17, 32, 36, 42, 46 | pending |
| [50](step_50.md) | test | Data-file tests that need a GPU | 01, 17, 19, 20, 44 (if Q50.1), 46 | 01, 17, 46 | pending |
| [51](step_51.md) | code | xDiT changes (conditional, [requirements_HL.md](../requirements_HL.md): HL90) | 03, 04, 31, 32, 41, 46 | 32, 46 | pending |

## Stage 4: launcher ([stage_4_launcher.md](stage_4_launcher.md))

| Step | Type | Title | Prerequisites | Gate | Status |
|---|---|---|---|---|---|
| [52](step_52.md) | gate | Specification gate: launcher contract | - | - | pending |
| [53](step_53.md) | code | `terminal.py`: port of the prototype with its tests | 01, 02 | 01 | pending |
| [54](step_54.md) | code | `terminal.py`: adaptations | 29, 52, 53 | 52 | pending |
| [55](step_55.md) | code | Launcher pre-flight checks and environment | 05, 13, 14, 23, 29, 32, 37 (if E32.5), 52 | 13, 23, 32, 52 | pending |
| [56](step_56.md) | code | Deadline monitor ([requirements_TD.md](../requirements_TD.md): TD100, RL70) | 02, 36, 37, 52 | 36, 52 | pending |
| [57](step_57.md) | code | Post-instance log processor (RL10, TD120, TD125, TD150) | 02, 13, 15, 36, 37, 52 | 13, 36, 52 | pending |
| [58](step_58.md) | code | Launcher entrypoint | 01, 13, 15, 23, 29, 52, 53, 54, 55, 56, 57 | 01, 13, 23, 52 | pending |
| [59](step_59.md) | test | Launcher tests: crash, hang, deadline, barriers | 01, 17, 28, 33, 39, 43, 46, 47, 52, 58 | 01, 17, 46, 52 | pending |
| [60](step_60.md) | test | Launcher tests: environment guards, `$` round trip, unsupported | 01, 17, 22, 28, 33, 34, 43, 46, 52, 55, 58 | 01, 17, 46, 52 | pending |
| [61](step_61.md) | milestone | Milestone M3: the launcher runs A, then B, on Wan2.2 | 01 (if Q61.1), 41, 51, 52, 54, 58, 59, 60 | 01 (if Q61.1), 52 | pending |

## Stage 5: test definition ([stage_5_test_definition.md](stage_5_test_definition.md))

| Step | Type | Title | Prerequisites | Gate | Status |
|---|---|---|---|---|---|
| [62](step_62.md) | gate | Specification gate: pytest contract | 01, 36 | - | pending |
| [63](step_63.md) | code | Configuration types and parameter validation | 01, 02, 32, 52, 62 | 01, 32, 52, 62 | pending |
| [64](step_64.md) | code | TD70 registry, `@configuration`, and the lazy exports of `harness/__init__.py` | 01, 02, 06, 08, 62, 63 | 01, 62 | pending |

## Stage 6: statuses, checks, metrics ([stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md))

| Step | Type | Title | Prerequisites | Gate | Status |
|---|---|---|---|---|---|
| [65](step_65.md) | gate | Specification gate: outcome and metrics contract | 13, 36, 62 | - | pending |
| [66](step_66.md) | code | [requirements_HLS.md](../requirements_HLS.md): HLS17 transition validator and log aggregate | 36, 37, 65 | 36, 65 | pending |
| [67](step_67.md) | code | Outcome resolver ([requirements_PM.md](../requirements_PM.md): PM10-PM50, PM70-PM95) | 62, 65, 66 | 62, 65 | pending |
| [68](step_68.md) | test | Status-permutation tests | 37, 46, 62, 65, 66, 67 | 46, 62, 65 | pending |
| [69](step_69.md) | code | Metric computation, NaN and Inf guards, and the [requirements_TM.md](../requirements_TM.md): TM20 difference | 63, 65 | 65 | pending |
| [70](step_70.md) | code | Metrics file writer (TM60, TM70) | 02, 13, 14, 65 | 13, 65 | pending |
| [71](step_71.md) | code | Check runner with `pytest-check` | 19, 20, 65, 67, 69, 70 | 65 | pending |
| [72](step_72.md) | code | Pass caching ([requirements_PI.md](../requirements_PI.md): PI30) | 13, 36, 37, 65, 66, 71 | 13, 36, 65 | pending |

## Stage 7: pytest integration ([stage_7_pytest_integration.md](stage_7_pytest_integration.md))

| Step | Type | Title | Prerequisites | Gate | Status |
|---|---|---|---|---|---|
| [73](step_73.md) | gate | Specification gate: single-step questions of the pytest integration | 62 | - | pending |
| [74](step_74.md) | code | Plugin, command-line options, hooks and the session fixture | 01, 02, 36, 37, 62, 64, 66, 73 | 01, 36, 62, 73 | pending |
| [75](step_75.md) | code | Console writer and case selection (port of the prototype `harness.py`) | 01, 54, 62, 74 | 01, 62 | pending |
| [76](step_76.md) | code | Configuration fixture | 01, 08, 17 (tests), 22 (tests), 29, 32, 33, 36, 37, 46 (tests), 52, 58, 62, 63, 64, 65, 66, 73, 74, 75 | 01, 17 (tests), 32, 36, 46 (tests), 52, 62, 65, 73 | pending |
| [77](step_77.md) | code | Case fixture and `test_c` wiring | 01, 17 (tests), 22 (tests), 46 (tests), 62, 64, 65, 66, 67, 71, 72, 74, 76 | 01, 17 (tests), 46 (tests), 62, 65 | pending |
| [78](step_78.md) | test | `pytester` workflow tests | 01, 17, 22, 46, 47, 58, 62, 65, 74, 75, 76, 77 | 01, 17, 46, 62, 65 | pending |
| [79](step_79.md) | test | `pytester` fault scenarios | 01, 17, 46, 47, 52, 58, 62, 65, 77, 78 | 01, 17, 46, 52, 62, 65 | pending |

## Stage 8: Wan2.2 module and closure ([stage_8_wan22_and_closure.md](stage_8_wan22_and_closure.md))

| Step | Type | Title | Prerequisites | Gate | Status |
|---|---|---|---|---|---|
| [80](step_80.md) | gate | Specification gate: Wan2.2 module and closure | 61 (Q83.2-Q83.4) | - | pending |
| [81](step_81.md) | code | Test module `test_c_wan22_i2v.py` and the collect-only check | 62, 63, 64, 74, 77, 80 | 62, 80 | pending |
| [82](step_82.md) | test | GPU test of the alignment | 01, 16, 19, 20, 44, 46, 80 | 01, 46, 80 | pending |
| [83](step_83.md) | milestone | Milestone M4: full pytest run on Wan2.2 | 46, 61, 74, 75, 76, 77, 78, 79, 80, 81 | 46, 80 | pending |
| [84](step_84.md) | doc | Limitations document (HL70) and documentation of the content identifiers (TD75.4) | 17, 32, 42, 52, 80, 83 | 17, 32, 42, 52, 80 | pending |
| [85](step_85.md) | test | Closure check | 01-84 | 46, 80 | pending |
