# xDiT component test harness: implementation plan

This document is the master implementation plan for version 1 of the xDiT component test harness. It breaks the
work into 85 steps in 9 stage files under [plan/](plan/). The step number is the execution order. An implementing
agent reads this file, the stage file of the active step, and the specification sections that the step
references.

The order of the stages serves one goal first: instance A and then instance B must run the capture, the reads of
the data files and the replays on a real model as early as possible, for the best case only (milestones M1 and M2).
[index.md](index.md) section 2.1.1 requires that version 1 validates these assumptions first. The launcher, the
failure paths, the statuses, the metrics and the pytest integration follow.

## 1. Source-of-truth rules

1. **Authoritative documents**, in priority order:
   1. Requirements: [requirements.md](requirements.md) and
      [requirements_appendix_a.md](requirements_appendix_a.md).
   2. Up-to-date specification files: [index.md](index.md), [test_definition.md](test_definition.md),
      [component_paths.md](component_paths.md), and [instance_a.md](instance_a.md).
   3. Evidence and notes: [_facts/index.md](_facts/index.md),
      [future_work/ci_refactoring.md](future_work/ci_refactoring.md), and [spec_update.md](../spec_update.md).
   4. Locations that a gate step recorded in its location table (section 3.3.4). Such a location is authoritative
      even if its file is in the list of item 3.
2. **Design basis.** [pytest_integration.md](pytest_integration.md), [prototype_changes.md](prototype_changes.md),
   [processes.md](processes.md) and the prototype
   [_prototypes/pytest_integration/](../_prototypes/pytest_integration/) describe how the harness integrates pytest
   and how it starts and manages the instance processes. They apply, with adaptation, unless a document of item 1
   differs.
   1. Known conflicts, where item 1 applies:
      1. `make_test` and module scope: TD10 and TD40 require the `@configuration` decorator and class scope.
      2. The lock and the marker file: PI60 applies.
      3. "Instance status CLEAN": TD115 applies.
      4. `record_property`: the documents of item 1 do not use it.
   2. Where the design basis is silent, or conflicts with item 1 in another way, the point is a question for a
      gate step.
3. **Outdated specification files.** [instance_b.md](instance_b.md), [checks.md](checks.md),
   [statuses.md](statuses.md), [files.md](files.md), [unsupported.md](unsupported.md) and
   [xdit_changes.md](xdit_changes.md) are non-binding hints. Where they conflict with item 1 or item 2, they do not
   apply. Do not treat contradictions with these files as blockers under [AGENTS.md](../AGENTS.md).
4. **No guessing.** This plan does not invent schemas, field names, content identifiers, defaults or messages
   that the documents of items 1 and 2 do not define. Each open point is an item of a gate step (section 3.3).
5. **File path marks.**
   1. **(mandated)**: the requirements or an up-to-date specification file fix the path.
   2. **(design basis)**: a design-basis document gives the path.
   3. **(suggested)**: every other path. The implementing agent can change a suggested name if a cleaner layout
      shows, and keeps all mandated paths and public APIs exact.

## 2. Global engineering invariants

1. **Import isolation** ([test_definition.md](test_definition.md) section 1.3 and 1.8;
   [instance_a.md](instance_a.md) section 2.3.3 and 2.3.4):
   1. `harness/__init__.py` imports no harness module, `torch`, `xfuser`, or `pytest` at module level. It exports
      the public names lazily through PEP 562 `__getattr__` (Step 64).
   2. Collection-time modules (configuration decorator, path parser, naming, CI-shared helpers) import no `torch`
      and no `xfuser` at module level.
   3. Rank modules that run before `process_setup()` (`instance_rank.py`, `rank_input.py`, `extension_points.py`,
      `instance_b.py`, `rank_log.py`, `support.py`, `replay_lists.py`, `weights_only_env.py`, the strict JSON
      module and the rank-log reader module) import no `torch` and no `xfuser` at module level.
   4. Benchmark-reusable modules (`component_paths.py`, `call_tracking.py`, `xdit_runner.py`, `support.py`,
      `data_files.py`, `device.py`, `weights_only_env.py`) use neither rank logs nor `pytest` (HL100).
2. **Strict JSON (HL160).** All JSON that the harness owns is written with `allow_nan=False`. The string form of
   non-finite floats (`"NaN"`, `"Infinity"`, `"-Infinity"`) applies only to float-typed metric value fields in TM70
   metrics files. Code shared with CI keeps the behavior of its [run.py](../../../../.ci/run.py) counterpart.
3. **CI-shared code.** Duplicates of [run.py](../../../../.ci/run.py) code stay isolated in one module
   (`harness/ci_shared.py`, the name that [future_work/ci_refactoring.md](future_work/ci_refactoring.md)
   section 1.4 uses), or carry a mark where they must live in another module. Each carries a docstring or comment that names the
   `run.py` counterpart and the section of [future_work/ci_refactoring.md](future_work/ci_refactoring.md), and says
   that the code is shared with CI and is a subject of refactoring.
4. **Packaging and harness tests (HL140).** The import mechanism of the `harness` package, the location of the
   harness tests, and the names of the harness modules that pytest must not collect are shared entities of Step 01.
   A harness module must not match the pytest file patterns `test_*.py` and `*_test.py`
   ([_facts/pytest-sibling-package-import.md](_facts/pytest-sibling-package-import.md)). Harness tests run on CPU
   unless a behavior needs a GPU. The unit tests of a module are written in the step of the module.
5. **One rank-log model.** Only Step 15 writes rank-log records from a rank, and only Step 37 reads rank logs,
   folds statuses and appends records after a rank ended. No other harness module has its own line decoder,
   HLS16 status table, fold or rule for N ([index.md](index.md) section 2.1.6). Test code of a step before
   Step 37 can decode rank-log lines for its assertions.
6. **No unnecessary restrictions.** A step adds no restriction beyond the requirements, the up-to-date
   specification and real implementation needs. A restriction that the implementation needs has a written
   rationale.
7. **Step size.** A step targets about 150 non-blank, non-comment production code lines (docstrings, comments and
   tests excluded). This is not a hard limit: a cohesive procedure stays in one step, and the tracker shows
   its estimate.

## 3. Step types and workflow

### 3.1 Step types

1. `code`: production code with its unit tests.
2. `test`: test code only (fake runner, integration tests, checks). Exception: Step 40 also extends the milestone
   driver of Step 29.
3. `gate`: a specification gate (section 3.3). It contains no coding.
4. `spike`: a small throwaway script on the real model that answers questions for gate steps (section 3.5).
5. `milestone`: a run of the real harness code on the real model (section 3.5).
6. `doc`: user documentation.

### 3.2 Workflow for each step

1. **Pick the next step.** Take the earliest step in section 4 whose status is `pending`, whose prerequisite steps
   other than gate steps are all `done`, and which no gate step blocks (section 3.3.5). Gate steps can run ahead
   of the code (section 3.3.6).
2. **Read minimally.** Open the stage file of the step, the sections under its **Authoritative references**, the
   location tables of the gate steps in its prerequisites, and the modules that it integrates with.
3. **Start without open questions.** A step has the answers to its single-step questions in its text
   (section 3.3.4.4). If an answer or the location of a shared entity that the step uses is missing, the step is
   blocked (section 3.3.5).
4. **New unspecified detail.** If the implementing agent meets a detail that no document of section 1 defines, it
   asks the user before it writes code for that detail. If more than one step uses the answer, the answer goes
   into the specification first, with the procedure of section 3.3.
5. **Implement and test.** Set the status to `in_progress`, implement the code and the required tests, and run the
   verification command of the step.
6. **Review loop** (`code`, `test` and `doc` steps). Set the status to `in_review` and hand over to the reviewer
   with the step number, the changed files, the decisions that the user confirmed, and the test results. The
   reviewer verifies each item of the reviewer checklist against the authoritative references. Repeat until the
   reviewer approves.
7. **Complete.** Set the status to `done` and continue with the next ready step.
8. **Document edits.** Each status edit in this file, and each other edit of a plan or specification document, is
   a protected document modification ([AGENTS.md](../AGENTS.md)). It is part of the modification plan that the
   user approves for the step.

### 3.3 Specification gates

1. **Purpose.** Everything that must be coherent across steps is defined in the specification before the first
   step that uses it. A gate step lists these things and the open questions of the steps that it covers.
2. **Shared entities.** A shared entity is a thing that more than one step uses, or that the specification must
   state, and that the documents of section 1 do not define completely (for example a record format or a function
   contract). Each shared entity
   must be defined in the specification file that owns it. The gate step names a candidate file; the user decides.
3. **Single-step questions.** A gate step also holds the open questions that one step answers in its text, for
   each step up to the next gate step. Another step that needs such an answer names the question in its
   prerequisites and reads the answer in that step.
4. **Procedure.**
   1. The agent that runs the gate step compares each shared entity with the documents of section 1.
   2. It shows the user the exact list of what is not defined, and the single-step questions. Then it stops.
   3. The user has the specification updated in a specification session, and answers the single-step questions.
   4. The agent checks again. For each shared entity it writes the file and section of the definition into the
      location table of the gate step. It writes each answer of a single-step question into the step that uses
      it: item 5 of a `code`, `test` or `doc` step, item 8 of a `spike` or `milestone` step.
   5. The gate step is `done` when every shared entity has a location and every single-step question has an
      answer.
5. **Blocking.** A step is blocked only by the shared entities and the single-step questions that it uses: it
   waits until the gate step holds the location of each such entity and the step holds the answer to each such
   question. The agent does not code a provisional answer.
6. **Running ahead.** A gate step depends only on the steps in its prerequisites. At the start of a stage, the
   implementing agent shows the user the gate steps of that stage and of the next stage, so that the
   specification work can run before the code needs it.

### 3.4 Changes of earlier decisions

1. A part that a later step implements is designed so that it does not change an interface of an earlier step,
   where that is possible.
2. A change of an earlier decision is the decision of the user only. The agent reports the problem and a
   suggestion, with all effects of the change on the requirements, the specification, this plan and the code
   already written.
3. After the user decides, one change updates all of them, so that all are consistent and correct, and the work
   continues without repairs.

### 3.5 Spikes and milestones

1. Each run on the real model uses `/opt/brr/brr run --gpus 8 -- ...` and needs the permission of the user each
   time.
2. Each run command has a plain timeout. Before Step 61 no launcher enforces the deadlines; in Steps 61 and 83 the
   timeout bounds the launcher under test and the pytest process.
3. Results that other sessions can reuse go to the facts database ([_facts/](_facts/)), by its `_rules.md`.
4. If a run shows that xDiT source code must change, the agent stops and asks the user (HL90). Step 51 holds the
   approved changes.
5. Milestones:
   1. **M1 (Step 31):** each rank of A dumps the calls, reads them back, replays them, and writes a fidelity status
      and `finished=true`.
   2. **M2 (Step 41):** each rank of B does the same, and also replays the inputs of A to REPLAYED.
   3. **M3 (Step 61):** the launcher runs A, then B.
   4. **M4 (Step 83):** the full pytest run of `test_c_wan22_i2v.py`.

## 4. Master step tracker

Status values: `pending`, `in_progress`, `in_review`, `done`. "Est. code" counts non-blank, non-comment production
code lines (tests excluded). "Prerequisites" lists step numbers; a condition in parentheses limits a
prerequisite, and the step text gives the entities and questions that the step uses. "Gate" names the gate steps
that hold the shared entities and the single-step questions that the step uses.

### 4.1 Stage 0: foundation and discovery ([stage_0_foundation_and_discovery.md](plan/stage_0_foundation_and_discovery.md))

| Step | Type | Title | Target files | Est. code | Prerequisites | Gate | Status |
|---|---|---|---|---|---|---|---|
| 01 | gate | Specification gate: packaging, and the single-step questions of Steps 02-12 | - | - | - | - | pending |
| 02 | code | Package skeleton, `conftest.py`, and the names of Appendix A | `harness/__init__.py` (mandated), `conftest.py` (design basis), `harness/names.py` (suggested) | 125 | 01 | 01 | pending |
| 03 | spike | Spike A on Wan2.2 | - | - | 01 | 01 | pending |
| 04 | spike | Spike B on Wan2.2 | - | - | 01, 03 | 01 | pending |
| 05 | code | CI-shared YAML reader and flag builders | `harness/ci_shared.py` (suggested) | 80-90 | 01, 02 | 01 | pending |
| 06 | code | Component path syntax parser | `harness/component_paths.py` (mandated) | 110 | 01, 02 | 01 | pending |
| 07 | code | Pure RL80 replay-list functions | `harness/replay_lists.py` (mandated) | 130 | 01, 02 | 01 | pending |
| 08 | code | Merged xDiT settings and layer-2 forced settings | `harness/settings.py` (suggested) | 120-130 | 01, 02, 05 | 01 | pending |
| 09 | code | Call interception mechanisms | `harness/call_tracking.py` (mandated) | 135-150 | 01, 02 | 01 | pending |
| 10 | code | `resolve_paths` stage 1 | `harness/call_tracking.py` (mandated) | 110-125 | 01, 02, 06, 09 | 01 | pending |
| 11 | code | `resolve_paths` stages 2 and 3 | `harness/call_tracking.py` (mandated) | 55-65 | 01, 10 | 01 | pending |
| 12 | code | `CallObserver`, `CallTracker`, counters, and `<call_id>` | `harness/call_tracking.py` (mandated) | 135-150 | 01, 09, 10, 11 | 01 | pending |

### 4.2 Stage 1: path to milestone M1 ([stage_1_instance_a.md](plan/stage_1_instance_a.md))

| Step | Type | Title | Target files | Est. code | Prerequisites | Gate | Status |
|---|---|---|---|---|---|---|---|
| 13 | gate | Specification gate: rank-log record format and `RankInput` JSON form | - | - | - | - | pending |
| 14 | code | Strict JSON helper, `weights_only_env`, and `RankInput` | `harness/json_codec.py` (suggested), `harness/weights_only_env.py` (mandated), `harness/rank_input.py` (mandated) | 120 | 01, 02, 13 | 01, 13 | pending |
| 15 | code | Rank-log writer and process exit helpers | `harness/rank_log.py` (mandated) | 105 | 01, 02, 13, 14 | 01, 13 | pending |
| 16 | code | Device helpers and CPU mode | `harness/device.py` (mandated) | 60 | 01, 02, 13 | 01, 13 | pending |
| 17 | gate | Specification gate: data-file format, and rank start in harness tests | - | - | 01, 03 | - | pending |
| 18 | code | `data_files.py`: tensor filter and walks | `harness/data_files.py` (mandated) | 140-180 | 01, 02, 17 | 01, 17 | pending |
| 19 | code | `data_files.py`: save of the inputs and the outputs (best case) | `harness/data_files.py` (mandated) | 100 | 01, 17, 18 | 01, 17 | pending |
| 20 | code | `data_files.py`: reads and comparison of the outputs | `harness/data_files.py` (mandated) | 125 | 01, 14, 16, 17, 18, 19 | 01, 17 | pending |
| 21 | code | xDiT runner adapter and factory loader | `harness/xdit_runner.py` (mandated) | 60 | 01, 02, 17 | 01, 17 | pending |
| 22 | test | Minimal fake runner | - | 0 (test) | 01, 16, 17, 21 | 01, 17 | pending |
| 23 | gate | Specification gate: extension-point contract | - | - | 01, 03, 04 | - | pending |
| 24 | code | `ExtensionPoints` base class | `harness/extension_points.py` (mandated), `harness/support.py` (mandated; if E23.2) | 60 | 07, 14, 23 | 23 | pending |
| 25 | code | `phase=run` capture | `harness/capture.py` (mandated) | 160 | 01, 02, 10, 11, 12, 13, 15, 16, 17, 19, 23, 24 | 01, 13, 17, 23 | pending |
| 26 | code | `phase=after_run` | `harness/after_run.py` (mandated) | 60 | 07, 13, 15, 23, 24, 25 | 13, 23 | pending |
| 27 | code | `phase=replay` | `harness/replay.py` (mandated) | 160 | 02, 12, 13, 15, 16, 17, 19, 20, 23, 24, 25 | 13, 17, 23 | pending |
| 28 | code | Rank entrypoint `harness/instance_rank.py` | `harness/instance_rank.py` (mandated) | 125 | 01, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27 | 01, 13, 17, 23 | pending |
| 29 | code | torchrun command builder and milestone driver | `harness/torchrun_command.py` (suggested), `<driver file>` (suggested; location and name from E01.4) | 120 | 01, 05, 08, 13, 14, 23, 28 (driver run) | 01, 13, 23 | pending |
| 30 | test | A on the fake runner: several ranks, best case | - | 0 (test) | 01, 13, 17, 22, 23, 28, 29 | 01, 13, 17, 23 | pending |
| 31 | milestone | Milestone M1: A on Wan2.2 | - | - | 01, 03, 23, 28, 29, 30 | 01, 23 | pending |

### 4.3 Stage 2: path to milestone M2 (instance B) ([stage_2_instance_b.md](plan/stage_2_instance_b.md))

| Step | Type | Title | Target files | Est. code | Prerequisites | Gate | Status |
|---|---|---|---|---|---|---|---|
| 32 | gate | Specification gate: contract of B | - | - | 04 | - | pending |
| 33 | code | Layer-3 forced settings of B (pytest side) | `harness/settings.py` (suggested) | 70 | 01, 05, 08, 32 | 01, 32 | pending |
| 34 | code | `InstanceB` process setup (rank side) | `harness/instance_b.py` (mandated), `harness/instance_rank.py` (mandated) | 60 | 01, 14, 17, 23, 24, 28, 32 | 01, 17, 23, 32 | pending |
| 35 | code | `InstanceB` weight cast (IB20) | `harness/instance_b.py` (mandated), `<mantissa helper module>` (suggested; if E32.4) | 65 | 01, 23, 32, 34 | 01, 23, 32 | pending |
| 36 | gate | Specification gate: contract of the rank-log reader | - | - | 13 | - | pending |
| 37 | code | Rank-log reader, record model, tail and append helper | `harness/rank_log_reader.py` (suggested), `harness/rank_log_model.py` (suggested), `harness/rank_log.py` (mandated; if Step 37.6.4.3) | 170 | 01, 02, 13, 14, 15, 36 | 01, 13, 36 | pending |
| 38 | code | `InstanceB` RL80 and RL120 hooks | `harness/instance_b.py` (mandated) | 70 | 01, 02, 07, 34, 36, 37 | 01, 36 | pending |
| 39 | code | `InstanceB.cast_inputs_of_a()` | `harness/instance_b.py` (mandated), `harness/data_files.py` (mandated; if E17.6) | 95-135 | 01, 17, 18, 32, 34, 35, 36 | 01, 17, 32, 36 | pending |
| 40 | test | Test: A, then B, on the fake runner | - | 0 (test) | 01, 17, 22, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 39 | 01, 17, 32, 36 | pending |
| 41 | milestone | Milestone M2: B on Wan2.2 | - | - | 01, 04, 31, 32, 36, 40 | 01, 32, 36 | pending |

### 4.4 Stage 3: hardening of the rank program ([stage_3_rank_hardening.md](plan/stage_3_rank_hardening.md))

| Step | Type | Title | Target files | Est. code | Prerequisites | Gate | Status |
|---|---|---|---|---|---|---|---|
| 42 | gate | Specification gate: support checks | - | - | 04, 17, 23, 32 | - | pending |
| 43 | code | Support checks, their calls in the rank program, and IB80 | `harness/support.py` (mandated), `harness/xdit_runner.py` (mandated), `harness/instance_rank.py` (mandated), `harness/instance_b.py` (mandated) | 165 | 01, 05, 17, 21, 22, 23, 24, 28, 30, 32, 34, 42 | 01, 17, 23, 32, 42 | pending |
| 44 | code | Overlapping and multi-dtype storages (FD30.5) and alignment warnings (FD30.4) | `harness/data_files.py` (mandated), `harness/replay.py` (mandated; if Q20.1 option 2) | 110-150 | 13, 16, 17, 18, 19, 20, 27, 39, 42 | 13, 17, 42 | pending |
| 45 | code | Dtype audit of B (IB30) | `harness/instance_b.py` (mandated) | 60 | 24, 32, 34, 35, 42 | 32, 42 | pending |
| 46 | gate | Specification gate: harness test contract | - | - | 01, 03, 04, 17, 32, 36, 42 | - | pending |
| 47 | test | Fake runner: fault injection | - | 0 (test) | 01, 16, 17, 22, 30, 32, 40, 46 | 01, 17, 32, 46 | pending |
| 48 | test | Rank program of A on several ranks: failure paths | - | 0 (test) | 01, 17, 30, 37, 42, 43, 44, 46, 47 | 01, 17, 42, 46 | pending |
| 49 | test | Rank tests that are specific to B | - | 0 (test) | 01, 17, 32, 33, 40, 42, 43, 45, 46, 47 | 01, 17, 32, 42, 46 | pending |
| 50 | test | Data-file tests that need a GPU | - | 0 (test) | 01, 17, 19, 20, 44 (if Q50.1), 46 | 01, 17, 46 | pending |
| 51 | code | xDiT changes (conditional, HL90) | files of `xfuser/` that an approved change names | 0 | 03, 04, 31, 32, 41, 46 | 32, 46 | pending |

### 4.5 Stage 4: launcher ([stage_4_launcher.md](plan/stage_4_launcher.md))

| Step | Type | Title | Target files | Est. code | Prerequisites | Gate | Status |
|---|---|---|---|---|---|---|---|
| 52 | gate | Specification gate: launcher contract | - | - | - | - | pending |
| 53 | code | `terminal.py`: port of the prototype with its tests | `harness/terminal.py` (suggested) | 218 | 01, 02 | 01 | pending |
| 54 | code | `terminal.py`: adaptations | `harness/terminal.py` (suggested) | 0-80 | 52, 53 | 52 | pending |
| 55 | code | Launcher pre-flight checks and environment | `harness/launcher_preflight.py` (suggested) | 125 | 05, 13, 14, 23, 29, 32, 37 (if E32.5), 52 | 13, 23, 32, 52 | pending |
| 56 | code | Deadline monitor (TD100, RL70) | `harness/deadline_monitor.py` (suggested) | 110 | 02, 36, 37, 52 | 36, 52 | pending |
| 57 | code | Post-instance log processor (RL10, TD120, TD125, TD150) | `harness/post_run.py` (suggested) | 120 | 02, 13, 15, 36, 37, 52 | 13, 36, 52 | pending |
| 58 | code | Launcher entrypoint | `harness/launcher.py` (design basis) | 140-155 | 01, 13, 15, 23, 29, 52, 53, 54, 55, 56, 57 | 01, 13, 23, 52 | pending |
| 59 | test | Launcher tests: crash, hang, deadline, barriers | - | 0 (test) | 01, 17, 28, 33, 39, 43, 46, 47, 52, 58 | 01, 17, 46, 52 | pending |
| 60 | test | Launcher tests: environment guards, `$` round trip, unsupported | - | 0 (test) | 01, 17, 22, 28, 33, 34, 43, 46, 52, 55, 58 | 01, 17, 46, 52 | pending |
| 61 | milestone | Milestone M3: the launcher runs A, then B, on Wan2.2 | - | - | 01 (if Q61.1), 41, 51, 52, 54, 58, 59, 60 | 01 (if Q61.1), 52 | pending |

### 4.6 Stage 5: test definition ([stage_5_test_definition.md](plan/stage_5_test_definition.md))

| Step | Type | Title | Target files | Est. code | Prerequisites | Gate | Status |
|---|---|---|---|---|---|---|---|
| 62 | gate | Specification gate: pytest contract | - | - | 01, 36 | - | pending |
| 63 | code | Configuration types and parameter validation | `harness/config_types.py` (suggested) | 135-150 | 01, 02, 32, 52, 62 | 01, 32, 52, 62 | pending |
| 64 | code | TD70 registry, `@configuration`, and the lazy exports of `harness/__init__.py` | `harness/<decorator module>.py` (suggested; name from E01.3), `harness/__init__.py` (mandated) | 150-170 | 01, 02, 06, 08, 62, 63 | 01, 62 | pending |

### 4.7 Stage 6: statuses, checks, metrics ([stage_6_statuses_checks_metrics.md](plan/stage_6_statuses_checks_metrics.md))

| Step | Type | Title | Target files | Est. code | Prerequisites | Gate | Status |
|---|---|---|---|---|---|---|---|
| 65 | gate | Specification gate: outcome and metrics contract | - | - | 13, 36, 62 | - | pending |
| 66 | code | HLS17 transition validator and log aggregate | `harness/statuses.py` (suggested) | 130 | 36, 37, 65 | 36, 65 | pending |
| 67 | code | Outcome resolver (PM10-PM50, PM70-PM90) | `harness/statuses.py` (suggested) | 160 | 62, 65, 66 | 62, 65 | pending |
| 68 | test | Status-permutation tests | - | 0 (test) | 37, 46, 62, 65, 66, 67 | 46, 62, 65 | pending |
| 69 | code | Metric computation, NaN and Inf guards, and the TM20 difference | `harness/checks.py` (suggested) | 130 | 63, 65 | 65 | pending |
| 70 | code | Metrics file writer (TM60, TM70) | `harness/metrics.py` (suggested) | 110 | 02, 13, 14, 65 | 13, 65 | pending |
| 71 | code | Check runner with `pytest-check` | `harness/checks.py` (suggested) | 115 | 19, 20, 65, 67, 69, 70 | 65 | pending |
| 72 | code | Pass caching (PI30) | `harness/checks.py` (suggested) | 55 | 13, 36, 37, 65, 66, 71 | 13, 36, 65 | pending |

### 4.8 Stage 7: pytest integration ([stage_7_pytest_integration.md](plan/stage_7_pytest_integration.md))

| Step | Type | Title | Target files | Est. code | Prerequisites | Gate | Status |
|---|---|---|---|---|---|---|---|
| 73 | gate | Specification gate: single-step questions of the pytest integration | - | - | 62 | - | pending |
| 74 | code | Plugin, command-line options, hooks and the session fixture | `harness/plugin.py` (suggested), `conftest.py` (design basis) | 120 | 01, 02, 36, 37, 62, 64, 66, 73 | 01, 36, 62, 73 | pending |
| 75 | code | Console writer and case selection (port of the prototype `harness.py`) | `harness/console.py` (suggested) | 50 | 01, 54, 62, 74 | 01, 62 | pending |
| 76 | code | Configuration fixture | `harness/fixtures.py` (suggested) | 130 | 01, 08, 17 (tests), 22 (tests), 32, 33, 36, 37, 46 (tests), 52, 58, 62, 63, 64, 65, 66, 73, 74, 75 | 01, 17 (tests), 32, 36, 46 (tests), 52, 62, 65, 73 | pending |
| 77 | code | Case fixture and `test_c` wiring | `harness/fixtures.py` (suggested), `harness/<decorator module>.py` (suggested; name from E01.3) | 100 | 01, 17 (tests), 22 (tests), 46 (tests), 62, 64, 65, 66, 67, 71, 72, 74, 76 | 01, 17 (tests), 46 (tests), 62, 65 | pending |
| 78 | test | `pytester` workflow tests | - | 0 (test) | 01, 17, 22, 46, 47, 58, 62, 65, 74, 75, 76, 77 | 01, 17, 46, 62, 65 | pending |
| 79 | test | `pytester` fault scenarios | - | 0 (test) | 01, 17, 46, 47, 52, 58, 62, 65, 77, 78 | 01, 17, 46, 52, 62, 65 | pending |

### 4.9 Stage 8: Wan2.2 module and closure ([stage_8_wan22_and_closure.md](plan/stage_8_wan22_and_closure.md))

| Step | Type | Title | Target files | Est. code | Prerequisites | Gate | Status |
|---|---|---|---|---|---|---|---|
| 80 | gate | Specification gate: Wan2.2 module and closure | - | - | 61 (Q83.2-Q83.4) | - | pending |
| 81 | code | Test module `test_c_wan22_i2v.py` and the collect-only check | `test_c_wan22_i2v.py` (suggested; pattern mandated) | 40 | 62, 63, 64, 74, 77, 80 | 62, 80 | pending |
| 82 | test | GPU test of the alignment | - | 0 (test) | 01, 16, 19, 20, 44, 46, 80 | 01, 46, 80 | pending |
| 83 | milestone | Milestone M4: full pytest run on Wan2.2 | - | - | 46, 61, 74, 75, 76, 77, 78, 79, 80, 81 | 46, 80 | pending |
| 84 | doc | Limitations document (HL70) and documentation of the content identifiers (TD75.4) | - | - | 17, 32, 42, 52, 80, 83 | 17, 32, 42, 52, 80 | pending |
| 85 | test | Closure check | - | 0 (test) | 01-84 | 46, 80 | pending |

## 5. Parallelism and critical path

1. **Critical path.** To M1: Steps 01-31 in order; each of Steps 01-30 is a direct or indirect prerequisite of
   Step 31. To M2: Steps 32-41. M3 (Step 61) does not need Steps 44, 45 and 48-50. M4 (Step 83) does not need
   these steps and Steps 68 and 82.
2. **Gate steps before M2:** Steps 01, 13, 17, 23, 32 and 36. Step 17 uses the facts of Step 03, Step 23 those of
   Steps 03 and 04, and Step 32 those of Step 04. All six can run before the code that they cover
   (section 3.3.6).
3. **Independent work:**
   1. Gate steps: Step 52 has no prerequisite; Step 62 needs Steps 01 and 36; Step 65 needs Steps 13, 36 and 62;
      Step 73 needs Step 62.
   2. Step 53 (`terminal.py`) needs only Steps 01 and 02. Step 54 needs Steps 52 and 53.
   3. Stage 5 needs no code step of Stages 1-4: Step 63 needs Steps 01, 02, 32, 52 and 62; Step 64 needs Steps 01,
      02, 06, 08, 62 and 63.
   4. Steps 66 and 67 need Step 37 and the gate Steps 36, 62 and 65, and not the launcher.
4. **Key synchronization points:**
   1. Step 37 (rank-log reader and record model) is a prerequisite of Steps 38, 40, 48, 56, 57, 66, 68, 72, 74 and
      76, and of Step 55 if the location of E32.5 gives the check of N to the launcher of B.
   2. `data_files.py`: Step 18 is a prerequisite of Steps 19, 20, 39 and 44; Step 19 of Steps 20, 25, 27, 44, 50,
      71 and 82; Step 20 of Steps 27, 44, 50, 71 and 82.
   3. Step 58 (launcher) is a prerequisite of Steps 59-61, 76, 78 and 79.
   4. Step 77 (pytest wiring) is a prerequisite of Steps 78, 79, 81 and 83.
