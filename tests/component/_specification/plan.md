# xDiT component test harness: implementation plan

This document holds the rules of the implementation plan for version 1 of the xDiT component test harness. The plan
breaks the work into 85 steps in 9 stages. [plan/tracker.md](plan/tracker.md) lists the steps in execution order,
with their prerequisites and statuses. Each step is in its own file `plan/step_NN.md`, where `NN` is the step number
with two digits. Each stage has an overview file `plan/stage_<N>_<name>.md`. item: 3.2.2 lists the documents that
an agent reads for a step.

The order of the stages serves one goal first: instance A and then instance B must run the capture, the reads of
the data files and the replays on a real model as early as possible, for the best case only (milestones M1 and M2).
[index.md](index.md): 2.1.1 requires that version 1 validates these assumptions first. The launcher, the
failure paths, the statuses, the metrics and the pytest integration follow.

## 1. Source-of-truth rules

1. **Authoritative documents**, in priority order:
   1. Requirements: [requirements.md](requirements.md) index, `requirements_<ID>.md` files and
      [requirements_appendix_a.md](requirements_appendix_a.md).
   2. Up-to-date specification files: [index.md](index.md), [test_definition.md](test_definition.md),
      [component_paths.md](component_paths.md), [instance_a.md](instance_a.md), [harness_tests.md](harness_tests.md), [prototype_changes_new.md](prototype_changes_new.md), [files_new.md](files_new.md), and all their derived files (starts with the filename prefix).
   3. Evidence and notes: [_facts/index.md](_facts/index.md) specify general established facts about various software behaviors, [future_work/index_new.md](future_work/index_new.md) is a list of new future work items,
      [future_work/ci_refactoring.md](future_work/ci_refactoring.md) describe future `/app/.ci/run.py` refactoring that will remove code duplication between CI and this harness, the handover document [spec_update.md](../spec_update.md) (the index of the `su_*.md` files, which hold its sections) describe future work on the old or outdated specification files (item: 1.2-1.3), and [known_limitations.md](known_limitations.md) describes known harness limitations that don't currently have a future work item.
   4. Locations that a gate step recorded in its location table (item: 3.3.4). Such a location is authoritative
      even if its file is in the list of item: 1.3.
2. **Design basis.** [pytest_integration.md](pytest_integration.md), [prototype_changes.md](prototype_changes.md),
   [processes.md](processes.md) and the prototype
   [_prototypes/pytest_integration/](../_prototypes/pytest_integration/) describe how the harness integrates pytest
   and how it starts and manages the instance processes. They apply, with adaptation, unless a document of item: 1.1
   differs.
   1. Known conflicts, where item: 1.1 applies:
      1. `make_test` and module scope: TD10 ([requirements_TD.md](requirements_TD.md)) and TD40 require the `@configuration` decorator and class scope.
      2. The lock and the marker file: PI60 ([requirements_PI.md](requirements_PI.md)) applies.
      3. "Instance status CLEAN": TD115 applies.
      4. `record_property`: the documents of item: 1.1 do not use it.
   2. Other conflicts with item: 1.1:
      1. If the agent sees how to apply item: 1.1 cleanly (item: 1.1 defines the point, and its application
         needs no new decision), it applies item: 1.1 without a question. It lists the conflict in its report to
         the user, so that the next specification session corrects the design-basis document.
      2. If the resolution is unclear, or it has large or far-reaching consequences that the documents of item:
         1.1 do not plan, the agent escalates the conflict to the user with its analysis and a resolution
         suggestion.
   3. Where the design basis is silent, the point is a question for a gate step.
3. **Outdated specification files.** [instance_b.md](instance_b.md), [checks.md](checks.md),
   [statuses.md](statuses.md), [files.md](files.md), [unsupported.md](unsupported.md) and
   [xdit_changes.md](xdit_changes.md) are non-binding hints. Where they conflict with item: 1.1 or item: 1.2, they do not
   apply. Do not treat contradictions with these files as blockers under [AGENTS.md](../AGENTS.md).
4. **No guessing.** This plan does not invent schemas, field names, content identifiers, defaults or messages
   that the documents of item: 1.1-1.2 do not define. Each open point is an item of a gate step (item: 3.3).
5. **File path marks.**
   1. **(mandated)**: the requirements or an up-to-date specification file fix the path.
   2. **(design basis)**: a design-basis document gives the path.
   3. **(suggested)**: every other path. The implementing agent can change a suggested name if a cleaner layout
      shows, and keeps all mandated paths and public APIs exact.
6. **The guiding implementation principle. IMPORTANT!** This harness is an internal tool. Adversarial use is not expected. Build only things that current xDiT repo needs. Instead of chasing every possible edge case none of which matters for the current repo, surface them to the user and suggest to document these cases as future work items or known limitations.

## 2. Global engineering invariants

1. **Import isolation** ([test_definition_1.md](test_definition_1.md): 1.3, 1.8;
   [instance_a_2_3.md](instance_a_2_3.md): 2.3.3-2.3.4):
   1. `harness/__init__.py` imports no harness module, `torch`, `xfuser`, or `pytest` at module level. It exports
      the public names lazily through PEP 562 `__getattr__` (Step 64).
   2. Collection-time modules (configuration decorator, path parser, naming, CI-shared helpers) import no `torch`
      and no `xfuser` at module level.
   3. Rank modules that run before `process_setup()` (`instance_rank.py`, `rank_input.py`, `extension_points.py`,
      `instance_b.py`, `rank_log.py`, `support.py`, `replay_lists.py`, `weights_only_env.py`, the strict JSON
      module and the rank-log reader module) import no `torch` and no `xfuser` at module level.
   4. Benchmark-reusable modules (`component_paths.py`, `call_tracking.py`, `xdit_runner.py`, `support.py`,
      `data_files.py`, `device.py`, `weights_only_env.py`) use neither rank logs nor `pytest` (HL100 ([requirements_HL.md](requirements_HL.md))).
2. **Strict JSON (HL160).** All JSON that the harness owns is written with `allow_nan=False`. The string form of
   non-finite floats (`"NaN"`, `"Infinity"`, `"-Infinity"`) applies only to float-typed metric value fields in TM70 ([requirements_TM.md](requirements_TM.md))
   metrics files. Code shared with CI keeps the behavior of its [run.py](../../../../.ci/run.py) counterpart.
3. **CI-shared code.** Duplicates of [run.py](../../../../.ci/run.py) code stay isolated in one module
   (`harness/ci_shared.py`, the name that future_work/ci_refactoring.md: 1.4 uses), or carry a mark where they must live in another module. Each carries a docstring or comment that names the
   `run.py` counterpart and the section of [future_work/ci_refactoring.md](future_work/ci_refactoring.md), and says
   that the code is shared with CI and is a subject of refactoring.
4. **Packaging and harness tests (HL140).** The import mechanism of the `harness` package, the location of the harness
   tests, and the names of the harness modules that pytest must not collect are shared entities of Step 01. A harness
   module, other than a test module of `harness/harness_tests/`, must not match the pytest file patterns `test_*.py` and
   `*_test.py` ([_facts/pytest-sibling-package-import.md](_facts/pytest-sibling-package-import.md)). Harness tests run
   on CPU unless a behavior needs a GPU. You can and should use GPU when needed, including for research purposes. The unit tests of a module are written in the step of the module.
5. **One rank-log model.** Only Step 15 writes rank-log records from a rank, and only Step 37 reads rank logs,
   folds statuses and appends records after a rank ended. No other harness module has its own line decoder,
   HLS16 ([requirements_HLS.md](requirements_HLS.md)) status table, fold or rule for N (index.md: 2.1.6). Test code of a step before
   Step 37 can decode rank-log lines for its assertions.
6. **No unnecessary restrictions.** A step adds no restriction beyond the requirements, the up-to-date
   specification and real implementation needs. A restriction that the implementation needs has a written
   rationale.
7. **Step size.** A step targets about 150 non-blank, non-comment production code lines (docstrings, comments and
   tests excluded). This is not a hard limit: a cohesive procedure stays in one step, and the step shows
   its estimate.

## 3. Step types and workflow

### 3.1 Step types

1. `code`: production code with its unit tests.
2. `test`: test code only (fake runner, integration tests, checks). Exception: Step 40 also extends the milestone
   driver of Step 29 and its permanent modules (E23.6.2.3 in Step 23).
3. `gate`: a specification gate (item: 3.3). It contains no coding.
4. `spike`: a small throwaway script on the real model that answers questions for gate steps (item: 3.5).
5. `milestone`: a run of the real harness code on the real model (item: 3.5).
6. `doc`: user documentation.

### 3.2 Workflow for each step

1. **Pick the next step.** Take the earliest step in [plan/tracker.md](plan/tracker.md) whose status is `pending`, whose prerequisite steps
   other than gate steps are all `done`, and which no gate step blocks (item: 3.3.5). Gate steps can run ahead
   of the code (item: 3.3.6).
2. **Read minimally.** Read only these documents:
   1. this file;
   2. the file of the step;
   3. the sections under the **Authoritative references** of the step;
   4. for each shared entity that the step uses, its row in the location table of the gate step. Find the row with
      a search for the entity identifier in the file of the gate step, and do not read the rest of that file;
   5. for each answer that another step holds, the answer. Find it with a search for the question identifier in
      the file of that step;
   6. the modules that the step integrates with.

   To edit the status of the step, find its row in [plan/tracker.md](plan/tracker.md) with a search for the step
   number.
3. **Start without open questions.** A step has the answers to its single-step questions in its text
   (item: 3.3.4.4). If an answer or the location of a shared entity that the step uses is missing, the step is
   blocked (item: 3.3.5).
4. **New unspecified detail.** If the implementing agent meets a detail that no document of item: 1 defines, it
   asks the user before it writes code for that detail. If more than one step uses the answer, the answer goes
   into the specification first, with the procedure of item: 3.3.
5. **Implement and test.** Set the status to `in_progress`, implement the code and the required tests, and run the
   verification command of the step.
6. **Review loop** (`code`, `test` and `doc` steps). Set the status to `in_review` and hand over to the reviewer subagent (Opus, high effort) with the step number, the changed files, the decisions that the user confirmed, and the test results. Take the following wording inside the `<review_task>` tags verbatim to set reviewer job: <review_task>Perform a deep adversarial review of all the changes from the software engineering and architectural standpoint; verify the conformance to the specification; verify the tests quality and ensure they specify the required behavior, not the limitations; verify each item of the reviewer checklist against the authoritative references.</review_task> Repeat until the reviewer approves.
7. **Complete.** Set the status to `done` and continue with the next ready step.
8. **Document edits.** Each status edit in [plan/tracker.md](plan/tracker.md), and each other edit of a plan or specification document, is
   a protected document modification ([AGENTS.md](../AGENTS.md)). It is part of the modification plan that the
   user approves for the step.

### 3.3 Specification gates

1. **Purpose.** Everything that must be coherent across steps is defined in the specification before the first
   step that uses it. A gate step lists these things and the open questions of the steps that it covers.
2. **Shared entities.** A shared entity is a thing that more than one step uses, or that the specification must
   state, and that the documents of item: 1 do not define completely (for example a record format or a function
   contract). Each shared entity
   must be defined in the specification file that owns it. The gate step names a candidate file; the user decides.
3. **Single-step questions.** A gate step also holds the open questions that one step answers in its text, for
   each step up to the next gate step. Another step that needs such an answer names the question in its
   prerequisites and reads the answer in that step.
4. **Procedure.** Where the procedure item or the pass criteria of a gate step differ from item: 3.3.4, item: 3.3.4 applies; the other content of these items also applies.
   1. The agent that runs the gate step compares each shared entity with the documents of item: 1.
   2. It spawns a subagent (Opus, xhigh; pass it the definition of the facts database from inside of `<facts_db>` the user gave you verbatim) to analyze the exact list of undefined things and of unanswered questions as a whole, and for each of them, the subagent reads as much information as it needs, and infers an answer that solves the element and preferably other elements in the most effective way that serves the project purpose, fits all the project requirements and doesn't contradict any of the authoritative documents (item: 1.1). Then the agent shows the user the exact list of what is not defined with its definition suggestions, and the single-step questions with suggested answers. Then it stops to get the user answers.
   3. The user decides the definitions of the shared entities and answers the single-step questions. The agent writes the definitions, and the answers that more than one step uses, into the specification (item: 3.6), unless the user has the specification updated in a specification session.
   4. The agent spawns a fresh subagent (gpt-6.3-astra, high) to perform a deep adversarial review of the changes of
      the gate step, to ensure their coherency with the requirements and the authoritative documents (item: 1.1)
      and the lack of contradictions. Coherency and the lack of contradictions are the main criteria of the review.
      1. Each change that ends up in a file of this project gets such a review: the specification updates, the
         answers, the edits of this plan, of the step files and of the tracker, the resolutions of review issues,
         and each later correction. The changes of the facts database ([_facts/](_facts/)) need no review. A change
         can be written to its file before or after its review.
      2. While the review runs, the agent makes no modification for the step. A review is clean when it reports no issue. Until the last review of the step is clean, the agent continues the gate step only with the resolutions of item: 3.3.4.4.4.
      3. The user can override a review: skip it, or accept the issues that it reports. The agent then continues as
         after a clean review.
      4. The agent reports all findings of the review to the user, each with a resolution suggestion: the issues and the other findings. All review feedback goes into the files: after the user decides the resolutions, the agent (item: 3.6) or a specification session puts each resolution into the files. A change that the review finds detrimental is dropped completely, and the agent proposes a better alternative to the user. Then the agent runs the review again on the resolutions and on what they affect.
      5. After the last review of the step is clean, for each shared entity the agent writes the file and section of the
         definition into the location table of the gate step. It writes each answer of a single-step question into the
         step that uses it: item 5 of a `code`, `test` or `doc` step, item 8 of a `spike` or `milestone` step. item:
         3.3.4.4.1 also applies to these edits.
   5. The gate step is `done` when every shared entity has a location and every single-step question has an answer, and the last review of the step (item: 3.3.4.4) is clean or the user overrode it.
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

1. Each run on the real model uses `/opt/brr/brr run --gpus 8 -- ...`.
2. Each run command has a plain timeout. Before Step 61 no launcher enforces the deadlines; in Steps 61 and 83 the
   timeout bounds the launcher under test and the pytest process.
3. Record reusable results in the facts database ([_facts/](_facts/)) according to [_facts/_rules.md](_facts/_rules.md). An agent may add a new fact file, its optional code appendix, its section in one existing [_facts/topics/](_facts/topics/) page and its cue in `_facts/index.md`. It may also revise what it added in the same conversation. These additions and revisions need no approval and are exempt from document protection and the step's modification plan. All other changes to the facts database go through the modification gate.
4. If a run shows that xDiT source code must change, the agent stops and asks the user (HL90). Step 51 holds the
   approved changes.
5. Milestones:
   1. **M1 (Step 31):** each rank of A dumps the calls, reads them back, replays them, and writes a fidelity status
      and `finished=true`.
   2. **M2 (Step 41):** each rank of B does the same, and also replays the inputs of A to REPLAYED.
   3. **M3 (Step 61):** the launcher runs A, then B.
   4. **M4 (Step 83):** the full pytest run of `test_c_wan22_i2v.py`.

### 3.6 This plan and authoritative documents (item: 1.1) update workflow

The agent implementing a step where a clarification, a definition of previously undefined something, or an answer is received, if the need of that could span through more than one step, the agent adds to its modification plan an item that writes the obtained information to the relevant section of an existing authoritative document (item: 1.1), or if no relevant document exists, to a new document. When the most relevant document is an outdated specification file (item: 1.3), instead of updating that old document, create a new document with the same name and `_new` suffix (for example, instead of `files.md`, use `files_new.md`). When the agent creates a new document, it adds it to the list of "Up-to-date specification files" in item: 1.1.2 of this file, and to the list of index.md: 6. The new information is referred to by referencing its section in the file.

When the written information implements an item of the handover document [spec_update.md](../spec_update.md), or a
part of an item, the same modification plan removes that item or that part from the handover document. The other
items keep their numbers, so that the references to them stay valid. The agent replaces each reference to a removed
item or part with a reference to the section that now holds the information. Where a reference only names work to
do, for example in a list of handover items that a step applies, the agent removes the reference.

### 3.7 Reviewer subagents use

When spawning a reviewer subagent (item: 3.2.6, 3.3.4.2, 3.3.4.4), pass it the <facts_db> block you get from the user. If you didn't get the block - stop immediately and ask for it. The block gives the subagent the same permission for the facts database as the agent that spawns it. The subagent records each reusable fact at once, by the block and by `_rules.md`, also when its task is otherwise read-only. It reports each fact file that it adds or changes. A "read-only" or "do not modify" instruction in a subagent prompt does not cover the facts database, unless the prompt names the facts database explicitly.

### 3.8 When you discover an unknown limitation or come up with restricting decision

During work you might discover undocumented limitations of technologies mandated by the specification, or come up with a limiting decision. Follow the following workflow to ensure it's documented:
1. if you don't know if the limitation is listed in `./future_work/index.md`, `./future_work/index_new.md` or `./known_limitations.md`, spawn a Haiku, medium subagent to check if the limitation is listed any of these files. If it is there - it is documented and you're done with the workflow.
2. Surface the limitation to the user and ask them how to document them:
   - if the user say it's not a limitation, stop the workflow.
   - if the user decides it's a future work item, you will add it to the `./future_work/index_new.md` with its description.
   - otherwise you'll add it to `./known_limitations.md`.

   The description for both cases is a new section with an ordinal number and the short description of the limitation as a title; body of the section is a description made of several sentences enough to clearly understand the limitation and its implications, and then an optional list of backlinks to files where the limitation surfaced, or was discovered, or is affecting on.
3. Use the standard reference format to refer to a limitation documented in any of 3 files in another document or code.
