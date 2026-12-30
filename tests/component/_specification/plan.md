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
   2. Up-to-date specification files: index.md, [test_definition.md](test_definition.md),
      [component_paths.md](component_paths.md), [instance_a.md](instance_a.md), [harness_tests.md](harness_tests.md), [prototype_changes_new.md](prototype_changes_new.md), [files_new.md](files_new.md), [processes_new.md](processes_new.md), [instance_b_new.md](instance_b_new.md), and all their derived files (starts with the filename prefix).
   3. Evidence and notes: [_facts/index.md](_facts/index.md) specify general established facts about various software behaviors and the handover document [spec_update.md](../spec_update.md) (the index of the `su_*.md` files, which hold its sections) describe future work on the old or outdated specification files (item: 1.2-1.3). The next set of files should be read only when more information is needed, or when section 3.8 requires: [future_work/index_new.md](future_work/index_new.md) is a list of new future work items, [future_work/ci_refactoring.md](future_work/ci_refactoring.md) describe future `/app/.ci/run.py` refactoring that will remove code duplication between CI and this harness, and [known_limitations.md](known_limitations.md) describes known harness limitations that don't currently have a future work item.
   4. Locations that a gate step recorded in its location table. Such a location is authoritative
      even if its file is in the list of item: 1.3.
2. **Design basis.** [pytest_integration.md](pytest_integration.md), [prototype_changes.md](prototype_changes.md),
   [processes.md](processes.md) and the prototype
   [_prototypes/pytest_integration/](../_prototypes/pytest_integration/) describe how the harness integrates pytest
   and how it starts and manages the instance processes. They apply, with adaptation, unless a document of item: 1.1
   differs.
   1. Known conflicts, where item: 1.1 applies:
      1. `make_test` and module scope: [requirements_TD.md](requirements_TD.md): TD10 and TD40 require the `@configuration` decorator and class scope.
      2. The lock and the marker file: [requirements_PI.md](requirements_PI.md): PI60 applies.
      3. "Instance status CLEAN": TD115 applies.
      4. `record_property`: the documents of item: 1.1 do not use it.
      5. The module of the ranks (processes.md: 1.5) and the grace period (processes.md: 4.6, prototype_changes.md: 2.9.2): processes_new.md: 1, 3 applies.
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
   that the documents of item: 1.1-1.2 do not define. Each open point is an item of a gate step (section: 3.3).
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
      `instance_b.py`, `reference_dtype.py`, `rank_log.py`, `support.py`, `replay_lists.py`, `weights_only_env.py`, the strict JSON
      module and the rank-log reader module) import no `torch` and no `xfuser` at module level.
   4. Benchmark-reusable modules (`component_paths.py`, `call_tracking.py`, `xdit_runner.py`, `support.py`,
      `data_files.py`, `device.py`, `weights_only_env.py`) use neither rank logs nor `pytest` ([requirements_HL.md](requirements_HL.md): HL100).
2. **Strict JSON (HL160).** All JSON that the harness owns is written with `allow_nan=False`. The string form of
   non-finite floats (`"NaN"`, `"Infinity"`, `"-Infinity"`) applies only to float-typed metric value fields in [requirements_TM.md](requirements_TM.md): TM70
   metrics files. Code shared with CI keeps the behavior of its [run.py](../../../../.ci/run.py) counterpart.
3. **CI-shared code.** Duplicates of [run.py](../../../../.ci/run.py) code stay isolated in one module
   (`harness/ci_shared.py`, the name that future_work/ci_refactoring.md: 1.4 uses), or carry a mark where they must live in another module. Each carries a docstring or comment that names the
   `run.py` counterpart and the section of future_work/ci_refactoring.md, and says
   that the code is shared with CI and is a subject of refactoring.
4. **Packaging and harness tests (HL140).** The import mechanism of the `harness` package, the location of the harness
   tests, and the names of the harness modules that pytest must not collect are shared entities of Step 01. A harness
   module, other than a test module of `harness/harness_tests/`, must not match the pytest file patterns `test_*.py` and
   `*_test.py` ([_facts/pytest-sibling-package-import.md](_facts/pytest-sibling-package-import.md)). Harness tests run
   on CPU unless a behavior needs a GPU. You can and should use GPU when needed, including for research purposes. The unit tests of a module are written in the step of the module.
5. **One rank-log model.** Only Step 15 writes rank-log records from a rank, and only Step 37 reads rank logs,
   folds statuses and appends records after a rank ended. No other harness module has its own line decoder,
   [requirements_HLS.md](requirements_HLS.md): HLS16 status table, fold or rule for N (index.md: 2.1.6). Test code of a step before
   Step 37 can decode rank-log lines for its assertions.
6. **No unnecessary restrictions.** A step adds no restriction beyond the requirements, the up-to-date
   specification and real implementation needs. A restriction that the implementation needs has a written
   rationale.
7. **Step size.** A step targets about 150 non-blank, non-comment production code lines (docstrings, comments and
   tests excluded). This is not a hard limit: a cohesive procedure stays in one step, and the step shows
   its estimate.
8. Support for torch >= 2.11

## 3. Step types and workflow

### 3.1 Step types

1. `code`: production code with its unit tests.
2. `test`: test code only (fake runner, integration tests, checks). Exception: Step 40 also extends the milestone
   driver of Step 29 and its permanent modules (E23.6.2.3 in Step 23).
3. `gate`: a specification gate (section: 3.3). It contains no coding.
4. `spike`: a small throwaway script on the real model that answers questions for gate steps (section: 3.5).
5. `milestone`: a run of the real harness code on the real model (section: 3.5).
6. `doc`: user documentation.

### 3.2 Workflow for each step

1. (empty)
2. **Read minimally.** Read only these documents:
   1. this file;
   2. the file of the step;
   3. the sections under the **Authoritative references** of the step;
   4. for each shared entity that the step uses, its row in the location table of the gate step. Find the row with
      a search for the entity identifier in the file of the gate step, and do not read the rest of that file;
   5. for each answer that another step holds, the answer. Find it with a search for the question identifier in
      the file of that step;
   6. the modules that the step integrates with.

   To edit the status of the step, find its row in plan/tracker.md with a search for the step
   number.
3. **Start without open questions.** A step has the answers to its single-step questions in its text. If an answer or the location of a shared entity that the step uses is missing, the step is blocked.
4. **New unspecified detail.** If the implementing agent meets a detail that no document of section: 1 defines, it
   asks the user before it writes code for that detail. If more than one step uses the answer, the answer goes
   into the specification first, with the procedure of section: 3.3.
5. **Implement and test.** Set the status to `in_progress`, implement the code and the required tests, and run the
   verification command of the step.
6. **Review loop** (`code`, `test` and `doc` steps). Set the status to `in_review` and hand over to the reviewer subagent (Opus, high effort) with the step number, the changed files, the decisions that the user confirmed, and the test results. Take the following wording inside the `<review_task>` tags verbatim to set reviewer job: <review_task>Perform a deep adversarial review of all the changes from the software engineering and architectural standpoint; verify the conformance to the specification; verify the tests quality and ensure they specify the required behavior, not the limitations; verify each item of the reviewer checklist against the authoritative references.</review_task> Repeat until the reviewer approves.
7. **Complete.** Set the status to `done` and continue with the next ready step.
8. **Document edits.** Each status edit in plan/tracker.md, and each other edit of a plan or specification document, is
   a protected document modification ([AGENTS.md](../AGENTS.md)). It is part of the modification plan that the
   user approves for the step.

### 3.3 Specification gates

Read [plan_step_gate.md](plan_step_gate.md) only if you're implementing `gate` step.

### 3.4 Changes of earlier decisions

1. A part that a later step implements is designed so that it does not change an interface of an earlier step,
   where that is possible.
2. A change of an earlier decision is the decision of the user only. The agent reports the problem and a
   suggestion, with all effects of the change on the requirements, the specification, this plan and the code
   already written.
3. After the user decides, one change updates all of them, so that all are consistent and correct, and the work
   continues without repairs.

### 3.5 Spikes and milestones

Read [plan_step_spike_milestone.md](plan_step_spike_milestone.md) only if you're implementing `spike` or `milestone` step.

### 3.6 This plan and authoritative documents (item: 1.1) update workflow

The agent implementing a step where a clarification, a definition of previously undefined something, or an answer is received, if the need of that could span through more than one step, the agent adds to its modification plan an item that writes the obtained information to the relevant section of an existing authoritative document (item: 1.1), or if no relevant document exists, to a new document. When the most relevant document is an outdated specification file (item: 1.3), instead of updating that old document, create a new document with the same name and `_new` suffix (for example, instead of `files.md`, use `files_new.md`). When the agent creates a new document, it adds it to the list of "Up-to-date specification files" in item: 1.1.2 of this file, and to the list of index.md: 6. The new information is referred to by referencing its section in the file.

When the written information implements an item of the handover document spec_update.md, or a
part of an item, the same modification plan removes that item or that part from the handover document. The other
items keep their numbers, so that the references to them stay valid. The agent replaces each reference to a removed
item or part with a reference to the section that now holds the information. Where a reference only names work to
do, for example in a list of handover items that a step applies, the agent removes the reference.

### 3.7 Reviewer subagents use

When spawning a reviewer subagent (item: 3.2.6, section: 3.3), pass it the <facts_db> block you get from the user. If you didn't get the block - stop immediately and ask for it. The block gives the subagent the same permission for the facts database as the agent that spawns it. The subagent records each reusable fact at once, by the block and by `_rules.md`, also when its task is otherwise read-only. It reports each fact file that it adds or changes. A "read-only" or "do not modify" instruction in a subagent prompt does not cover the facts database, unless the prompt names the facts database explicitly.

### 3.8 Document a limitation or a restrictive decision

1. **Check coverage.** If you know the exact item and ID covering the same conditions and consequences, stop. If a search or verification is needed, delegate it to a Haiku subagent (medium effort). Give it the conditions, consequences and relevant identifiers. Request only the matching reference and reason or the uncovered part.
   1. The subagent searches known_limitations.md, future_work/index_new.md and [future_work/index.md](future_work/index.md) for identifiers, symptoms and synonyms. It checks that any legacy proposal still applies (index.md: 6.3.10).
   2. Before reporting a gap, the subagent checks related titles and runs `grep -rilF -e 'term1' -e 'term2' known_limitations future_work/items future_work/legacy` from this directory. Use one `-e` per literal search term. A file matches if it contains any term, ignoring case. With `-F`, `|` is literal. The subagent opens only plausible matches and skips backlinks and evidence unless needed.
2. **Ask the user** about any uncovered part and explain its impact. If it is not a limitation, stop. Record future work in future_work/index_new.md with details in `future_work/items/<ID>.md`. Record other limitations in known_limitations.md with details in `known_limitations/<ID>.md`.
3. **Write the approved addition yourself** 
   1. Start with one more than the highest ID in the destination index. Create the detail file with `open(path, "x")`. If creation raises `FileExistsError`, increment the ID, update the path and retry. Use the ID you secured for both the file and the index entry.
   2. Give the detail file the ID and a short title. Explain the conditions and consequences in a few sentences. Include any proposed solution (if you at least presented it to the user) and optional backlinks to specifically affected entities here.
   3. Append `## <ID> [condition and effect](relative/path.md)` to the index. Add short numbered lines only for independently searchable subcases, matching the detail numbering. Preserve existing IDs and concurrent edits.
   4. Verify the unique ID, link and coverage in both files. Return the reference and changed paths.
4. **Cite the index** and stable item or subitem ID in code and documents using the standard format in [AGENTS.md](AGENTS.md).
