# xDiT component test harness: implementation plan

This file only clarifies item 3.3, see the full [plan.md](plan.md) for anything else.

### 3.3 Specification gates

1. **Purpose.** Everything that must be coherent across steps is defined in the specification before the first
   step that uses it. A gate step lists these things and the open questions of the steps that it covers.
2. **Shared entities.** A shared entity is a thing that more than one step uses, or that the specification must
   state, and that the documents of plan.md: 1 do not define completely (for example a record format or a function
   contract). Each shared entity
   must be defined in the specification file that owns it. The gate step names a candidate file; the user decides.
3. **Single-step questions.** A gate step also holds the open questions that one step answers in its text, for
   each step up to the next gate step. Another step that needs such an answer names the question in its
   prerequisites and reads the answer in that step.
4. **Procedure.** Where the procedure item or the pass criteria of a gate step differ from item: 3.3.4, item: 3.3.4 applies; the other content of these items also applies.
   1. The agent that runs the gate step compares each shared entity with the documents of plan.md: 1.
   2. It spawns a subagent (Opus, xhigh; pass it the definition of the facts database from inside of `<facts_db>` the user gave you verbatim) to analyze the exact list of undefined things and of unanswered questions as a whole, and for each of them, the subagent reads as much information as it needs, and infers an answer that solves the element and preferably other elements in the most effective way that serves the project purpose, fits all the project requirements and doesn't contradict any of the authoritative documents (plan.md: 1.1). Then the agent shows the user the exact list of what is not defined with its definition suggestions, and the single-step questions with suggested answers. Then it stops to get the user answers.
   3. The user decides the definitions of the shared entities and answers the single-step questions. The agent writes the definitions, and the answers that more than one step uses, into the specification (plan.md: 3.6), unless the user has the specification updated in a specification session.
   4. The agent spawns a fresh subagent (gpt-6.3-astra, high) to perform a deep adversarial review of the changes of
      the gate step, to ensure their coherency with the requirements and the authoritative documents (plan.md: 1.1)
      and the lack of contradictions. Coherency and the lack of contradictions are the main criteria of the review. For each issue found, the reviewer should provide a concrete suggestion to resolve it.
      1. Each change that ends up in a file of this project gets such a review: the specification updates, the
         answers, the edits of this plan, of the step files and of the tracker, the resolutions of review issues,
         and each later correction. The changes of the facts database ([_facts/](_facts/)) need no review. A change
         can be written to its file before or after its review.
      2. While the review runs, the agent makes no modification for the step. A review is clean when it reports no issue. Until the last review of the step is clean, the agent continues the gate step only with the resolutions of item: 3.3.4.4.4.
      3. The user can override a review: skip it, or accept the issues that it reports. The agent then continues as
         after a clean review.
      4. The agent reports all findings of the review to the user, each with a resolution suggestion: the issues and the other findings. All review feedback goes into the files: after the user decides the resolutions, the agent (plan.md: 3.6) or a specification session puts each resolution into the files. A change that the review finds detrimental is dropped completely, and the agent proposes a better alternative to the user. Then the agent runs the review again on the resolutions and on what they affect.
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