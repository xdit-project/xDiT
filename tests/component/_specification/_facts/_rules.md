# Maintaining the facts database

## 1. Choose where to record a result

1. Check the current index, matching topics and related fact files for an existing result. Compare the conditions and evidence. Add a distinct finding once. If it changes an existing finding, identify the affected entries and follow the applicable editing permissions before revising them. The step workflow is in [plan.md](../plan.md): 3.5.3.
2. Choose the topic by the decision most directly affected. Use the topic descriptions in index.md. For example, put worker import paths under `imports`, even if pytest and torchrun both reproduce the behavior. Use `models` for results specific to real pipelines.
3. Keep one description, one topic section and one index bullet per finding or related set of findings. For overlapping topics, include the other uses in the cue. Do not copy the section into other topics. If no topic fits, propose a new group and matching page under the applicable editing rules.

## 2. Write the evidence

1. Give the description a unique, descriptive filename of at most 32 characters including `.md`. Use a filename without spaces. Keep it in this directory. Reserve `index.md`, `_rules.md` and the suffix `_code.md` for navigation, these instructions and appendices.
2. State the facts and conditions under which they hold, including limits beyond software versions. Give their consequences for the task in a separate section.
3. Explain how you established the facts. Give relevant software versions and references to source code. Include concise, annotated excerpts only where prose and references are insufficient. Version dependence is implicit.
4. If the remaining nontrivial experiment code exceeds 128 characters, put it in a sibling appendix with the same stem and the suffix `_code.md`. Link to it from the evidence section instead of repeating that code. Appendices have no index bullet or topic section.
5. Use paths relative to the file containing the reference for files in this repository and absolute paths for external files. From a topic page, a fact is at `../filename.md` and a specification file is at `../../filename.md`.

## 3. Write the two entries

1. In the chosen topic page, keep the level-one title. Add a level-two heading `## filename.md` with the exact description filename in plain text. Separate the heading, summary and list with blank lines.
2. Write one short summary paragraph of at most 30 words. State the important behavior and when it occurs. Leave mechanisms, examples and enumerations to the description.
3. List the implications in order, starting with `1.`. Put each implication on its own line as one clause of at most 20 words. Include meaningful consequences for decisions, including those in other areas. Omit repetitions of the summary.
4. In index.md, under the matching `## [topic](topics/topic.md) — decision` heading, add one line of the form `- filename.md — cue`. Use the exact filename. Make the cue as short as possible while retaining all distinct reasons to investigate. Use words someone who does not know the result would recognize. Keep hazards explicit.
5. Check the cue against the summary and **each** implication. For example, a cue about storing exceptions must also mention retained device tensors so an agent investigating memory use will find it. Consider whether an agent starting from a different task could miss a condition or exception.
6. When revising a finding, update the evidence, topic section and cue together. If the topic changes, move both entries. Preserve the description path so existing references continue to work.

## 4. Verify the change

1. Reread the affected files immediately before editing. Other agents can add facts concurrently. Preserve their changes, check for overlapping results and edit only the intended entries. Recheck the combined result after writing.
2. From this directory run `python -B check_index.py`. The read-only check compares the description files, topic headings and index bullets, checks the section structure and local navigation links, and checks for missing or unlinked code appendices. Resolve any errors in your changes. If another agent is still writing, recheck before attributing an error or changing shared entries.
3. Follow the new cue to the topic and the description. Review the evidence, limits, citations and discoverability manually. The structural check cannot establish that a cue covers every relevant decision.
