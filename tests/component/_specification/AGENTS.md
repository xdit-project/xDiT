This directory contains the requirements (requirements.md, which is the index of the requirements_<ID>.md files, the requirements_<ID>.md files, and requirements_appendix_a.md) and the specification (all other files) for the xDiT component testing system. This split is for this directory internal use only. Unless explicitly told, when this directory is referenced from outside, it's called simply the "specification".

Always respect the hierarchy: use-cases are upstream to the requirements; the requirements are upstream to the specifications; the specifications are upstream to the implementation code. An upstream must never reference things that its downstream defines or describes.

You must keep the requirements and the specification in sync, make sure they are coherent and non-contradictory to each other, and escalate to the user all issues you've found, asking for how to resolve them.

## Reference format (mandatory; overrides any local style)

1. Refer to a numbered element of a document by its hierarchical identifier: the ID or section number, then the
   number of each enclosing numbered element, joined by dots, whatever the text calls the element (item, step,
   point, rule, sub-item). Examples: "PI60 item 1" → "PI60.1"; "RL100 step 6" → "RL100.6";
   "Section 4, item 2, sub-item 5" → "Section 4.2.5".
2. Use a longer form only if the short form matches more than one element; then use the shortest form that
   matches exactly one.
3. This applies to every reference in text that you write, copy or move, and to unchanged text in files that you edit.
4. A long-form reference is a defect. When you see one in a file that you read or edit, report it to the user as a
   problem to fix before you continue the task.
