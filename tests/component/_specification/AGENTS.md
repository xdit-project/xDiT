This directory contains the requirements (requirements.md, which is the index of the requirements_<ID>.md files, the requirements_<ID>.md files, and requirements_appendix_a.md) and the specification (all other files) for the xDiT component testing system. This split is for this directory internal use only. Unless explicitly told, when this directory is referenced from outside, it's called simply the "specification".

Always respect the hierarchy: use-cases are upstream to the requirements; the requirements are upstream to the specifications; the specifications are upstream to the implementation code. An upstream must never reference things that its downstream defines or describes.

You must keep the requirements and the specification in sync, make sure they are coherent and non-contradictory to each other, and escalate to the user all issues you've found, asking for how to resolve them.

## Reference format (mandatory; overrides any local style)

Applies to every reference in text that you write, copy or move, and to unchanged text in files that you edit.

Each reference must be in a form of `<file>: <ID>`, where `<file>` is a markdown link to the file `[file.md](file.md)` when it first appears in the edited document, and simply the file name `file.md` otherwise. `<ID>` is the shortest unambiguous hierarchical identifier of the referred element: the ID or section number, then the number of each enclosing numbered element, joined by dots, whatever the text calls the element (item, step, point, rule, sub-item). Examples: "PI60 item 1" → "PI60.1"; "RL100 step 6" → "RL100.6"; "Section 4, item 2, sub-item 5" → "4.2.5". Separate with commas several identifiers belonging to the same file when referring to several items in a row, for example `file.md: 1.2.3, 4.1`. Consecutive identifiers should be referred to as a range, such as `file.md: 1.2.3-1.2.6`.

When referencing another element of the same file, instead of the form `<file>: <ID>` use the form `item: <ID>`. The rules about several identifiers or a range of identifiers still apply.

Use a longer form of the `<ID>` (such as `RL100 step 1`) only if the short form matches more than one element; then use the shortest form that matches exactly one.

A long-form reference when a shorter unambiguous form exists is a defect. When you see one in a file that you read or edit, report it to the user as a problem to fix before you continue the task.
