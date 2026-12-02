This directory contains the requirements (requirements.md and requirements_appendix_a.md files) and the specification (all other files) for the xDiT component testing system. This split is for this directory internal use only. Unless explicitly told, when this directory is referenced from outside, it's called simply the "specification".

Always respect the hierarchy: use-cases are upstream to the requirements; the requirements are upstream to the specifications; the specifications are upstream to the implementation code. An upstream must never reference things that its downstream defines or describes.

The following rule overrides any local style you may find in files of the directory, you MUST ALWAYS follow it: When referencing an item or an element of a document, use its short hierarchical identifier if it's unambiguous (i.e. unmistakably references only one element). For example, instead of "PI60 item 1" use just "PI60.1"; instead of "Section 4, item 2, sub-item 5" use "Section 4.2.5". If such a reference is ambiguous, use the most concise form possible that is unambiguous.

You must keep the requirements and the specification in sync, make sure they are coherent and non-contradictory to each other, and escalate to the user all issues you've found, asking for how to resolve them.
