# Future work

This document lists the work after version 1. Each item describes the limitation of version 1 and how the future work removes it.

## 1 Copies of the owner of an attribute wrapper

In version 1 a shallow or deep copy can keep the same attribute wrapper as the original owner. A call through the copy can advance the original scheduler and count against the wrong element (CP15.2). A and B can agree on incorrect data. A CPU probe with a two-step scheduler also reproduced an `IndexError`. In LTX-2 the affected calls depend on which pipeline's scheduler is wrapped. The current Cosmos3 runner leaves the sound and action paths that copy the scheduler inactive. [Copies of the owner of an attribute wrapper](attribute_wrapper_copies.md) describes the evidence and a proposed `__deepcopy__` implementation. Shallow copies need a separate solution.

Backlinks:
1. [component_paths.md](../component_paths.md), section 5.4.2
2. [attr-wrapper-owner-copies.md](../_facts/attr-wrapper-owner-copies.md)

## 2 Refactoring some CI code into xDiT

In version 1, the harness duplicates parts of the code of `.ci/run.py` ([ci_refactoring.md](ci_refactoring.md), section 1.1). Regarding `/app/.ci/run.py` script and its code: we'll refactor `run.py` code someday and move at least things that are useful for xDiT and the test harness we're building, into xDiT repo. Details are in [ci_refactoring.md](ci_refactoring.md)
