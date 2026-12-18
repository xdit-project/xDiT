# Future work

This document lists the work after version 1. Each item describes the limitation of version 1 and how the future work removes it.

## 1 Copies of the owner of an attribute wrapper

`copy.copy()` and `copy.deepcopy()` of the owner object of an attribute wrapper ([component_paths.md](../component_paths.md), section 5.4) give a copy that holds the same wrapper. A call of the method on the copy then runs on the original owner object and counts as a call of the element. Thus the run differs from production, in A and in B alike, and a case can capture calls that CP15 excludes. The Cosmos3 omni pipeline of xDiT and the diffusers LTX-2 pipelines of the LTX-2.x runners deep-copy their scheduler during the pipeline call, so a case on `pipe.scheduler.step` changes their runs. A wrapper object with `__deepcopy__` can solve and detect deep copies; shallow copies need another mechanism. [attribute_wrapper_copies.md](attribute_wrapper_copies.md) gives the full description, the affected code and the possible solutions.

Backlinks:
1. [component_paths.md](../component_paths.md), section 5.4.2
2. [attr-wrapper-owner-copies.md](../_facts/attr-wrapper-owner-copies.md)

## 2 Refactoring some CI code into xDiT

Regarding `/app/.ci/run.py` script and its code: we'll refactor `run.py` code someday and move at least things that are useful for xDiT and the test harness we're building, into xDiT repo. Details are in [ci_refactoring.md](ci_refactoring.md)
