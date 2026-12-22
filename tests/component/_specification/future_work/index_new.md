# Future work

This document lists the work after version 1. Each item describes the limitation of version 1 and how the future work removes it.

## 1 Copies of the owner of an attribute wrapper

In version 1 a shallow or deep copy can keep the same attribute wrapper as the original owner. A call through the copy can advance the original scheduler and count against the wrong element ([requirements_CP.md](../requirements_CP.md): CP15.2). A and B can agree on incorrect data. A CPU probe with a two-step scheduler also reproduced an `IndexError`. In LTX-2 the affected calls depend on which pipeline's scheduler is wrapped. The current Cosmos3 runner leaves the sound and action paths that copy the scheduler inactive. [Copies of the owner of an attribute wrapper](attribute_wrapper_copies.md) describes the evidence and a proposed `__deepcopy__` implementation. Shallow copies need a separate solution.

Backlinks:
1. [component_paths_5.md](../component_paths_5.md): 5.4.2
2. [attr-wrapper-owner-copies.md](../_facts/attr-wrapper-owner-copies.md)

## 2 Refactoring some CI code into xDiT

In version 1, the harness duplicates parts of the code of `.ci/run.py` ([ci_refactoring.md](ci_refactoring.md): 1.1). Regarding `/app/.ci/run.py` script and its code: we'll refactor `run.py` code someday and move at least things that are useful for xDiT and the test harness we're building, into xDiT repo. Details are in [ci_refactoring.md](ci_refactoring.md)

## 3 Attribute wrappers on objects that forward attribute reads

Some objects forward the reads of unknown attributes to a wrapped object, for example the pipeline wrappers of xDiT (`xFuserBaseWrapper`) and the modules that `torch.compile()` returns. For a path to a function that is stored on the wrapped object, the owner object is the forwarding object (CP15.2), and the tracker writes the attribute wrapper there. The path passes the path checks, but the calls that the wrapped object makes on itself, for example `self.fn(x)`, do not reach the wrapper. The case then misses calls or gets NOT_REACHED. Methods of the wrapped object are not affected, because their owner object is the wrapped object. Version 1 also has this limitation, but a search of `xfuser/` found no function that a path reaches only through a forwarding object. The limitation becomes important for compiled mode ([compiled_mode.md](compiled_mode.md)), because a compiled model can hold many modules that `torch.compile()` returned. For such a module, `forward` is also affected: a path to `forward` of the compiled module does not get the direct calls of the original module. Possible solution for stored functions: use the wrapped object as the owner object. In a CPU probe with a compiled module, a wrapper there received all calls. `forward` needs a separate decision.

Backlinks:
1. [component_paths_3.md](../component_paths_3.md): 3.2
2. component_paths_5.md: 5.1.7, 5.4.2
3. [scheduler-setattr-forwarding.md](../_facts/scheduler-setattr-forwarding.md): fact 10
4. [attr-wrapper-accepted-misses.md](../_facts/attr-wrapper-accepted-misses.md): fact 1
