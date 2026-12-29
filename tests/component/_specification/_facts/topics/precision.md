# Cast weights and audit dtypes

## dispatch-mode-harness-ops.md

An active `TorchDispatchMode` also sees the operations of `torch.load()` and of `torch.distributed` collectives, including non-`aten` ones.

1. A dtype audit wraps only the code under test or pauses around harness work.

## xfuser-is-inference-branch.md

In xDiT and its diffusers and DistVAE trees, only the Flux3 per-call cache acts differently for inference tensors and normal tensors.

1. Replay inputs loaded under `inference_mode()` keep the Flux3 cache behavior of the run.
2. Normal-tensor replay inputs can change results only in Flux3 components, through stale-cache detection.

## inference-param-cast-outside.md

A dtype cast of weights made under `inference_mode()`, done outside it, succeeds silently, but every later forward with these weights raises.

1. Weight casts after xDiT `initialize()` run inside `inference_mode()` or follow each tensor's `is_inference()`.
2. The error shows at the first forward, not at the cast, which misleads the diagnosis.

## dispatch-mode-composite-ops.md

Inside `inference_mode()`, a `TorchDispatchMode` gets composite operations such as `linear` or SDPA undecomposed, and the operations inside them stay unseen; outside it, the mode gets the decomposed operations.

1. A dtype audit around xDiT `run()` checks only the inputs and outputs of composite operations.
2. Lower-precision tensors inside composite kernels, and the kernel that composite SDPA selects, stay unseen.
3. Running the C++ composite kernel under the mode exposes inner operations; `decompose()` can replace backend kernels.

## dispatch-mode-thread-local.md

A `TorchDispatchMode` active in one thread does not see the operations that a plain Python thread runs meanwhile.

1. A dispatch-mode dtype audit misses torch work that the code under test runs in its own threads.
2. An audit result is complete only after the code under test is checked for such threads.

## dispatch-mode-exception-type.md

An exception raised in `__torch_dispatch__()` reaches the caller of the torch operation with its type and cause, unless code in between catches it.

1. The exception type can tell an audit defect from a component error.
2. A translation that also covers the operation call mislabels component errors as audit defects.
3. A component that catches `Exception` hides the audit defect from the code around the mode.

## dispatch-mode-exit-pops-top.md

`TorchDispatchMode.__exit__()` pops the top of the mode stack without a check, so a mode that the wrapped code leaves active keeps the outer mode active silently.

1. An end without an exception does not prove that an audit stopped.
2. The audit then also reports later harness operations, and a second entry reports each operation two times.
3. An extra pop in the wrapped code makes the end of the audit raise `RuntimeError`.
