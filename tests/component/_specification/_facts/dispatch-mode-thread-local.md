# A `TorchDispatchMode` does not see the operations of a plain Python thread

## Facts

In torch `2.13.0+git3369fa2` (Python `3.12.3`):

1. While a `TorchDispatchMode` is active in the main thread, the operations of a `threading.Thread` that the main
   thread starts and joins inside the mode do not reach the mode. The operations run normally and give their usual
   results.
2. Mechanism (read in the PyTorch source at commit `3369fa23f83`): the stack of dispatch modes is a `thread_local`
   object ([TorchDispatchModeTLS.cpp:10](/app/_my_src/pytorch/c10/core/impl/TorchDispatchModeTLS.cpp#L10-L10)). It
   is part of `at::ThreadLocalState`
   ([ThreadLocalState.h:65](/app/_my_src/pytorch/aten/src/ATen/ThreadLocalState.h#L65-L65)), so only threads that
   PyTorch starts with that state propagated get it; a plain Python thread starts with an empty stack.
3. Limits: item: fact 1 was observed on the CPU with one thread. Which PyTorch-internal worker threads propagate the state
   was not checked.

## Consequences

1. A dtype audit built on a `TorchDispatchMode` misses the operations of the code under test that run in its own
   Python threads, for example thread-pool postprocessing or loaders.
2. Before an audit result counts as complete, the code under test is checked for torch work in its own threads.

## How the facts were established

CPU experiment on 2026-12-16 with `python -I` (Python `3.12.3`, torch `2.13.0+git3369fa2`): a counting
`TorchDispatchMode` active in the main thread under `inference_mode()`; one operation in the main thread, then a
`threading.Thread` that ran `(torch.ones(2) * 2).sum().item()`, started and joined inside the mode. The count grew
by 0 during the thread, and the thread result was `4.0`. Code:
[dispatch-mode-thread-local_code.md](dispatch-mode-thread-local_code.md). item: fact 2 comes from reading
`/app/_my_src/pytorch`.
