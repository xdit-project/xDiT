# An exception of `__torch_dispatch__` reaches the caller of the operation with its type and cause

## Facts

In torch `2.13.0+git3369fa2` (Python `3.12.3`):

1. If `__torch_dispatch__()` of an active `TorchDispatchMode` raises a user-defined exception with `raise X from e`,
   the code around the torch operation catches the same type `X`, and `X.__cause__` is still `e`. This holds for a
   tensor addition, a `Conv2d` module, `scaled_dot_product_attention()` and `einsum()`, with and without
   `torch.inference_mode()`.
2. If the `try` that translates exceptions in `__torch_dispatch__()` also contains `func(*args, **kwargs)`, an error
   of the operation itself is translated too: a matrix product with wrong sizes raises `X` with the `RuntimeError` as
   the cause.
3. The exception passes through the code that calls the operation. If that code has `except Exception` without a new
   raise, the code around the mode sees no exception.
4. Limits: item: facts 1-3 were observed on the CPU in forward operations only. Autograd backward, `torch.compile` and
   C++ code that catches exceptions itself were not run.

## Consequences

1. Code around the mode can use the exception type to tell a defect of the mode from an error of the code under test.
2. The translation must cover only the own code of the mode, not the call of the operation.
3. The type alone does not show a defect that the code under test catches or replaces with another exception. A mode
   that must report each defect also keeps the first one and raises it when the mode ends.

## How the facts were established

CPU experiment on 2026-12-29. Code: [dispatch-mode-exception-type_code.md](dispatch-mode-exception-type_code.md).
