# `TorchDispatchMode.__exit__()` removes the top mode of the stack, not itself

## Facts

In torch `2.13.0+git3369fa2` (Python `3.12.3`), with and without `torch.inference_mode()`:

1. If the code inside `with audit:` enters another `TorchDispatchMode` and does not exit it, the end of the `with` block removes that other mode. It raises nothing, and `audit` stays active: it gets the operations that run after the block.
2. If another mode is then entered, each operation reaches both that mode and the `audit` that stayed active.
3. If the code inside `with audit:` removes one mode too many, the end of the `with` block raises `RuntimeError: trying to pop from empty mode stack`, and no mode stays active.
4. Mechanism: `__exit__()` calls `_pop_mode()`, which pops the top of the stack without a comparison with `self` ([_python_dispatch.py](/venv/lib/python3.12/site-packages/torch/utils/_python_dispatch.py)).
5. Limits: observed on the CPU with one thread and modes without a mode key. A text search for `TorchDispatchMode`, `_push_mode` and `_pop_mode` in the Python files of `xfuser/` and of the `src` directory of the diffusers tree of `/app/external` found nothing, so no known component does this.

## Consequences

1. The end of a dispatch mode without an exception does not prove that the mode is off. `_get_current_dispatch_mode()` or `_len_torch_dispatch_stack()` shows it.
2. A mode that stays active also sees later operations of the harness, and with a second entry it sees each operation two times.

## How the facts were established

CPU experiment on 2026-12-29 with `/venv/bin/python -I`, and the source of `TorchDispatchMode.__exit__()` and `_pop_mode()`. Code: [dispatch-mode-exit-pops-top_code.md](dispatch-mode-exit-pops-top_code.md).
