# Other hooks of a module run outside the harness hooks

## Facts

1. In `Module._call_impl` of torch 2.13 (`/venv/lib/python3.12/site-packages/torch/nn/modules/module.py`, lines
   1805-1825), the forward pre-hooks run in this order: first the global forward pre-hooks
   (`torch.nn.modules.module.register_module_forward_pre_hook()`), then the pre-hooks of the module in the order of its
   dictionary. `prepend=True` puts a pre-hook first only among the pre-hooks of the module, and a pre-hook that is
   registered later with `prepend=True` comes before it. A pre-hook that returns a value other than `None` replaces
   the arguments for the hooks after it and for `forward`.
2. After `forward`, the global forward hooks run first, then the forward hooks of the module in the order of
   registration (lines 1832-1848). A forward hook that returns a value other than `None` replaces the result for the
   hooks after it and for the caller.
3. torch adds the id of an `always_call` forward hook to `called_always_called_hooks` before it calls the hook. If a
   later forward hook raises, the `except Exception:` block (lines 1883-1914) skips the hooks in that set, so the
   earlier `always_call` hook does not run again, and the caller gets the exception of the later hook.
4. Results with `_install_hooks()` of [call_tracking.py](../../harness/call_tracking.py) (commit `d615133a`) and a
   recording handler, on `m = torch.nn.Identity()`:
   1. a global forward pre-hook that adds 1: `m(3)` returns 4, and the handler gets the start with the arguments
      `(4,)` and the end with the result 4;
   2. a forward hook registered after the harness hooks that adds 1: the caller gets 4, and the handler gets the start
      with `(3,)` and the end with the result 3;
   3. a forward hook registered after the harness hooks that raises `ValueError`: the caller gets the `ValueError`, the
      handler gets the end with the result 7 and no exception, and torch gives no warning;
   4. a pre-hook registered after the harness hooks with `prepend=True` that multiplies by 10: the caller gets 30, and
      the handler gets the start with `(30,)`.

## Consequences

1. The pre-hook of [component_paths.md](../component_paths.md), section 5.2.2, gets the arguments as the caller passed
   them only if no global forward pre-hook and no later `prepend=True` pre-hook replaces them. A replay `m(...)` runs a
   global pre-hook again on saved inputs that already hold its change.
2. A forward hook that code registers after the installation, for example the temporary CFG hook of the xDiT Chroma
   pipeline ([pipeline_chroma.py:79-90](../../../../xfuser/model_executor/pipelines/pipeline_chroma.py#L79-L90)), can
   replace the result after the harness ended the call: the capture then holds another result than the caller gets.
3. If such a later forward hook raises, the harness has already ended the call with a result, while the caller gets
   an exception; RL60 expects CALL_EXCEPTION for a call that raises.

## How the facts were established

Code reading of torch 2.13.0+git3369fa2, lines 1782-1914 of the file of fact 1, and an experiment on 2026-12-18 with
Python 3.12.3 and the same torch. The code is in [torch-hook-order-capture_code.md](torch-hook-order-capture_code.md).
