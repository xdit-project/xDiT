# A module with the harness hooks cannot be pickled

## Facts

1. After `_install_hooks(m, ...)` of [call_tracking.py](../../harness/call_tracking.py) (commit `d615133a`) on
   `m = torch.nn.Identity()`, `pickle.dumps(m)` and `torch.save(m, io.BytesIO())` raise `AttributeError` "Can't pickle
   local object '_install_hooks.<locals>.forward_hook'". The reason: torch keeps the hooks in dictionaries in the
   instance dictionary of the module, and pickle saves a function by its qualified name, which for a local function
   holds `<locals>`.
2. In the same experiment, two cases of the other mechanisms:
   1. an object of a class whose `__reduce__` returns `(R, ())`, where `R` is the original class, pickles after the
      class swap, because pickle then saves `R` and not the subclass;
   2. a dataclass instance whose bound method `meth` has an attribute wrapper in its instance dictionary fails
      `pickle.dumps((d,))` and `torch.save((d,), ...)` with `PicklingError` "Can't pickle <function D.meth ...>: it's
      not the same object as __main__.D.meth", also inside a tuple.

## Consequences

1. Code that pickles a whole tracked module, or data that contains it, fails while the hooks stay installed, that is
   until the rank ends ([component_paths.md](../component_paths.md), section 5.1.4); the error names a local function
   of the harness.
2. The class swap and the attribute wrapper break only the default pickling; a class with its own `__reduce__`,
   `__reduce_ex__` or `__getstate__` that leaves out the subclass or the wrapper keeps pickling.
3. A dataclass that the inputs of a call hold (FD30.3) and that is the owner of an attribute wrapper makes the
   `torch.save()` of the capture fail.

## How the facts were established

Experiment on 2026-12-18, Python 3.12.3, torch 2.13.0+git3369fa2, with `_install_hooks()`, `_install_class_swap()`
and `_install_attribute_wrapper()` of [call_tracking.py](../../harness/call_tracking.py) and a handler that records
the calls. The code is in [hooked-module-breaks-pickle_code.md](hooked-module-breaks-pickle_code.md).
