# An owner whose `vars()` is another dictionary keeps the test wrapper, which can replace a real value

This extends [own-class-attribute-swap.md](own-class-attribute-swap.md): fact 4.

## Facts

1. `vars(owner)` reads the attribute `__dict__` of the object, so it runs a `__getattribute__` that the class defines. For an owner whose class defines `__getattribute__` and forwards every read to a wrapped object, but does not define its own `__dict__`, `vars(owner)` is the instance dictionary of the wrapped object. `object.__setattr__(owner, name, f)` still writes into the real instance dictionary of the owner.
2. For a path to a plain function `fn` of the wrapped object of item: fact 1, `resolve_paths()` at commit `9625f9ed` gives a path error ("after the write, vars(owner) does not hold the wrapper"), and the test wrapper stays in the real instance dictionary of the owner. The wrapped object does not change. A read `owner.fn` still gives the original function, because it is also forwarded.
3. If the owner object is not the object before the element, the write can replace another value. Example: the class of `other` defines `__dict__` as a property that returns a new `dict`, `other.cb` holds a function `g`, and `holder.cb = other.method`. At commit `9625f9ed`, the path check of `holder.cb` writes the wrapper of `other.method` to `other.cb`, finds no change in `vars(other)`, and restores nothing. After that, `other.cb()` calls `other.method`, not `g`.

Limits: the experiment used small fake classes. No class of these kinds is known in `xfuser/` or diffusers.

## Consequences

1. The condition "the class of the owner defines its own `__dict__`" does not cover each owner on which a test wrapper stays if the undo compares `vars(owner)`: a class with its own `__getattribute__` has the same effect.
2. The wrapper that stays does not always call the value that the attribute held before (item: fact 3), so such a path check can change the behavior of the model.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, on CPU, with `resolve_paths()` of [call_tracking.py](../../harness/call_tracking.py) at commit `9625f9ed`. The code is in [hidden-dict-owner-writes_code.md](hidden-dict-owner-writes_code.md).
