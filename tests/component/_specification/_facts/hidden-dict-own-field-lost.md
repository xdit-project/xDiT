# The attribute test can replace a field of a forwarding owner, or leave the original value on it

This extends [hidden-dict-owner-writes.md](hidden-dict-owner-writes.md): facts 1-3.

## Facts

1. The owner object can also lose a value if it is the object before the element. Example: the class of `owner` defines a `__getattribute__` that forwards every read to the object in the field `wrapped` of `owner`, and the wrapped object has a callable attribute that is also named `wrapped`. For the path `owner.wrapped`, `resolve_paths()` at commit `9625f9ed` writes the test wrapper over the field of `owner`. After that, `vars(owner)` is the instance dictionary of the test wrapper, so the undo sees another state and writes the noted value, the callable attribute, into the field. The test wrapper does not stay, but the field no longer holds the wrapped object, and each read `owner.x` raises `AttributeError`. The path gets a path error.
2. If `vars(owner)` gives a new `dict` with the attributes of the wrapped object and of the owner together, the path to a plain function `fn` of the wrapped object has no path error at commit `9625f9ed`. The undo writes the original function into the real instance dictionary of the owner, which had no key `fn` before.
3. The state of the real instance dictionary under one name can be found without `vars()`: `object.__getattribute__(owner, name)` gives the value, and `object.__delattr__(owner, name)` raises `AttributeError` if the dictionary has no key `name`. The deletion needs a new write of the value if it did not raise. This works for a class with its own `__dict__`. For a class with only its own `__getattribute__`, `object.__getattribute__(owner, "__dict__")` gives the real instance dictionary.

Limits: the experiment used small fake classes. No class of these kinds is known in `xfuser/` or diffusers. The read in item: fact 3 runs the `__get__` of a class attribute, so it is only safe after the check for `__set__` and `__delete__`, and a function on the class gives a new bound method.

## Consequences

1. "The owner is not the object before the element" is not the only case in which a path check that uses `vars(owner)` replaces another value (item: fact 1).
2. With such a check, a path without a path error can also leave a key on such an owner (item: fact 2).
3. An exact undo for these owners is possible (item: fact 3), but it needs more code than a comparison of `vars(owner)`.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, on CPU, with `resolve_paths()` of [call_tracking.py](../../harness/call_tracking.py) at commit `9625f9ed`. The code is in [hidden-dict-own-field-lost_code.md](hidden-dict-own-field-lost_code.md).
