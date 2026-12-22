# A built-in `__dict__` descriptor of a pure Python class can give another dictionary

This extends [instance-dict-without-vars.md](instance-dict-without-vars.md): fact 2 and its limits.

## Facts

1. A Python class can define `__dict__` with the descriptor of a slot, for example `__dict__ = Base.__dict__["state"]` in a subclass of `Base` with `__slots__ = ("state", "__dict__")`. The type of this descriptor is `types.MemberDescriptorType`, so a check of only the type accepts it. Its `__get__(obj)` gives the value of the slot, not the dictionary into which `object.__setattr__` writes.
2. For `holder.cb = other.method`, where `other` is such an object and `other.cb` holds another function, `resolve_paths()` gives a path error, finds no change to undo, and leaves its test wrapper in `other.cb`. After that, `other.cb()` calls `other.method`. The other paths of the call resolve on the changed object.
3. The attribute `__name__` of the descriptor of item: fact 1 is `state`. For `types.SimpleNamespace`, modules, functions, `functools.partial`, exceptions, tensors, `nn.Module` and a class with `"__dict__"` in `__slots__`, it is `__dict__`. With an additional check of this name, `resolve_paths()` refused the owner before the write, and `other.cb` kept its value.

Limits: the experiment used one fake class. No such class is known in `xfuser/` or diffusers. A C extension can still give another dictionary under the name `__dict__`.

## Consequences

1. The effect is not limited to C extensions.
2. If the base setter returned without an exception and the dictionary does not hold the value, the value is at another place in the object. This state shows after the write also for C extensions.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, torch 2.13, on CPU, with the uncommitted `resolve_paths()` after commit `ff4b2c5c`. The code is in [dict-slot-alias-hides-writes_code.md](dict-slot-alias-hides-writes_code.md).
