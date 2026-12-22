# Dictionary keys with their own equality during an attribute test

## Facts

1. `dict.get(attributes, name)` ran the `__eq__` of a key that had the hash of `name` and its own `__eq__`. The key was an object of a plain class or of a `str` subclass, with the same results. The write of the base setter also ran it.
2. The `__eq__` of the probe returned true only at its n-th run. For n = 1 and n = 2, `resolve_paths()` reported a path error and left the instance dictionary changed: with one more key, or without the original value. For n = 3 and n = 4, it left the dictionary unchanged. For n = 5, the comparison after the undo raised `RuntimeError`, and the dictionary was changed.

Limits: one synthetic owner, whose instance dictionary held the owner itself as a key.

## Consequences

1. Reading the real instance dictionary with the methods of `dict` is not enough to run no code of the owner.
2. The comparison after the undo uses the same lookup, so it can miss the change.

## Evidence

The [CPU probe](dict-key-equality_code.md) ran on CPython 3.12.3 with the resolver of the working tree on top of xDiT commit `80b5dcb0`, which compares the type of the `__dict__` descriptor by identity.
