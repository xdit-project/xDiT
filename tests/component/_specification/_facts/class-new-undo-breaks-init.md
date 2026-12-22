# A write and a deletion of `__new__` on a class leave the class without a working constructor

## Facts

1. If a class defines `__init__` with arguments and inherits `__new__` from `object`, then `type.__setattr__(cls, "__new__", f)` and after it `type.__delattr__(cls, "__new__")` give a class whose namespace is as before, but each call `cls(1)` raises `TypeError: object.__new__() takes exactly one argument (the type to instantiate)`. This also occurs without the harness.
2. The attribute test of `resolve_paths()` makes these two calls for a path such as `c.__new__`, where `c` holds the class. The path has no path error, the comparison of the namespace after the undo finds the original state, and the class can no longer be constructed. The code at commit `9625f9ed` has the same effect.
3. If the class defines its own `__new__`, the undo writes the noted value again, and the class still works.

Limits: the runs used small fake classes. No xDiT path through a class is known, and a path that ends with `__new__` is unusual. Probable reason (not checked in the source of CPython): the deletion does not restore the C slot for `__new__` of the class.

## Consequences

1. A comparison of the instance dictionary does not prove that an undo on a class restored its behavior.
2. To refuse the name `__new__` for an owner that is a class would avoid the effect.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, on CPU, with the uncommitted `resolve_paths()` after commit `ff4b2c5c`. The code is in [class-new-undo-breaks-init_code.md](class-new-undo-breaks-init_code.md).
