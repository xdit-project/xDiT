# `staticmethod(wrapper)` on a class changes class methods for subclasses, and other attributes also need it

This extends [attr-wrapper-accepted-misses.md](attr-wrapper-accepted-misses.md): facts 2-3.

## Facts

1. An attribute wrapper replaces a class method `k` of the class `C`, and it calls the original value `C.k`. With `staticmethod(wrapper)` on `C`, the calls `C.k(x)` and `C().k(x)` give the original result. A class `D` that inherits `k` from `C` gets another result: `D.k(x)` and `D().k(x)` then pass `C` as `cls`, not `D`. No exception shows this. Reason: `C.k` is already bound to `C`.
2. A plain wrapper function on the class breaks more than static and class methods. If the class attribute is a builtin function, a `functools.partial` object or a class, a call through an object of the class passes the object as one more argument. In the runs, `len` raised `TypeError`, and the other two silently got the additional argument. With `staticmethod(wrapper)`, all these calls gave the original result.
3. For a plain function and for a `functools.partialmethod` object, the plain wrapper gives the original results. `staticmethod(wrapper)` breaks the calls of the `partialmethod` object through an object of the class (`TypeError`).
4. The rule "`staticmethod(wrapper)` for a static method, for a class method and for a definition whose type has no `__get__`, otherwise the plain wrapper" gave the original results for the seven kinds of item: facts 1-3, except for the subclass calls of item: fact 1.
5. If `c` holds a class with the metaclass `type`, and the wrapper on this class is installed before the wrapper of `c`, the calls `c.s(x)`, `c.k(x)` and `c.m(obj, x)` reach the wrappers of a static method, a class method and a plain function, also if a base class defines them. Through the wrapper of `c`, a class method without its own wrapper raises `TypeError`, an inherited attribute without its own wrapper raises `AttributeError`, and `isinstance(x, c)` raises `TypeError`.

Limits: the runs used small fake classes. No xDiT path through a class is known. In Python 3.12, a `functools.partial` object has no `__get__`.

## Consequences

1. A rule that names only static and class methods is not complete (item: fact 2).
2. For a class method, `staticmethod(wrapper)` can change the result of the model without an error (item: fact 1). A correct wrapper must bind the original declaration to the class of each read.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, torch 2.13, on CPU, with `resolve_paths()` and `_make_attribute_wrapper()` of [call_tracking.py](../../harness/call_tracking.py). The code is in [class-owner-wrapper-binding_code.md](class-owner-wrapper-binding_code.md).
