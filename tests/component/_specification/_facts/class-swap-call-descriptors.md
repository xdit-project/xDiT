# The class swap breaks a `__call__` that is not a plain function

## Facts

1. Python calls `obj(...)` with the first `__call__` in `type(obj).__mro__`. If the type of that value has `__get__`,
   Python binds the value with `__get__(obj, type(obj))` and calls the result; otherwise it calls the value itself,
   without `obj`. `inspect.signature(obj)` of Python 3.12 does the same with `getattr_static(type(obj), '__call__')` and
   `_descriptor_get()` (`/usr/lib/python3.12/inspect.py`, line 2639 and the lines after it).
2. The override of `_make_subclass()` in [call_tracking.py](../../harness/call_tracking.py) (commit `d615133a`) calls
   `cls.__call__(self, *args, **kwargs)` and is made with `functools.wraps(cls.__call__)`. This agrees with fact 1 only
   for a `__call__` that a read on the class returns unbound and that takes the instance as its first argument, for
   example a plain function.
3. Results, the same with counting on and with counting off, for one object before and after the class swap:
   1. `@staticmethod def __call__(x)`: before, `obj(3)` returns 3; after, it raises `TypeError` "Static.__call__()
      takes 1 positional argument but 2 were given", and `inspect.signature(obj)` changes from `(x)` to `()`.
   2. `@classmethod def __call__(cls, x)`: before, `obj(3)` returns `('Klass', 3)`; after, it raises `TypeError`
      "Klass.__call__() takes 2 positional arguments but 3 were given", and the signature changes from `(x)` to `()`.
   3. `__call__ = CallObj()`, where `CallObj` has `def __call__(self, *a)` and no `__get__`: before, the call
      `obj(3)` gives `a == (3,)`; after, it gives `a == (obj, 3)`, without an error.
4. A search of `xfuser/` and `/app/external/diffusers/src/` for `def __call__` directly after `@staticmethod` or
   `@classmethod`, and for a class-level assignment `__call__ = ...`, found nothing.

## Consequences

1. A tracked element of the class swap whose class has such a `__call__` raises `TypeError` or gets wrong arguments
   in each call after the installation, also with counting off. The class swap test of the path checks
   ([component_paths.md](../component_paths.md), section 4.2.4.2) does not show this, because it only assigns
   `__class__`.
2. An override that calls the original as Python does must take the first `__call__` of `cls.__mro__` and bind it
   with `type(value).__get__(value, obj, cls)` if that exists; a correct signature then needs the bound value, which
   exists only per object.

## How the facts were established

Experiment on 2026-12-18, Python 3.12.3, torch 2.13.0+git3369fa2, with `_SubclassTable` and `_install_class_swap()`
of [call_tracking.py](../../harness/call_tracking.py) and a handler that intercepts the object. The code is in
[class-swap-call-descriptors_code.md](class-swap-call-descriptors_code.md). The search of fact 4 used
`grep -rnE -B1 'def __call__' --include='*.py' xfuser /app/external/diffusers/src | grep -E '@(staticmethod|classmethod)'`
and `grep -rnE '^\s+__call__\s*=' --include='*.py' xfuser /app/external/diffusers/src` in `xDiT/`.
