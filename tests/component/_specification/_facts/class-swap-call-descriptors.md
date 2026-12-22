# An override that always passes the object breaks a `__call__` that is not a plain function

## Facts

1. Python calls `obj(...)` with the first `__call__` in `type(obj).__mro__`. If the type of that value has `__get__`,
   Python binds the value with `__get__(obj, type(obj))` and calls the result; otherwise it calls the value itself,
   without `obj`. `inspect.signature(obj)` of Python 3.12 does the same with `getattr_static(type(obj), '__call__')` and
   `_descriptor_get()` (`/usr/lib/python3.12/inspect.py`, line 2639 and the lines after it).
2. The binding is per object, but its result need not be: each read of a class method gives a new bound method, while
   a static method and a callable object without `__get__` give the same object for all instances. A descriptor that
   is not a function can also bind the object itself, for example `functools.partialmethod`.
3. An override that calls `cls.__call__(self, *args, **kwargs)` and is made with `functools.wraps(cls.__call__)`, as
   `_make_subclass()` of [call_tracking.py](../../harness/call_tracking.py) did at commit `d615133a`, agrees with item: fact 1
   only for a `__call__` that a read on the class returns unbound and that takes the object as its first argument, for
   example a plain function. Results of such an override, the same with counting on and with counting off, for one
   object before and after the class swap:
   1. `@staticmethod def __call__(x)`: before, `obj(3)` returns 3; after, it raises `TypeError` "Static.__call__()
      takes 1 positional argument but 2 were given", and `inspect.signature(obj)` changes from `(x)` to `()`.
   2. `@classmethod def __call__(cls, x)`: before, `obj(3)` returns `('Klass', 3)`; after, it raises `TypeError`
      "Klass.__call__() takes 2 positional arguments but 3 were given", and the signature changes from `(x)` to `()`.
   3. `__call__ = CallObj()`, where `CallObj` has `def __call__(self, *a)` and no `__get__`: before, the call
      `obj(3)` gives `a == (3,)`; after, it gives `a == (obj, 3)`, without an error.
4. With `_CallOverride` of call_tracking.py in the working tree on top of commit `c6c3e2fe`, the three objects of item: fact 3 give the results and the signature `(x)` (`(*a)` for `CallObj`) that they give without the class swap, with
   counting on and off, and the handler gets one start for the call with counting on.
5. With the same `_CallOverride`:
   1. a descriptor whose `__get__` raises `ValueError` for the object: the caller gets that `ValueError`, as without
      the class swap, and the handler gets no start, because the binding runs before the start;
   2. `_CallOverride` keeps the declaration that `_make_subclass()` found. After `S.__call__ =
      staticmethod(lambda x: x + 10)`, a new object of `S` returns 13 for 3, and an object that got the class swap
      before the replacement returns 3. The function override of a plain function reads `cls.__call__` at each call,
      so after `F.__call__ = lambda self, x: x + 10` on a class `F` with a plain `__call__`, both objects return 13.
6. A search of `xfuser/` and `/app/external/diffusers/src/` for `def __call__` directly after `@staticmethod` or
   `@classmethod`, and for a class-level assignment `__call__ = ...`, found nothing.

## Consequences

1. An override that always passes the object makes a tracked element of the class swap whose class has such a
   `__call__` raise `TypeError` or get wrong arguments in each call after the installation, also with counting off. The
   class swap test of the path checks ([component_paths_4.md](../component_paths_4.md): 4.2.4.2) does not show
   this, because it only assigns `__class__`.
2. An override that calls the original as Python does must take the first `__call__` of `cls.__mro__` and bind it with
   `type(value).__get__(value, obj, cls)` if that exists. It still needs one function for each object, also when the
   bound value is the same for all objects, because the call must reach the tracker with the object as the identity of
   the element.
3. A call whose binding raises before the start is not counted (item: fact 5.1). If the override keeps the declaration, as the
   probed `_CallOverride` did, a `__call__` that code replaces on the original class after the installation does not
   reach the objects of the class swap (item: fact 5.2). A lookup of the declaration at each call avoids this.

## How the facts were established

Experiment on 2026-12-18, Python 3.12.3, torch 2.13.0+git3369fa2, with `_install_class_swap()` of
[call_tracking.py](../../harness/call_tracking.py) and a handler that intercepts the object, and with a control override
that always passes the object. The code is in [class-swap-call-descriptors_code.md](class-swap-call-descriptors_code.md).
The binding results of item: fact 2 come from a probe of the same day that compared the bound values of two objects. The
search of item: fact 6 used
`grep -rnE -B1 'def __call__' --include='*.py' xfuser /app/external/diffusers/src | grep -E '@(staticmethod|classmethod)'`
and `grep -rnE '^\s+__call__\s*=' --include='*.py' xfuser /app/external/diffusers/src` in `xDiT/`.
