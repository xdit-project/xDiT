# `inspect.signature()` and a call can find different things in `__call__`

## Facts

1. A call binds the first `__call__` of the MRO with the first `__get__` in the MRO of its type. `inspect.signature(obj)` (`_descriptor_get()` in `inspect.py`) uses `__call__` as it is if `inspect.isclass(<__call__>)` is true, which an object with `__class__ = type` also satisfies. Otherwise, it looks for this `__get__` with `getattr(type(<__call__>), "__get__", ...)`, which a metaclass can redirect. With a metaclass that hid the `__get__`, `inspect.signature(obj)` gave the signature `(x)` of the descriptor. The call used the bound function, and `inspect.signature(obj.__call__)` gave its signature `(x, *, flag=False)`.
2. An override of `__call__` that binds as a call does, with the bound value as its `__wrapped__`, gave `(x, *, flag=False)` for both. With the descriptor as its `__wrapped__`, it gave `(x)` for both.
3. A plain `__call__(self, x, *, flag=False)` with `__signature__ = None` has the signature `(x, *, flag=False)`. `functools.wraps` copies the `None`, and an object with such an override had the signature `(*args, **kwargs)`.

## Consequences

1. An override like the one of the probe, whose `__get__` gives each read a function with the same `__wrapped__`, gave only one of the two signatures of an object of item: fact 1. The probe does not show whether another design can keep both. Diffusers reads `inspect.signature(self.processor.__call__)`.
2. A caller that passes keyword arguments only if the signature names them can then pass other arguments than without the override, in capture and replay alike.

## Evidence

The [CPU probe](call-signature-lookup_code.md) ran on CPython 3.12.3 with synthetic classes and without the harness.
