# An attribute wrapper has its own `__wrapped__` and hides attributes that are not in the original's `__dict__`

This extends [attr-wrapper-accepted-misses.md](attr-wrapper-accepted-misses.md): facts 2-3.

## Facts

The attribute wrapper is a function made with `functools.wraps(<original value>)` ([component_paths_5.md](../component_paths_5.md): 5.4.2). `functools.wraps` copies the `__dict__` of the original value and then sets `__wrapped__` to the original value.

1. `f` is a function made with `functools.wraps(inner)`. Without the harness, `a.f.__wrapped__(x)` calls `inner`. With an attribute wrapper on `a.f`, it calls the original `f`, without an exception.
2. The path `a.f.__wrapped__` passes the path checks. After the installation, a call through the path calls the original `f` and does not reach the wrapper of the last element, although the wrapper of the last element was installed before the wrapper of `f`.
3. For a decorated method with an attribute wrapper, `vae.decode.__wrapped__(vae, 1)` passes `vae` two times, because `__wrapped__` is then the bound original method, which adds `vae` again. For `decode(self, z)`, it raises `TypeError`. For `decode(self, z, return_dict=True)`, it runs with `z=vae` and `return_dict=1`, without an exception.
4. The wrapper of a `functools.partial` object has no `args`, `func` or `keywords`: a read raises `AttributeError`. The wrapper of a bound method has no `__self__`. These attributes are not in the `__dict__` of the original value.

Limits: the runs used small fake classes. A search for `__wrapped__` in the Python files of `xfuser/` and of `diffusers/src` found only two comments. A search of `xfuser/` for reads of `.func` and `.keywords` found none; `.args` was not searched.

## Consequences

1. Tracking a decorated function can change what the model runs, without an exception, if model code calls its `__wrapped__`.
2. A case on a path that ends with `__wrapped__` of a function gets NOT_REACHED or misses calls. No order of the installation avoids this.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, on CPU, with `resolve_paths()` and `_install_attribute_wrapper()` of [call_tracking.py](../../harness/call_tracking.py). The code is in [attr-wrapper-own-attributes_code.md](attr-wrapper-own-attributes_code.md). A run of the same day with `CallTracker` and the two signatures of item: fact 3 gave the silent case and the missing `__self__`.
