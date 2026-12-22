# Attribute wrappers that the path checks accept, but that miss or break calls after the installation

## Facts

1. An object with `__getattr__` that forwards the reads of unknown attributes, for example `xFuserBaseWrapper` ([base_wrapper.py:24-30](../../../../xfuser/model_executor/base_wrapper.py#L24-L30)), and a plain function `fn` in the instance dictionary of the wrapped object: for the path `pipe.fn`, the owner object is the forwarding object, because a plain function has no `__self__`. The path passes the path checks. After the installation, `pipe.fn(x)` reaches the wrapper, and a call `self.fn(x)` in the wrapped object does not. For a bound method of the wrapped object, the owner is the wrapped object, and both calls reach the wrapper.
2. A path that goes on after an element of the attribute rule, for example `a.f.g`, where `f` is a plain function and `g` is a function in `vars(f)`: the path passes the path checks. If the wrapper of `f` is installed first, `functools.wraps` copies `vars(f)` with the original `g` into the wrapper of `f`. The later wrapper of `g` goes to `vars(f)`, so a call `a.f.g(x)` reads the original `g` from the wrapper of `f` and does not reach the wrapper of `g`. If only `g` is intercepted, or if the wrapper of `g` is installed before the wrapper of `f`, the call reaches it.
3. A path whose element before the last one is a class, for example `c.s`, where `c` holds the class `C`: the wrapper replaces the attribute of the class with a plain function. For a static method and for a class method, the call `C.s(x)` works and reaches the wrapper of `s`, but `C().s(x)` raises `TypeError`, because Python binds the wrapper to the object and the original gets one argument more. With `staticmethod(wrapper)` on the class for the static method, both calls work and reach the wrapper. For a plain function of the class, both calls also work with the plain wrapper. The class itself is also a tracked element of such a path. If its class swap is refused, as for a class with the metaclass `type`, it gets an attribute wrapper too: the attribute `c` then holds a function with a copy of `vars(C)`, so `isinstance(x, c)` raises `TypeError`. A call `c.s(x)` does not reach the wrapper of `s` if `s` is a static method of `C`, raises `TypeError` if it is a class method of `C`, and raises `AttributeError` if a base class of `C` defines `s`.

Limits: the experiment used small fake classes. A search of `xfuser/` for assignments of functions to attributes of model objects found functions only on the real objects, for example `vae.decode`, and none on an object that a path reaches only through a forwarding object. No xDiT path with the forms of item: facts 2-3 is known.

## Consequences

1. The limitation of [future_work/index_new.md](../future_work/index_new.md): 3 is not specific to compiled modules and not to compiled mode (item: fact 1).
2. The read through the path of [component_paths_4.md](../component_paths_4.md): 4.2.4.3.4 runs before any wrapper is installed, so it does not find item: fact 2. An installation that handles the last elements before the elements on the way to them avoids the miss, because the copy of `vars(f)` then holds the wrapper of `g`.
3. An attribute wrapper on a static method of a class needs the declaration `staticmethod(wrapper)` to keep the calls through the objects of the class. A class method probably needs the same treatment (not run).

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, on CPU, with `resolve_paths()` and `_install_attribute_wrapper()` of [call_tracking.py](../../harness/call_tracking.py). The code is in [attr-wrapper-accepted-misses_code.md](attr-wrapper-accepted-misses_code.md).
