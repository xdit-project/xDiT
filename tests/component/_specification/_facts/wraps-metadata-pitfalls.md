# `functools.wraps` can raise or copy a signature with the receiver

## Facts

1. `functools.update_wrapper()` of Python 3.12 (`/usr/lib/python3.12/functools.py`, lines 32-61), which
   `functools.wraps()` calls, sets `__module__`, `__name__`, `__qualname__`, `__doc__`, `__annotations__` and
   `__type_params__` of the wrapper from the wrapped object, updates the `__dict__` of the wrapper with the `__dict__`
   of the wrapped object, and sets `__wrapped__` last. A function accepts only a `str` as its `__name__`, so a wrapped
   object whose `__name__` is not a `str`, for example an object of a class with `__name__ = None`, makes it raise
   `TypeError` "__name__ must be set to a string object".
2. A bound method passes the reads of the attributes that it does not have on to its function, also the read of
   `__dict__`. So `functools.wraps(bound_method)` copies an explicit `__signature__` of the function, which holds the
   receiver (`self` or `cls`), into the `__dict__` of the wrapper.
3. `inspect.signature()` of Python 3.12 (`/usr/lib/python3.12/inspect.py`, lines 2493-2529) stops at an object that has
   `__signature__` before it follows `__wrapped__`, and it removes the receiver only for a bound method. A wrapper with
   the `__signature__` of item: fact 2 therefore gives the signature with the receiver. A wrapper without it gives the
   signature of the object in `__wrapped__`.
4. Results of the controls of the appendix, which make the function of the descriptor override of the class swap and
   the attribute wrapper with the default `functools.wraps`, as
   [call_tracking.py](../../harness/call_tracking.py) did before the fix of 2026-12-18:
   1. for a bound value whose `__name__` is not a `str`, for example the object `Target()` of a class with
      `__name__ = None` and `def __call__(self, x)`, the function cannot be made: the `TypeError` of item: fact 1. Before the
      fix, `_CallOverride.__get__()` made this function at each read, so each call of an object of
      `class Component: __call__ = Target()` raised after the class swap, with counting on and off, and the handler
      got no start;
   2. for `@classmethod def __call__(cls, x, *, k=2)` whose function has an explicit `__signature__`, the signature of
      the function changes from `(x, *, k=2)` to `(cls, x, *, k=2)`;
   3. for the bound method `owner.method`, where `def method(self, x)` has an explicit `__signature__`, the signature
      changes from `(x)` to `(self, x)`.
5. Results with call_tracking.py after the fix, in which the function of `_CallOverride` has only
   `call.__wrapped__ = bound`, and the attribute wrapper is made with `functools.wraps(original)` and then drops the
   copied `__signature__`:
   1. the object of item: fact 4.1 returns 3 after the class swap, with counting on and off, and the handler gets one start
      for the call with counting on;
   2. the objects of item: facts 4.2-4.3 keep the signatures `(x, *, k=2)` and `(x)`, and their calls work;
   3. `_make_attribute_wrapper()` of `Target()` still raises the `TypeError` of item: fact 1 when it makes the wrapper;
   4. a plain function `def __call__(self, x)` with an explicit `__signature__` keeps the signatures `(x)` of the
      object and of `obj.__call__`, and `(self, x)` of `type(obj).__call__`, with the function override, because it is
      a function on the class, and `inspect` binds it as it binds the original;
   5. an attribute wrapper made with `functools.wraps(original, updated=())` also gives the right signatures, but a
      custom attribute of the original function is then missing on the wrapper (in-memory probe of the same day).

## Consequences

1. An interception that makes its function at each call must not copy the names of the original with
   `functools.wraps()`: a valid callable then fails in each call, also with counting off (CP85.2.1).
2. A wrapper of a bound method must not keep a `__signature__` that `functools.wraps()` copied from the function
   (CP85.2.1, CP85.3); `__wrapped__` alone gives the right signature.
3. A callable whose `__name__` is not a `str` makes the creation of the attribute wrapper raise, also the creation of
   the test wrapper of the path checks ([component_paths_4.md](../component_paths_4.md): 4.2.4.3). Such an object
   reaches the attribute rule only if the class swap does not apply to it.

## How the facts were established

Code reading of the two Python 3.12.3 files of item: facts 1, 3, and an experiment on 2026-12-18 with Python 3.12.3 and
torch 2.13.0+git3369fa2, with control functions and with `_install_class_swap()`, `_make_attribute_wrapper()` and
`_install_attribute_wrapper()` of [call_tracking.py](../../harness/call_tracking.py). item: fact 5.4 comes from a run of the
same day with the same objects. The code is in
[wraps-metadata-pitfalls_code.md](wraps-metadata-pitfalls_code.md).
