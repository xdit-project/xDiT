# Code of `own-class-attribute-swap.md`

Run it with `python`; it needs no torch and no GPU. For each kind of object it writes `__class__` with both setters and prints what changed.

```python
import threading
from unittest import mock


class Wrapped:
    def __call__(self):
        return 1


class ForwardingClass:  # as a proxy whose __class__ property forwards the read and the write
    def __init__(self, wrapped):
        vars(self)["wrapped"] = wrapped

    @property
    def __class__(self):
        return vars(self)["wrapped"].__class__

    @__class__.setter
    def __class__(self, cls):
        vars(self)["wrapped"].__class__ = cls


class ClassAttribute:  # the isinstance() trick with a class attribute
    __class__ = Wrapped


class SilentSetter:
    __class__ = property(lambda self: SilentSetter, lambda self, cls: None)


class CallableLocal(threading.local):
    pass


direct_set = object.__dict__["__class__"].__set__
for make in (lambda: ForwardingClass(Wrapped()), ClassAttribute, SilentSetter, CallableLocal, mock.Mock):
    for label, write in (("base setter", lambda o, c: object.__setattr__(o, "__class__", c)), ("direct", direct_set)):
        obj = make()
        cls = type(obj)
        sub = type(cls)(cls.__name__, (cls,), {"__slots__": ()})
        try:
            write(obj, sub)
        except Exception as exception:
            print(cls.__name__, label, type(exception).__name__)
            continue
        swapped = type(obj) is sub
        wrapped = vars(obj).get("wrapped")
        print(cls.__name__, label, "swapped", swapped, "| key in vars", "__class__" in vars(obj),
              "| wrapped keeps its class", wrapped is None or type(wrapped) is Wrapped)
        if swapped:
            write(obj, cls)
            assert type(obj) is cls


class OtherDict:  # vars() of its objects is not their instance dictionary
    __dict__ = property(lambda self: {})

    def method(self):
        return 1


owner = OtherDict()
object.__setattr__(owner, "method", len)
print("OtherDict", vars(owner), owner.method is len)
object.__delattr__(owner, "method")
print("after the base deleter", owner.method())
```
