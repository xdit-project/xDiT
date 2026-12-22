# Code of `hidden-dict-owner-writes.md`

Run it with `python` in `xDiT/tests/component/`; it needs torch, but no GPU.

```python
import types

from harness.call_tracking import resolve_paths


def function():
    return "function"


class Forwarding:  # fact 1: no own __dict__, but __getattribute__ also forwards the read of __dict__
    def __init__(self, wrapped):
        object.__setattr__(self, "wrapped", wrapped)

    def __getattribute__(self, name):
        return getattr(object.__getattribute__(self, "wrapped"), name)


wrapped = types.SimpleNamespace(fn=function)
owner = Forwarding(wrapped)
print(resolve_paths(types.SimpleNamespace(owner=owner), ["owner.fn"]).errors)
real = Forwarding.__dict__["__dict__"].__get__(owner)
print(real["fn"] is not function, wrapped.fn is function, owner.fn is function)  # True True True


class OwnDict:  # fact 3
    __dict__ = property(lambda self: {})

    def method(self):
        return "method"


other = OwnDict()
other.cb = function
holder = types.SimpleNamespace(cb=other.method)
print(other.cb())  # function
print(resolve_paths(types.SimpleNamespace(holder=holder), ["holder.cb"]).errors)
print(other.cb())  # method
```
