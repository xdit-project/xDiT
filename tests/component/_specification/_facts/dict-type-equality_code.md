# CPU probe for dict-type-equality.md

Run with `python -B` from `xDiT/tests/component/`.

```python
from types import SimpleNamespace as NS, FunctionType
from harness.call_tracking import resolve_paths, CallTracker

class Equal(type):
    def __eq__(cls, other):
        return True

class Mask(metaclass=Equal):
    __name__ = "__dict__"
    def __get__(self, obj, owner=None):
        return {}

class Owner:
    __dict__ = Mask()
    def method(self):
        return "method"

o = Owner()
o.fn = lambda: "original"
root = NS(holder=NS(fn=o.method))
print(o.fn())
r = resolve_paths(root, ["holder.fn"])
print(r.errors, o.fn())
```
