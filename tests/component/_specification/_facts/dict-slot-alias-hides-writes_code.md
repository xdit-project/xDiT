# Code of `dict-slot-alias-hides-writes.md`

Appendix of [dict-slot-alias-hides-writes.md](dict-slot-alias-hides-writes.md). Started with `PYTHONPATH` set to `xDiT/tests/component/`.

```python
import functools
import types

import torch

from harness import call_tracking as ct


class Base:
    __slots__ = ("state", "__dict__")

    def method(self):
        return "method"


class Owner(Base):
    __dict__ = Base.__dict__["state"]


other = Owner()
other.state = {}
object.__setattr__(other, "cb", lambda: "original")
descriptor = Owner.__dict__["__dict__"]
print(type(descriptor).__name__, descriptor.__name__, vars(other), other.cb())  # member_descriptor state {} original
root = types.SimpleNamespace(holder=types.SimpleNamespace(cb=other.method), good=types.SimpleNamespace(fn=lambda: 1))
result = ct.resolve_paths(root, ["holder.cb", "good.fn"])
print(list(result.errors), list(result.paths), other.cb())  # ['holder.cb'] ['good.fn'] method
for cls in (types.SimpleNamespace, types.ModuleType, types.FunctionType, functools.partial, Exception, torch.Tensor,
            torch.nn.Module, Base):
    found = ct._find_in_mro(cls, "__dict__")
    print(cls.__name__, type(found[1]).__name__, found[1].__name__)
```
