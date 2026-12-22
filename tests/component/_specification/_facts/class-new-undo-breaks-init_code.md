# Code of `class-new-undo-breaks-init.md`

Appendix of [class-new-undo-breaks-init.md](class-new-undo-breaks-init.md). Started with `PYTHONPATH` set to `xDiT/tests/component/`.

```python
import types

from harness import call_tracking as ct


def attempt(call):
    try:
        return call()
    except Exception as exception:
        return f"{type(exception).__name__}: {exception}"


class WithInit:
    def __init__(self, x):
        self.x = x


class WithNew(WithInit):
    def __new__(cls, x):
        return super().__new__(cls)


for cls in (WithInit, WithNew):
    before = dict(vars(cls))
    result = ct.resolve_paths(types.SimpleNamespace(c=cls), ["c.__new__"])
    print(cls.__name__, result.errors, {k for k in vars(cls) if vars(cls)[k] is not before.get(k)}, attempt(lambda: cls(1).x))


class Plain:
    def __init__(self, x):
        self.x = x


type.__setattr__(Plain, "__new__", lambda *args: None)
type.__delattr__(Plain, "__new__")
print("without the harness:", attempt(lambda: Plain(1).x))
```
