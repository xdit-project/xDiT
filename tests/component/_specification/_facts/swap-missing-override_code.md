# Experiment for [swap-missing-override.md](swap-missing-override.md)

Run with `python -I -B` on CPU.

```python
class SameName(type):
    def __new__(meta, name, bases, namespace):
        if bases and bases[0].__name__ == name:
            return bases[0]
        return super().__new__(meta, name, bases, namespace)

class Cached(metaclass=SameName):
    def __call__(self):
        return "original"

class Rewritten:
    def __call__(self):
        return "original"
    def __init_subclass__(cls):
        cls.__call__ = Rewritten.__call__

for base in (Cached, Rewritten):
    def replacement(self):
        return "override"
    obj = base()
    candidate = type(base)(base.__name__, (base,), {
        "__module__": base.__module__, "__qualname__": base.__qualname__,
        "__slots__": (), "__call__": replacement,
    })
    object.__dict__["__class__"].__set__(obj, candidate)
    print(base.__name__, candidate is base, type(obj) is candidate,
          vars(candidate)["__call__"] is replacement, obj())
```
