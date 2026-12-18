# Probe code of type-call-uses-base-metaclass.md

Run with `python -I probe_type.py` (Python 3.12.3).

```python
import abc, sys

def make(cls, form):
    ns = {"__module__": cls.__module__, "__qualname__": cls.__qualname__, "__slots__": (),
          "__call__": lambda self, *a, **k: cls.__call__(self, *a, **k)}
    return (type if form == "type" else type(cls))(cls.__name__, (cls,), ns)

class A(abc.ABC):
    @abc.abstractmethod
    def run(self): ...
    def __call__(self): return 1

calls = []
class LoggingMeta(type):
    def __new__(mcls, name, bases, ns, **kw):
        calls.append(("new", name)); return super().__new__(mcls, name, bases, ns)
    def __init__(cls, name, bases, ns, **kw):
        calls.append(("init", name)); super().__init__(name, bases, ns)
class B(metaclass=LoggingMeta):
    def __call__(self): return 2

class InitOnlyMeta(type):
    def __init__(cls, name, bases, ns):
        calls.append(("init-only", name)); super().__init__(name, bases, ns)
class C(metaclass=InitOnlyMeta):
    def __call__(self): return 3

class MetaMeta(type):
    def __call__(mcls, *args, **kw):
        calls.append(("metameta-call", args[0])); return super().__call__(*args, **kw)
class D_Meta(type, metaclass=MetaMeta):
    pass
class D(metaclass=D_Meta):
    def __call__(self): return 4

for cls in (A, B, C, D):
    for form in ("type", "type(cls)"):
        calls.clear()
        sub = make(cls, form)
        print(cls.__name__, form, type(sub).__name__, calls)
print(sys.version.split()[0])
```
