# Code of `class-owner-c-classmethod.md`

Appendix of [class-owner-c-classmethod.md](class-owner-c-classmethod.md). Started with `PYTHONPATH` set to `xDiT/tests/component/`.

```python
import types
from collections import OrderedDict

from harness import call_tracking as ct


def attempt(call):
    try:
        return call()
    except Exception as exception:
        return f"{type(exception).__name__}: {exception}"


def install(cls, name, static):
    root = types.SimpleNamespace(c=cls)
    tracked = ct.resolve_paths(root, [f"c.{name}"]).paths[f"c.{name}"][-1].tracked
    wrapper = ct._make_attribute_wrapper(tracked.obj, None)
    ct._base_set(cls, name, staticmethod(wrapper) if static else wrapper)


for base in (dict, OrderedDict):  # fact 1
    for static in (False, True):
        class State(base):
            pass

        definition = ct._find_in_mro(State, "fromkeys")[1]
        before = attempt(lambda: State().fromkeys("ab"))
        install(State, "fromkeys", static)
        print(type(definition).__name__, hasattr(type(definition), "__get__"), "staticmethod:", static)
        print("  ", before, "|", attempt(lambda: State.fromkeys("ab")), "|", attempt(lambda: State().fromkeys("ab")),
              "|", attempt(lambda: State().fromkeys("ab", 1)))


class Meta(type):
    def who(cls):
        return cls.__name__


class A(metaclass=Meta):
    @classmethod
    def k(cls):
        return cls.__name__


class B(A):
    @classmethod
    def k(cls):
        return super().k()


print(B.who(), B.k())  # B B
install(A, "who", False)  # fact 2: the MRO of A has no definition
install(A, "k", True)  # fact 3
print(B.who(), B.k())  # A A


class Holder:
    @classmethod
    def make(cls, x):
        return x


holder = Holder()
wrapper = ct._make_attribute_wrapper(holder.make, None)
for value in (wrapper, staticmethod(wrapper)):  # fact 4
    ct._base_set(Holder, "make", value)
    print(type(value).__name__, holder.make is wrapper)
```
