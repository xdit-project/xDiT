# Code of `class-owner-dispatch-binding.md`

Appendix of [class-owner-dispatch-binding.md](class-owner-dispatch-binding.md). Started with `PYTHONPATH` set to `xDiT/tests/component/`. Each line gives the result and the number of started calls for an object of `C` and for an object of `D`.

```python
import functools
import types

from harness import call_tracking as ct


class Handler:
    calls = 0

    def counting_on(self):
        return True

    def start_call(self, element, args, kwargs):
        self.calls += 1
        return ct._NOT_SELECTED


def attempt(call):
    try:
        return call()
    except Exception as exception:
        return type(exception).__name__


def make():
    class C:
        static = staticmethod(lambda x: x)
        partial_static = functools.partialmethod(staticmethod(lambda y, x: (y, x)), 7)
        partial_class = functools.partialmethod(classmethod(lambda cls, y, x: (cls.__name__, y, x)), 7)

        @classmethod
        def k(cls, x):
            return x

        @functools.singledispatchmethod
        def dispatch(self, x):
            return "default"

        @dispatch.register
        def _(self, x: int):
            return "int"

    C.alias = C.k  # a bound method as the class attribute

    class D(C):
        pass

    return C, D


def installed_form(cls, name, wrapper):  # component_paths_5.md: 5.4.2
    definition = ct._find_in_mro(cls, name)[1]
    unbound = isinstance(definition, (staticmethod, classmethod, types.ClassMethodDescriptorType))
    return staticmethod(wrapper) if unbound or not hasattr(type(definition), "__get__") else wrapper


for name in ("static", "partial_static", "partial_class", "dispatch", "alias"):
    for install in (False, True):
        C, D = make()
        handler = Handler()
        if install:
            tracked = ct.resolve_paths(types.SimpleNamespace(c=C), [f"c.{name}"]).paths[f"c.{name}"][-1].tracked
            wrapper = ct._make_attribute_wrapper(tracked.obj, name, handler)
            ct._base_set(C, name, installed_form(C, name, wrapper))
        results = []
        for obj in (C(), D()):
            before = handler.calls
            results.append((attempt(lambda: getattr(obj, name)(1)), handler.calls - before))
        print(name, "installed" if install else "original", results)
```
