# Code of `module-proxy-misses-hooks.md`

Appendix of [module-proxy-misses-hooks.md](module-proxy-misses-hooks.md). Run it in `tests/component`. For each object it prints the result of `isinstance()` and the mechanism that `resolve_paths()` chooses, then the starts of a call with hooks or the exception of their registration, and then the starts of a call with the class swap.

```python
from types import SimpleNamespace

import torch

from harness import call_tracking as ct


class Handler:
    def __init__(self):
        self.starts = []

    def counting_on(self):
        return True

    def element_of(self, obj):
        return "m"

    def start_call(self, element, args, kwargs):
        self.starts.append(element)
        return ct._NOT_SELECTED


class Proxy:
    def __init__(self, wrapped):
        vars(self)["wrapped"] = wrapped

    __class__ = property(lambda self: vars(self)["wrapped"].__class__)

    def __getattr__(self, name):
        return getattr(vars(self)["wrapped"], name)

    def __call__(self, *args):
        return vars(self)["wrapped"](*args)


class ClassAttribute:
    __class__ = torch.nn.Linear

    def __call__(self, x):
        return x


for make in (lambda: Proxy(torch.nn.Identity()), ClassAttribute):
    obj = make()
    tracked = ct.resolve_paths(SimpleNamespace(m=obj), ["m"]).paths["m"][0].tracked
    print(type(obj).__name__, isinstance(obj, torch.nn.Module), tracked.mechanism)
    handler = Handler()
    try:
        ct._install_hooks(obj, "m", handler)
        obj(torch.ones(1))
        print("starts with hooks:", handler.starts)
    except AttributeError as exception:
        print("AttributeError:", exception)
    obj, handler = make(), Handler()
    ct._install_class_swap(obj, ct._SubclassTable(), handler)
    obj(torch.ones(1))
    print("starts with the class swap:", handler.starts)
```
