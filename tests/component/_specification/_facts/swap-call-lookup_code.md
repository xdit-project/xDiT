# CPU probe for swap-call-lookup.md

Run with `python -B` from `xDiT/tests/component/`.

```python
from types import SimpleNamespace as NS, FunctionType
from harness.call_tracking import resolve_paths, CallTracker

class Meta(type):
    def __getattribute__(cls, name):
        if name == "__call__":
            return lambda self, x: x + 9
        return super().__getattribute__(name)

class Target(metaclass=Meta):
    def __call__(self, x):
        return x + 1

class Callable:
    __class__ = FunctionType
    def __call__(self, *args):
        return len(args)

class ProxyTarget:
    __call__ = Callable()

class Observer:
    def call_started(self, *args):
        print("start", args)
    def call_ended(self, *args):
        print("end", args)

for x in (Target(), ProxyTarget()):
    root = NS(x=x)
    before = x(1)
    r = resolve_paths(root, ["x"])
    tracker = CallTracker(r, Observer())
    print(r.errors, tracker.interception_records(), before, x(1))
    with tracker.counting():
        print(x(1))
    print(tracker.replay_target("x")(1))
```
