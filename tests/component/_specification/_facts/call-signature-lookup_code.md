# CPU probe for call-signature-lookup.md

```python
import functools
import inspect

def bound(x, *, flag=False):
    return x, flag

class HidingMeta(type):
    def __getattribute__(cls, name):
        if name == "__get__":
            raise AttributeError(name)
        return super().__getattribute__(name)

class Binder(metaclass=HidingMeta):
    def __get__(self, obj, owner=None):
        return bound
    def __call__(self, x):
        raise AssertionError("not bound")

class Hidden:
    __call__ = Binder()

class Override:
    def __init__(self, wrapped):
        self.wrapped = wrapped
    def __get__(self, obj, owner=None):
        def call(*args, **kwargs):
            return bound(*args, **kwargs)
        call.__wrapped__ = self.wrapped
        return call

class LikeCall(Hidden):
    __call__ = Override(bound)

class LikeInspect(Hidden):
    __call__ = Override(vars(Hidden)["__call__"])

for cls in (Hidden, LikeCall, LikeInspect):
    print(cls()(1, flag=True), inspect.signature(cls()), inspect.signature(cls().__call__))

class NoneSignature:
    def __call__(self, x, *, flag=False):
        return x, flag
    __call__.__signature__ = None

class NoneOverridden(NoneSignature):
    @functools.wraps(NoneSignature.__call__)
    def __call__(self, /, *args, **kwargs):
        return NoneSignature.__call__(self, *args, **kwargs)

print(inspect.signature(NoneSignature()), inspect.signature(NoneOverridden()))
```
