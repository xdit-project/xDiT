# Code of `hidden-dict-own-field-lost.md`

Run it with `python` in `xDiT/tests/component/`; it needs torch, but no GPU.

```python
import types

from harness.call_tracking import resolve_paths


def function():
    return "function"


class Forwarding:  # facts 1 and 3: forwards every read to the object in its own field "wrapped"
    def __init__(self, wrapped):
        object.__setattr__(self, "wrapped", wrapped)

    def __getattribute__(self, name):
        return getattr(object.__getattribute__(self, "wrapped"), name)


inner = types.SimpleNamespace(wrapped=function, x=1)
owner = Forwarding(inner)
real = object.__getattribute__(owner, "__dict__")  # fact 3: the real instance dictionary
print(owner.x, real["wrapped"] is inner)  # 1 True
print(resolve_paths(types.SimpleNamespace(owner=owner), ["owner.wrapped"]).errors)
print(real["wrapped"] is function)  # True: the undo wrote the noted value over the field
try:
    print(owner.x)
except AttributeError as error:
    print("AttributeError:", error)


class Base:
    pass


read_dict = Base.__dict__["__dict__"].__get__


class Merged(Base):  # fact 2: vars() gives the attributes of the wrapped object and of the owner
    def __init__(self, wrapped):
        object.__setattr__(self, "wrapped", wrapped)

    @property
    def __dict__(self):
        return {**vars(self.wrapped), **read_dict(self)}

    def __getattr__(self, name):
        return getattr(self.wrapped, name)


owner = Merged(types.SimpleNamespace(fn=function))
print(list(read_dict(owner)))  # ['wrapped']
print(resolve_paths(types.SimpleNamespace(owner=owner), ["owner.fn"]).errors)  # {}
print(list(read_dict(owner)), read_dict(owner)["fn"] is function)  # ['wrapped', 'fn'] True


class OwnDict:  # fact 3
    __dict__ = property(lambda self: {})
    cb = "class"


def real_state(owner, name):
    value = object.__getattribute__(owner, name)
    try:
        object.__delattr__(owner, name)
    except AttributeError:
        return "no key"
    object.__setattr__(owner, name, value)
    return value


without, with_key = OwnDict(), OwnDict()
with_key.cb = "instance"
print(real_state(without, "cb"), "/", real_state(with_key, "cb"))  # no key / instance
```
