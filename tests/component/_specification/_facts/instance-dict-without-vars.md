# The real instance dictionary can be found without `vars()` and without code of the class

This extends [hidden-dict-own-field-lost.md](hidden-dict-own-field-lost.md): fact 3, with a read that does not use the attribute lookup of the object.

## Facts

1. `type.__dict__["__mro__"].__get__(cls)` and `type.__dict__["__dict__"].__get__(cls)` give the real method resolution order and the real namespace of a class. They do so also if the metaclass defines a `__getattribute__` that raises for `__mro__`, `__dict__` and `__set__`.
2. If the first `__dict__` in the namespaces of the MRO of `type(obj)` is of the type `types.GetSetDescriptorType` or `types.MemberDescriptorType`, its `__get__(obj)` gave the dictionary into which `object.__setattr__` writes, in each run kind of object: a plain object, an object with `"__dict__"` in `__slots__`, an object whose class forwards `__getattribute__`, `nn.Module`, a module of `torch.compile` and of `torch.jit.script`, a tensor, a parameter, a function, `functools.partial`, `unittest.mock.Mock`, an exception, and an object of a `dict` subclass.
3. `types.SimpleNamespace` objects and module objects have a member descriptor, the others of item: fact 2 a getset descriptor. A check for only one of the two types refuses normal objects.
4. If the class defines its own `__dict__`, for example as a property, this definition is the first one in the MRO. `int`, builtin functions and classes with only empty `__slots__` have no `__dict__` in the MRO.
5. For an object of a `threading.local` subclass, the descriptor gives a dictionary, but `object.__setattr__` raises `TypeError`.
6. The dictionary can be an object of a `dict` subclass. `dict.get(attributes, name, default)` does not run an overridden `get`.

Limits: the runs used one object of each kind. A C extension can define a getset descriptor `__dict__` that gives another dictionary; no such type was searched for.

## Consequences

1. A test that writes an attribute and undoes the write can read the state with item: facts 1-2 and 6, so a forwarding `__getattribute__`, a `dict` subclass or a metaclass cannot hide the write.
2. For a class with its own `__dict__`, the test can refuse the object before the write.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, torch 2.13, on CPU. The code is in [instance-dict-without-vars_code.md](instance-dict-without-vars_code.md).
