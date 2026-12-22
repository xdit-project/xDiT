# On a class, a wrapper of a C class method also needs `staticmethod`, and metaclass methods and `super()` get the wrong class

This extends [class-owner-wrapper-binding.md](class-owner-wrapper-binding.md): facts 1 and 4.

## Facts

1. A class method that a C type defines, for example `dict.fromkeys` or `OrderedDict.fromkeys`, is an object of the type `types.ClassMethodDescriptorType`. This type is not `classmethod`, and it has a `__get__`. Thus the rule of class-owner-wrapper-binding.md: fact 4 writes the plain wrapper for a Python class that inherits such a method. After that, a call through an object of the class passes the object as one more argument: for `class State(dict)`, `State().fromkeys("ab")` returned `{}` and not `{'a': None, 'b': None}`, without an exception, and `State().fromkeys("ab", 1)` raised `TypeError`. With `staticmethod(wrapper)`, all calls through the class and through its objects gave the original result.
2. A method that the metaclass defines is a bound method whose `__self__` is the class, so the class is the owner object, and the MRO of the class has no definition of the attribute. The wrapper on the class `A` also hides the metaclass method for each subclass `B`: `B.who()` then got `A` as `cls`, without an exception.
3. If a subclass `B` overrides a class method of `A` and calls `super().k()`, this call reaches the wrapper on `A` and gets `A` as `cls`, not `B`. Thus the wrong `cls` is not limited to subclasses that inherit the method without an override.
4. For the path `holder.make`, where `make` is a class method and `holder` an object of the class, the read through the path returned the test wrapper itself if the class held `staticmethod(wrapper)`, and a new bound method if the class held the plain wrapper. Thus the form of the test wrapper decides if this path passes the path checks.

Limits: the runs used small fake classes. No xDiT path through a class is known. A scan of the classes that `import torch, diffusers` loads found 84 definitions of the type `classmethod_descriptor`; 48 of them are `__class_getitem__`, and others are `fromkeys`, `fromhex`, `fromisoformat` and `from_bytes`. `FrozenDict` of diffusers inherits `fromkeys`. A descriptor of another type whose `__get__` ignores the object has the effect of item: fact 1 too.

## Consequences

1. The statement that only `staticmethod` objects, `classmethod` objects and definitions without `__get__` need `staticmethod(wrapper)` is not correct.
2. A path test and an installation that write different forms of the wrapper can come to different results for a class method that the path reads through an object.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, torch 2.13, on CPU, with the uncommitted `resolve_paths()` and `_make_attribute_wrapper()` after commit `ff4b2c5c`. The code is in [class-owner-c-classmethod_code.md](class-owner-c-classmethod_code.md).
