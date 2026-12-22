# On a class, a plain wrapper changes `singledispatchmethod` silently, and calls through objects count

This extends [class-owner-wrapper-binding.md](class-owner-wrapper-binding.md): facts 3-4 and [class-owner-c-classmethod.md](class-owner-c-classmethod.md): fact 1.

## Facts

The attribute wrapper is on the class `C` in the form of [component_paths_5.md](../component_paths_5.md): 5.4.2, and it calls the original value `C.<name>`. `D` is a subclass of `C`.

1. `functools.singledispatchmethod`: the plain wrapper gets the object as the first argument, and the original value selects the implementation by the type of this object, not by the type of the real first argument. `C().dispatch(1)` and `D().dispatch(1)` returned the result of the default implementation and not of the `int` implementation, without an exception. The `__get__` of this descriptor does not ignore the object.
2. `functools.partialmethod` around a `staticmethod` or a `classmethod` object: `C().p(1)` and `D().p(1)` raised `TypeError` with the plain wrapper, because the object is one more argument. A `partialmethod` object around a plain function needs the plain wrapper (class-owner-wrapper-binding.md: fact 3), so the type `partialmethod` alone does not decide the form.
3. A bound method that is itself the class attribute (`C.alias = C.k`) has no `__get__` in its type in Python 3.12, so it gets `staticmethod(wrapper)`, and its calls gave the original results.
4. The wrapper starts a call for each call through an object of `C` or of `D`, also for a static method, although [requirements_CP.md](../requirements_CP.md): CP15.2 counts only the calls that read the attribute on the owner object, here `C`.

Limits: the runs used small fake classes. No xDiT path through a class is known. A search of the Python files of `xfuser/` and of diffusers found neither `singledispatchmethod` nor `partialmethod`. The classes that `import torch, diffusers, transformers` loads held two `partialmethod` objects, both around plain functions, and no `singledispatchmethod` object.

## Consequences

1. The limitation "descriptors whose `__get__` ignores the object" does not cover item: fact 1. The general condition is that `C.<name>(obj, x)` and `obj.<name>(x)` can differ.
2. A test that requires that a call through an object of the class reaches the observer makes the effect of item: fact 4 a requirement.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, torch 2.13, on CPU, with the uncommitted `resolve_paths()` and `_make_attribute_wrapper()` after commit `ff4b2c5c`. The code is in [class-owner-dispatch-binding_code.md](class-owner-dispatch-binding_code.md).
