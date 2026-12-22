# A class that defines its own `__class__` or `__dict__` defeats the base setter and its undo

## Facts

1. `object.__setattr__(obj, "__class__", sub)` finds `__class__` in the MRO of `type(obj)`, as every generic attribute write does. If a class before `object` defines `__class__`, the write does not reach the setter of `object` and does not change `type(obj)`:
   1. a property whose setter forwards to a wrapped object: no exception, and the class of the wrapped object changes;
   2. a plain class attribute, for example `__class__ = Other` as a trick for `isinstance()`: no exception, and `vars(obj)` gets the key `__class__`;
   3. a property whose setter does nothing: no exception and no change;
   4. a `unittest.mock.Mock` object: `AttributeError`.
2. An undo that acts only if `type(obj)` changed restores nothing in item: facts 1.1-1.2.
3. `object.__dict__["__class__"].__set__(obj, sub)` calls the setter of `object` directly. It changed `type(obj)`, and a second call restored it, for the four kinds of item: fact 1 and for an object of a `threading.local` subclass, for which the base setter raises `TypeError`.
4. If the class of an owner object defines `__dict__`, for example as a property that returns a new `dict`, `vars(owner)` is not the instance dictionary. `object.__setattr__(owner, name, f)` still writes into the real instance dictionary, and `owner.name` gives `f`, while `vars(owner)` shows no change. `object.__delattr__(owner, name)` removes it.

Limits: a search of the Python files of the installed packages, of `xfuser/` and of diffusers for definitions of `__class__` in a class body found a setter only in type stubs of `array_api_compat`, read-only properties in `accelerate` and `truststore`, a class attribute only in `typing_extensions`, and an object without `__set__` in `werkzeug`. The same search for `__dict__` found only `charset_normalizer`, and no such class in `xfuser/` or diffusers. `wrapt` was not installed, so its proxies were not checked. C extensions were not searched.

## Consequences

1. A class swap with the base setter accepts the objects of item: facts 1.1-1.3 without an interception, and it leaves the change of item: facts 1.1-1.2 in the model. A check of `type(obj) is sub` after the write finds these objects; it does not undo the change.
2. The undo of [component_paths_4.md](../component_paths_4.md): 4.2.4.3.5 at commit `9625f9ed`, which acts only if `vars(owner)` changed, leaves the test wrapper on the owner of item: fact 4.
3. The write of item: fact 3 avoids item: facts 1.1-1.4 for the class swap.

## How the facts were established

Experiment on 2026-12-22, Python 3.12.3, on CPU. The code is in [own-class-attribute-swap_code.md](own-class-attribute-swap_code.md).
