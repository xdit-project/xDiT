# Copy of a dataclass instance with other tensors, without its constructor

## Facts

1. `torch.save()` and `torch.load()` keep each instance attribute of a dataclass object, not only its fields: attributes
   that `__post_init__()` or later code sets, and the cached value of a `functools.cached_property`.
   `dataclasses.fields()` does not list these attributes.
2. A copy with `cls(**field_values)`:
   1. raises `TypeError` for a class with a field of `field(init=False)`, and for a class with an `InitVar` without a
      default;
   2. loses, without an error, an attribute that code sets after the construction, and a cached value.
3. This copy keeps each attribute and lets the caller replace the tensors in it:

   ```python
   def attributes(obj):
       return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)} | getattr(obj, "__dict__", {})

   new = object.__new__(type(obj))
   for name, value in attributes(obj).items():
       object.__setattr__(new, name, rebuild(value))
   ```

   It works for plain, frozen, `slots=True` and frozen `slots=True` dataclasses, for the classes of item: fact 2, and
   for `AttentionMaskWithMeta` and `_TextKeys` of xDiT. The original object does not change. The order of
   `attributes()` is the same before the save and after the load.
4. The copy of item: fact 3 has no value for an attribute that only a hand-written `__slots__` of a base class declares, if
   the attribute is not a field. A read of this attribute on the copy raises `AttributeError`.

## Consequences

1. A walk over `dataclasses.fields()` only does not see each tensor that the file holds, so checks and casts miss them.
2. The copy of item: fact 3 runs neither `__init__()` nor `__post_init__()`. A value that `__post_init__()` computed from a
   tensor is converted, not computed again.
3. `object.__getstate__()` also lists the attributes, but Python has it only from 3.11 on, and xDiT permits 3.10.

## How the facts were established

CPU probe on 2026-12-23, Python 3.12.3, torch 2.13.0+git3369fa2
([dataclass-copy-attributes_code.md](dataclass-copy-attributes_code.md)). Not probed: dataclasses that inherit from a
built-in container.
