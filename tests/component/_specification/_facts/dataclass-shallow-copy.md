# `copy.copy()` of a dataclass instance keeps the same attributes as `torch.save()`

## Facts

A base class declares the attribute `h` only in a hand-written `__slots__`, and `h` is not a field. A subclass is a
dataclass. A copy gets each attribute of [dataclass-copy-attributes.md](dataclass-copy-attributes.md): fact 3 with
`object.__setattr__()`. This list does not contain `h`.

1. If `new = object.__new__(type(obj))` starts the copy, `h` is missing on the copy of each class.
2. If `new = copy.copy(obj)` starts the copy, the result for `h` is the same as after `torch.save()` and `torch.load()` of
   the original:

   | Dataclass | `copy.copy()` | Save and load |
   |---|---|---|
   | plain, or `slots=True` | `h` is present | `h` is present |
   | `frozen=True` | `FrozenInstanceError` | `FrozenInstanceError` at the load |
   | `frozen=True, slots=True` | `h` is missing, without an error | `h` is missing, without an error |

3. With `copy.copy()` and the attribute list, each other class of dataclass-copy-attributes.md: fact 3 also gives a correct
   copy: plain, frozen, `slots=True`, frozen `slots=True`, `field(init=False)`, `InitVar`, and a cached
   `functools.cached_property`. `copy.copy()` does not run `__init__()` or `__post_init__()`.

## Consequences

1. With `copy.copy()`, a copy lacks an attribute, or the copy raises, only for a class for which the data file has the same
   problem.
2. The attribute `h` of such a copy is the original object. A tensor in it is not replaced, and a walk over the attribute
   list does not see it.
3. `copy.copy()` runs `__copy__()`, `__reduce_ex__()` and `__setstate__()` of a class that defines them.

## How the facts were established

Two CPU probes on 2026-12-23, Python 3.12.3, torch 2.13.0+git3369fa2
([dataclass-shallow-copy_code.md](dataclass-shallow-copy_code.md)). Probe 1 gives item: facts 1-2, probe 2 gives item: fact 3.
item: consequence 3 comes from the documented behavior of the module `copy`, not from a probe.
