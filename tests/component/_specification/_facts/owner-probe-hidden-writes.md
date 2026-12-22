# Attribute writes hidden by dictionary and descriptor lookups

## Facts

1. Python accepts a `dict` subclass as an object's real instance dictionary. In the experiment, `vars(o) is state` was true. Both before and after `object.__setattr__`, the overridden `get` returned the supplied default for `fn`. The call `o.fn()` used the replacement, and `dict.get(state, "fn")` returned that same replacement.
2. A descriptor type's metaclass can raise `AttributeError` on a read of `__set__`. Both `hasattr` checks for `__set__` and `__delete__` were false, although the type declared `__set__`. The base setter still called the descriptor's setter. It replaced `value` and left no key `fn`.

Limits. These are isolated Python examples. They use neither the resolver nor a real model. Unlike [hidden-dict-owner-writes.md](hidden-dict-owner-writes.md), both examples expose the real dictionary.

## Consequences

1. In `9625f9ed:tests/component/harness/call_tracking.py#L409-L452`, the initial and final `get` calls can agree on absence after the base setter replaced a value. The path can fail and leave the test wrapper in place.
2. The check for a descriptor needs the actual declarations in the type hierarchy. A dynamic lookup can miss the setter and permit a change outside the key that undo checks.

## Evidence

On 2026-12-22, CPython 3.12.3 printed `True True False True wrapper True`, `False False True`, and `False wrapper True` for the [experiment](owner-probe-hidden-writes_code.md).
