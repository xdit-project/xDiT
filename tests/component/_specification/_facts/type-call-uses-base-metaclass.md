# `type(name, bases, ns)` uses the metaclass of the bases

## Facts

1. A three-argument call `type(name, (cls,), namespace)` creates the class with the most derived metaclass of the
   bases, not with `type`. For a base `cls` whose metaclass is `ABCMeta`, or another metaclass `M`, the new class is
   an instance of that metaclass, and `M.__new__` and `M.__init__` run, also when `M` defines only `__init__`.
2. Thus `type(name, (cls,), namespace)` and `type(cls)(name, (cls,), namespace)` give the same result. They differ only
   when the metaclass of `M` (a meta-metaclass) overrides `__call__`: `type(cls)(...)` runs that `__call__`, and
   `type(...)` does not.
3. A `class` statement with the base `cls` calls `__prepare__` of the metaclass and then calls the metaclass, so it
   also runs a `__call__` of the meta-metaclass. `type(cls)(name, (cls,), namespace)` runs that `__call__` too, but not
   `__prepare__`; `type(name, (cls,), namespace)` runs neither.

Limits: checked for `ABCMeta`, a metaclass with `__new__` and `__init__`, a metaclass with only `__init__`, and a
metaclass whose own metaclass overrides `__call__`; metaclasses whose `__new__` needs keyword arguments were not checked.

## Consequences

1. [component_paths_5.md](../component_paths_5.md): 5.3.2.1, mandates `type(cls)(cls.__name__, (cls,), namespace)`
   as the call of the metaclass that a `class` statement makes. For a metaclass such as `ABCMeta`, plain `type(...)`
   gives the same result; the mandated form differs only for a meta-metaclass with `__call__`.
2. A test that checks `type(type(obj)) is type(original)` for an `ABCMeta` class verifies the metaclass of the
   subclass, but it cannot tell the two forms apart. A mutation of `type(cls)(...)` to `type(...)` survives such tests;
   it is an equivalent mutant unless a test uses a meta-metaclass with `__call__`.

## How the facts were established

Probe on 2026-12-18 with Python 3.12.3 during the third review of Step 09. For each class, the probe made the class
swap subclass once with `type(...)` and once with `type(cls)(...)`, with the namespace of
[call_tracking.py](../../harness/call_tracking.py) `_make_subclass()`, and printed the metaclass of the result and the
metaclass methods that ran. Output:

```text
A type ABCMeta []
A type(cls) ABCMeta []
B type LoggingMeta [('new', 'B'), ('init', 'B')]
B type(cls) LoggingMeta [('new', 'B'), ('init', 'B')]
C type InitOnlyMeta [('init-only', 'C')]
C type(cls) InitOnlyMeta [('init-only', 'C')]
D type D_Meta []
D type(cls) D_Meta [('metameta-call', 'D')]
```

A second probe on 2026-12-18 (Python 3.12.3, `python3 -I`) defined a meta-metaclass whose `__call__` logs and a
metaclass whose `__prepare__` logs, and made a subclass of a class of that metaclass with a `class` statement, with
`type(cls)(...)` and with `type(...)`: the logs were `prepare` and `metameta-call`, then only `metameta-call`, then
nothing (item: fact 3).

A mutation run of [test_interception.py](../../harness/harness_tests/cpu/test_interception.py) with `type(...)` in
`_make_subclass()` passed all 48 tests. The probe code is in
[type-call-uses-base-metaclass_code.md](type-call-uses-base-metaclass_code.md). Not read in the source for this
probe (assumption): the mechanism is the metaclass calculation of CPython `type_new()`, which passes the call to the
most derived metaclass of the bases.
