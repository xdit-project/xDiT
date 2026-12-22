# `copy.deepcopy()` can return another value or the same object

## Facts

1. A `str` subclass whose `__deepcopy__` returned `""` and a `list` subclass whose `__deepcopy__` returned `[inf]` passed a check of the settings before the copy. The copies broke the rules of the check.
2. A `list` subclass whose `__deepcopy__` returned `self` stayed shared: an item that the caller appended later was in the copy.
3. `copy.deepcopy()` of a `dict` also copied the keys. A key whose copy equaled another key removed an entry without an error.
4. A `dict` that kept the key objects of the caller, with a `str` subclass as the key, gave another command-line flag after the caller changed an attribute that `__format__` of the key used. The text of the key did not change.

## Consequences

1. A check of a value does not guarantee the same for its deep copy if the value can be an object of a subclass with its own copy method.
2. A check that permits only the exact built-in types, also for keys, excludes item: facts 1-4.

## Evidence

CPU probes on CPython 3.12.3 with `merge_settings()` of `80b5dcb0:tests/component/harness/settings.py` and with variants that checked the values before the copy or copied only the values of `args`. [settings.py](../../harness/settings.py) checks the exact types, and `test_object_of_a_subclass_is_an_error` of [test_settings.py](../../harness/harness_tests/cpu/test_settings.py) holds examples.
