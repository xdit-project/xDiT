# YAML scalar errors with and without explicit tags

## Facts

With Python `3.12.3` and PyYAML `6.0.3`, `yaml.safe_load()` gives these results for a document of the form `value: <scalar>`:

1. The unquoted, untagged `0x_` and `2020-02-30` raise `ValueError` without a source position. Neither exception is a `yaml.YAMLError`. The [implicit resolver](/venv/lib/python3.12/site-packages/yaml/resolver.py#L186-L214) recognizes an integer and a timestamp, respectively. The [integer constructor](/venv/lib/python3.12/site-packages/yaml/constructor.py#L237-L250) strips the underscore and passes an empty string to `int()` in base 16. The [timestamp constructor](/venv/lib/python3.12/site-packages/yaml/constructor.py#L322-L330) passes an invalid day to `datetime.date()`.
2. `!!binary 'a'` and `!!binary 'é'` raise `yaml.constructor.ConstructorError`, a `yaml.YAMLError` with a source position at line 1, column 8. The [binary constructor](/venv/lib/python3.12/site-packages/yaml/constructor.py#L294-L308) wraps the base64 decoding error and the ASCII encoding error, respectively, with the start position of the node.
3. `!!bool maybe` raises `KeyError` with no position, as in [yaml-tagged-scalar-errors.md](yaml-tagged-scalar-errors.md). The four tags tested there do not cover the behavior of `!!binary`. Untagged resolved scalars are not exempt from conversion errors outside `yaml.YAMLError`.
4. The probe covers these five mapping values with `SafeLoader`, not all scalar forms or other loaders.

## Consequences

1. A caller cannot decide whether `yaml.YAMLError` covers a conversion failure by checking for explicit tags. Even ordinary untagged entries can fail outside that exception hierarchy.
2. Error messages can use `problem_mark` when available but need an independent file identifier when it is absent.

## How the facts were established

[CPU probe](yaml-scalar-error-scope_code.md) on 2026-12-16 with `LC_ALL=C.UTF-8 /venv/bin/python -I`, using strings. The probe checked the resolved tag before construction and the exception and source position from a separate `yaml.safe_load()` call.
