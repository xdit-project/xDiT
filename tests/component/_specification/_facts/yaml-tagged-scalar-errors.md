# Some YAML tagged scalar errors are plain Python exceptions without a position

## Facts

In Python `3.12.3` with PyYAML `6.0.3` (code in [yaml-tagged-scalar-errors_code.md](yaml-tagged-scalar-errors_code.md)):

1. For the values below, `yaml.safe_load()` of an explicitly tagged scalar whose value the constructor cannot convert
   raises an exception of the constructor function itself, not a `yaml.YAMLError`:
   1. `!!timestamp abc` and `!!timestamp '2020-01-01t'`: `AttributeError` ("'NoneType' object has no attribute
      'groupdict'"), from `construct_yaml_timestamp()` ([/venv/lib/python3.12/site-packages/yaml/constructor.py:325](/venv/lib/python3.12/site-packages/yaml/constructor.py#L325)).
   2. `!!int _` and `!!int ''`: `IndexError` ("string index out of range"), from `construct_yaml_int()` (line 241).
   3. `!!bool maybe`: `KeyError` (`'maybe'`), from `construct_yaml_bool()` (line 235).
   4. `!!int 0o`, `!!int 0x_`, `!!float '.'` and `!!timestamp '2020-01-01 25:00:00'`: `ValueError`, from
      `int()`, `float()` or `datetime` (lines 250, 252, 292 and 350).
2. The exception messages in item: fact 1 name no file, line or column.
3. For the cases in item: fact 1, the class did not change with the tested scalar position (top level, in a list or as a
   mapping value) or with the tested input form (`str` or text stream) under `SafeLoader`. The selected
   `CSafeLoader` checks reported the same classes as the `SafeLoader` checks.
4. Limits: only the tags `!!timestamp`, `!!int`, `!!float` and `!!bool` are covered. A different explicit tag can
   raise a `yaml.YAMLError` with a source position, and an untagged resolved scalar can also raise a plain Python
   exception ([yaml-scalar-error-scope.md](yaml-scalar-error-scope.md)). No probe raised a `TypeError`; that does not
   prove that no input raises one.

## Consequences

1. Error handling of a YAML read that catches only `OSError`, `UnicodeDecodeError` and `yaml.YAMLError` lets
   `AttributeError`, `IndexError`, `KeyError` and `ValueError` from the tested files escape.
2. A message about such an error must name the file itself when the exception gives no position.
3. A `ValueError` or `KeyError` can come from the read itself, so callers cannot tell read errors from their own check
   errors by the exception class alone.

## How the facts were established

CPU probe on 2026-12-16 with `LC_ALL=C.UTF-8 /venv/bin/python -I` started in `/`, PyYAML with libyaml
(`yaml.__with_libyaml__` is `True`). The input was strings and `io.StringIO` streams, which stand in for a text-mode file.
No file was written. The code and the output are in [yaml-tagged-scalar-errors_code.md](yaml-tagged-scalar-errors_code.md).
