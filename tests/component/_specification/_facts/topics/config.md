# Validate paths, identifiers, YAML and JSON

## yaml-read-unicode-error.md

A YAML read of a text-mode file with undecodable bytes raises `UnicodeDecodeError`, neither `OSError` nor `yaml.YAMLError`, and that class cannot be rebuilt from one message.

1. Error rules for YAML reads also cover `UnicodeDecodeError`, or read the file in binary mode.
2. Wrapping "in a new exception of the same class" fails for `UnicodeDecodeError`.

## yaml-tagged-scalar-errors.md

Some malformed explicitly tagged YAML scalar values make `yaml.safe_load()` raise plain Python exceptions without a file position, not `yaml.YAMLError`.

1. Error rules for YAML reads catch every `Exception`, not only `OSError`, `UnicodeDecodeError` and `yaml.YAMLError`.
2. Messages for conversion errors use a source position when available and independently identify the file otherwise.
3. The exception class alone cannot separate read errors from the caller's own `ValueError` or `KeyError` checks.

## yaml-scalar-error-scope.md

Untagged YAML scalars can raise plain `ValueError`, and malformed explicitly tagged scalars can raise `yaml.YAMLError` with a source position.

1. Handle conversion errors outside `yaml.YAMLError` even for files without explicit tags.
2. Use a source position when available without requiring one.

## identifier-per-char-check.md

In exhaustive pair and random-string tests, `str.isidentifier()` equals a check of the first character alone and of `("_" + c).isidentifier()` for each other character; no whitespace character passes.

1. A per-character scan can report the first character that breaks `isidentifier()`, without a second rule.
2. Rules allowing only identifier-continue characters, ASCII digits and `.[]:-` reject whitespace; a separate check changes only messages and error order.

## yaml-values-strict-json.md

`yaml.safe_load()` gives dates, timestamps, tagged `bytes`/`set`, tuple pairs and non-`str` keys that strict JSON rejects or silently changes.

1. Unchecked YAML fields sent as strict JSON can fail at encode time, far from the read.
2. A strict-JSON value check of YAML data also rejects tuples and non-`str` keys, which encode without error.

## yaml-cyclic-alias-values.md

YAML anchors and aliases can give self-containing lists and mappings, which survive `copy.deepcopy()` and fail strict-JSON encoding.

1. Recursive value checks of YAML data detect cycles, or they raise `RecursionError`.
2. A strict-JSON check that mirrors the encoder rejects a cycle with `ValueError`.
3. Cycle checks track only enclosing containers, because aliases also share values without a cycle.

## open-int-path-is-fd.md

`open()` reads a `bool` or `int` path as a file descriptor, and closing the file closes that descriptor.

1. A path parameter needs a type check that rejects `bool` and `int` before `open()`.
2. Otherwise `True` or `1` reads and closes the standard output of the process.
