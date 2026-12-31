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

## json-loads-not-strict.md

`json.loads()` accepts `NaN` literals, turns `1e999` into `inf`, and silently keeps the last value of a duplicate key.

1. A strict reader needs `parse_constant`, a finite check in `parse_float`, and a duplicate check in `object_pairs_hook`.
2. A check of the key set after decoding misses duplicate keys.
3. Error handling covers `ValueError` and `RecursionError`, not only `json.JSONDecodeError`.

## json-big-int-stays-int.md

`json.loads()` keeps an integer literal above the `float` range as an exact `int`, and `math.isfinite()` raises `OverflowError` for it.

1. A finite check in `parse_float` does not reject such an integer.
2. A finite check of a value tests for `float` before it calls `math.isfinite()`.

## json-depth-limits.md

`json.loads()` accepts almost 10000 nested levels, but a recursive check written in Python raises `RecursionError` at about 1000 levels.

1. A decoded value can be too deep for an encoder that checks values in Python first.
2. Error handling of such an encoder covers `RecursionError`, not only `TypeError` and `ValueError`.
3. `json.dumps()` raises `ValueError` for an integer with more than 4300 digits.

## json-surrogate-writes.md

Undecodable bytes in arguments, variables or paths become lone surrogates, which `ensure_ascii=False` output cannot write to a UTF-8 file.

1. With `ensure_ascii=False`, a log write can fail for the very record that describes an error.
2. With `ensure_ascii=False`, `str.splitlines()` splits one JSON line at U+2028 or U+0085.
3. With `ensure_ascii=True`, a `grep` for non-ASCII text finds nothing.

## open-int-path-is-fd.md

`open()` reads a `bool` or `int` path as a file descriptor, and closing the file closes that descriptor.

1. A path parameter needs a type check that rejects `bool` and `int` before `open()`.
2. Otherwise `True` or `1` reads and closes the standard output of the process.

## open-errors-not-oserror.md

`open()` raises `ValueError` or its subclass `UnicodeEncodeError`, not `OSError`, for paths with a NUL character or some lone surrogates.

1. Error handling of `open()` catches `OSError` and `ValueError`.
2. An `os.path.isabs()` check accepts such paths, so the error shows only at `open()`.

## layer-args-alias.md

When YAML tags share the args mapping, applying forced settings can change tags. An empty args override changes the result.

1. Isolate the mapping updated by a layer from aliases in unrelated fields.
2. Compare instance settings with and without an empty override.

## override-copy-errors.md

A generator or an object with a raising copy method can fail during settings merge before validation identifies the wrong type.

1. Validate the effective values before copying them to preserve the error class and field location.

## deepcopy-other-value.md

`copy.deepcopy()` of an accepted subclass object can give an invalid value or the same object, and it also copies dictionary keys.

1. A check before the copy does not describe the result.
2. An entry can disappear without an error, or a result can stay shared with the caller.
3. Permit only the exact built-in types, also for keys, before a deep copy.

## json-key-collision.md

Two different Python strings can have identical default JSON encodings.

1. A mapping can have duplicate keys after encoding.
2. A flat dictionary indexed by JSON-escaped paths can silently lose a leaf.

## quant-off-breaks-ci-settings.md

Turning quantization off and selecting a dense backend makes 38 of 146 CI entries raise in xDiT before the load.

1. Remove `use_fp8_text_encoder` and the other options that need a quantization profile.
2. MiniMax-H3 rejects `sdpa_efficient`, but accepts `sdpa`.
3. Sparge, Sol-Attn, VSA and BSA options stay without an effect and without a message.

## list-option-changes-ranks.md

A list value of an attention option can supply a parallel degree that disappears when the attention option is replaced.

1. Equal parallel keys do not establish equal rank counts.
2. Check which flags the values emit, not only the keys.

## strptime-accepts-other-forms.md

`datetime.strptime()` accepts numbers without leading zeros, digits that are not ASCII, and lower-case literals.

1. A parse alone does not validate a fixed timestamp format.
2. A comparison with the `strftime()` result of the parsed value rejects the other forms.
3. A value that is not a string raises `TypeError`, not `ValueError`.

## nanosecond-time-values.md

A nanosecond clock value loses 1 ns steps when it becomes a `float` in seconds, and Python parsers of time text keep at most microseconds.

1. Subtract integer clock values, and convert only the difference.
2. A resolution test compares the exact value, because an inexact difference is also above 0.
3. Adding a large finite number of seconds to a `datetime` raises `OverflowError`, not `ValueError`.
4. `strptime()` rejects 9 fraction digits, and `fromisoformat()` accepts many other forms.

## fromtimestamp-oserror.md

`datetime.fromtimestamp()` raises `ValueError`, `OSError` or `OverflowError` for a time that is out of range, depending on its size.

1. Convert all three types in a parser that promises `ValueError`.
2. An escaped `OSError` looks like an I/O error of the file.
3. A test with one very large value does not cover `OSError`.
