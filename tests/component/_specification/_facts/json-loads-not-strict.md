# `json.loads()` accepts input that strict JSON rejects

## Facts

With Python `3.12.3` and the default arguments, except where a fact names a hook:

1. `json.loads()` decodes the literals `NaN`, `Infinity` and `-Infinity` to non-finite `float` values. A `parse_constant` function that raises rejects these three literals.
2. A valid JSON number that is too large for a `float`, for example `1e999` or `-1e999`, decodes to `inf` or `-inf`. `parse_constant` does not get such a number, so it does not reject it. A `parse_float` function gets the text of the number.
3. For an object that has one key two times, `json.loads()` keeps the last value and raises nothing. An `object_pairs_hook` function gets all pairs of each object, also of a nested one.
4. An integer literal with more than 4300 digits raises plain `ValueError`, not `json.JSONDecodeError` (which is a subclass of `ValueError`).
5. An array with 100000 levels raises `RecursionError`, which is a `RuntimeError` and not a `ValueError`.

## Consequences

1. A strict reader needs three hooks: `parse_constant` for the literals, `parse_float` with a check of `math.isfinite()` for the overflow, and `object_pairs_hook` for the duplicate keys. A check of the key set after the decoding does not see a duplicate key.
2. Code that turns each decoding error into one message catches `ValueError` and `RecursionError`, not only `json.JSONDecodeError`.

## How the facts were established

[CPU probe](json-loads-not-strict_code.md) on 2026-12-22 with `python3 -I` (Python 3.12.3).
