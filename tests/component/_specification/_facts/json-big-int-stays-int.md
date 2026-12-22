# A large JSON integer is not an overflow of `json.loads()`

## Facts

With Python `3.12.3` and an integer literal of 401 digits (`"1" + "0" * 400`), which is above the range of a `float`:

1. `json.loads()` gives the exact `int`, not `inf`. A `parse_float` function does not get the literal.
2. `json.dumps(10**400, allow_nan=False)` writes the same literal, so the value makes a round trip.
3. The same number with a fraction or an exponent (`.0` or `e0` at the end) decodes to `inf`, as in [json-loads-not-strict.md](json-loads-not-strict.md): fact 2.
4. `math.isfinite(10**400)` and `float(10**400)` raise `OverflowError`, which is not a `ValueError`.

## Consequences

1. A strict decoder with a finite check in `parse_float` accepts an integer that no `float` can hold. A rule "rejects a number that is too large for a `float`" is exact only for numbers with a fraction or an exponent.
2. A finite check of a value tests the type `float` first. `math.isfinite()` of a large `int` raises.

## How the facts were established

CPU probe on 2026-12-22 with `/venv/bin/python -I` (Python 3.12.3), which ran the calls of facts 1-4.
