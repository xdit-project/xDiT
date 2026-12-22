# Depth and size limits of the `json` module and of a Python check

## Facts

With Python `3.12.3` and calls from a shallow stack:

1. `json.loads()`, `json.dumps()` and `repr()` work up to 9997 levels of nested lists, and `json.loads()` also up to 9997 levels of nested objects. One more level raises `RecursionError`. `json.loads()` has the same limit with an `object_pairs_hook`.
2. `sys.setrecursionlimit(3000)` does not change the limit of `json.loads()`.
3. A recursive walk written in Python stops at 997 levels with the default recursion limit of 1000, and at 2997 levels with a limit of 3000. It raises `RecursionError`.
4. `json.dumps()` raises plain `ValueError` for an `int` with more than 4300 digits, as `json.loads()` does for such a literal ([json-loads-not-strict.md](json-loads-not-strict.md): fact 4).

## Consequences

1. A value that `json.loads()` gives can be too deep for an encoder that checks each value in Python before `json.dumps()`. Such an encoder raises `RecursionError`, which is not a `ValueError` or a `TypeError`. `encode_json()` of [json_codec.py](../../harness/json_codec.py) works up to 996 levels, and `decode_json()` of the same module accepts more.
2. A message with `{value!r}` of a decoded value raises no `RecursionError` for a value within the limit of `json.loads()`.
3. The limits come from CPython 3.12.3. Other versions can have other limits.

## How the facts were established

[CPU probe](json-depth-limits_code.md) on 2026-12-22 with `/venv/bin/python -I` (Python 3.12.3). A second probe called `encode_json(decode_json("[" * d + "]" * d))` for `d` from 900 to 1004, and `RankInput.from_json()` with a field of up to 9997 levels, which raised only `ValueError`.
