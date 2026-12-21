# YAML anchors and aliases give cyclic values

## Facts

With Python `3.12.3` and PyYAML `6.0.3`:

1. `yaml.safe_load()` of a document where an alias refers to its own enclosing anchor (`v: &a [x, *a]`,
   `v: &a {k: *a}`) gives a `list` or `dict` that contains itself.
2. `copy.deepcopy()` of such a value succeeds and keeps the cycle in the copy.
3. `json.dumps(value, allow_nan=False)` raises `ValueError("Circular reference detected")`.
4. A recursive walk of lists and dict values without a record of the visited containers raises `RecursionError`.
5. An alias that repeats an anchored value without a cycle (`[&s [1], *s]`) gives one object in two places; after
   `copy.deepcopy()` the two places still share one object.

## Consequences

1. A YAML entry can bring a cyclic value into code that copies it and then checks or encodes it.
2. A recursive value check of YAML data needs cycle detection, or a cyclic value raises `RecursionError`, which is
   neither `TypeError` nor `ValueError`.
3. Strict-JSON encoding rejects a cycle with `ValueError`, so a check that mirrors the encoder raises `ValueError`.
4. A cycle check counts only the containers that enclose a value; one set of all visited containers would also
   reject a value that is shared without a cycle (item: fact 5).

## How the facts were established

[CPU probe](yaml-cyclic-alias-values_code.md) on 2026-12-17 with `python -I` (Python 3.12.3, PyYAML 6.0.3).
