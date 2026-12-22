# Probe for json-loads-not-strict.md

```python
import json, math
def reject(s): raise ValueError(f"rejected literal {s}")
def finite(s):
    x = float(s)
    if not math.isfinite(x): raise ValueError(f"rejected number {s}")
    return x
def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs): raise ValueError("duplicate key")
    return d
def show(label, f):
    try: print(label, "->", repr(f())[:60])
    except Exception as e: print(label, "raises", type(e).__name__, isinstance(e, json.JSONDecodeError))
for s in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999", '{"a": 1, "a": 2}', '[{"a": 1, "a": 2}]', "1" * 5000, "[" * 100000):
    show(f"default {s[:20]}", lambda: json.loads(s))
    show(f"  parse_constant {s[:20]}", lambda: json.loads(s, parse_constant=reject))
    show(f"  three hooks {s[:20]}", lambda: json.loads(s, parse_constant=reject, parse_float=finite, object_pairs_hook=unique))
```

Output: by default the first seven inputs decode to `nan`, `inf`, `-inf`, `inf`, `-inf`, `{'a': 2}` and `[{'a': 2}]`. With `parse_constant` alone, the three literals raise `ValueError`, and `1e999`, `-1e999` and the duplicate keys still decode. With the three hooks, all seven raise `ValueError`. In each case, the integer raises `ValueError` and the nested array raises `RecursionError`, and neither is a `JSONDecodeError`.
