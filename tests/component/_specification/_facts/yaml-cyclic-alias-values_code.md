# Probe for yaml-cyclic-alias-values.md

```python
import copy, json, yaml
for label, text in {"list": "v: &a [x, *a]", "mapping": "v: &a {k: *a}"}.items():
    v = yaml.safe_load(text)["v"]
    inner = v[1] if isinstance(v, list) else v["k"]
    c = copy.deepcopy(v)
    c_inner = c[1] if isinstance(c, list) else c["k"]
    try:
        json.dumps(v, allow_nan=False); j = "ok"
    except Exception as e:
        j = f"{type(e).__name__}: {e}"
    def walk(x):  # no record of visited containers
        if isinstance(x, list):
            for i in x: walk(i)
        elif isinstance(x, dict):
            for i in x.values(): walk(i)
    try:
        walk(v); w = "ok"
    except RecursionError:
        w = "RecursionError"
    print(f"{label}: self-reference {inner is v}; deepcopy keeps cycle {c_inner is c}; json.dumps {j}; naive walk {w}")

# yaml-cyclic-alias-values.md: fact 5: a repeated value without a cycle.
s = yaml.safe_load("v: [&s [1], *s]")["v"]
c = copy.deepcopy(s)
print(s[0] is s[1], c[0] is c[1])
```

Output: for both `list` and `mapping`: `self-reference True; deepcopy keeps cycle True; json.dumps ValueError: Circular
reference detected; naive walk RecursionError`. [yaml-cyclic-alias-values.md](yaml-cyclic-alias-values.md): fact 5: `True True`.
