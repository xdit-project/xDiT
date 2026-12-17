# Probe for yaml-values-strict-json.md

```python
import json, sys, yaml
docs = {
    "untagged date": "v: 2024-01-01",
    "untagged timestamp": "v: 2024-01-01 10:00:00",
    "untagged .inf": "v: .inf",
    "untagged .nan": "v: .nan",
    "untagged sexagesimal": "v: 1:30",
    "untagged hex": "v: 0x1F",
    "untagged int key": "v: {1: a}",
    "untagged null key": "v: {null: a}",
    "untagged bool key": "v: {yes: a}",
    "tagged binary": "v: !!binary aGVsbG8=",
    "tagged set": "v: !!set {a, b}",
    "tagged omap": "v: !!omap [a: 1]",
    "tagged pairs": "v: !!pairs [a: 1]",
}
print("python", sys.version.split()[0], "PyYAML", yaml.__version__)
for label, text in docs.items():
    value = yaml.safe_load(text)["v"]
    try:
        encoded = json.dumps(value, allow_nan=False)
        back = json.loads(encoded)
        result = f"json ok {encoded!r}; round trip equal: {back == value}"
    except Exception as e:
        result = f"json {type(e).__name__}: {e}"
    print(f"{label}: {value!r} ({type(value).__name__}) -> {result}")
```

Output (abridged): `date`/`datetime`/`bytes`/`set` -> `TypeError`; `inf`/`nan` -> `ValueError`; `1:30` -> `90` and
`0x1F` -> `31`, round trip equal; `{1: 'a'}` -> `'{"1": "a"}'`, `{None: 'a'}` -> `'{"null": "a"}'`,
`{True: 'a'}` -> `'{"true": "a"}'`, `!!omap`/`!!pairs` -> `[["a", 1]]`, round trip not equal.
