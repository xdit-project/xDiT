# CPU probe for layer-args-alias.md

Run with `python -B` from `xDiT/tests/component/`.

```python
import yaml
from harness.settings import merge_settings, instance_settings_a
print(yaml.__version__)
entry = yaml.safe_load("- {name: n, model: m, args: &a {height: 1}, tags: *a}")[0]
for overrides in [None, {"args": {}}]:
    merged = merge_settings(entry, overrides)
    result = instance_settings_a(merged).settings
    print(overrides, merged["tags"], result["tags"], result["tags"] is result["args"])
```
