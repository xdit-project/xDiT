# CPU probe for override-copy-errors.md

Run with `python -B` from `xDiT/tests/component/`.

```python
import yaml
from harness.settings import merge_settings, instance_settings_a
print(yaml.__version__)
entry = yaml.safe_load("- {name: n, model: m, args: &a {height: 1}, tags: *a}")[0]

class Invalid:
    def __deepcopy__(self, memo):
        raise RuntimeError("copy")

for field in ["model", "args", "revision"]:
    for value in [Invalid(), (x for x in ())]:
        try:
            merge_settings(entry, {field: {"x": [value]} if field == "args" else value})
        except Exception as e:
            print(field, type(e).__name__, str(e))
```
