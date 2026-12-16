# Probe for yaml-scalar-error-scope.md

```bash
LC_ALL=C.UTF-8 /venv/bin/python -I - <<'PY'
import sys, yaml
print(sys.version, yaml.__version__)
for value in ['0x_', '2020-02-30', "!!binary 'a'", "!!binary 'é'", '!!bool maybe']:
    doc = 'value: ' + value
    # Composition gives the tag before construction can fail.
    print(value, yaml.compose(doc, Loader=yaml.SafeLoader).value[0][1].tag)
    try:
        yaml.safe_load(doc)
    except Exception as e:
        print(type(e).__name__, isinstance(e, yaml.YAMLError), getattr(e, 'problem_mark', None), str(e))
PY
```
