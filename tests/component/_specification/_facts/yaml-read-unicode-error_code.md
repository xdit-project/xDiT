# Code of the probe of yaml-read-unicode-error.md

```bash
printf -- '- name: caf\xe9\n' > /tmp/<dir>/latin1.yaml   # Latin-1 byte 0xE9, not valid UTF-8
LC_ALL=C.UTF-8 /venv/bin/python -I -c '
import yaml
try:
    with open("/tmp/<dir>/latin1.yaml") as f:          # text mode, as .ci/run.py does
        yaml.safe_load(f)
except Exception as e:
    print("read:", type(e).__mro__[:3], isinstance(e, OSError), isinstance(e, yaml.YAMLError))
    try:
        type(e)("new message")                          # "a new exception of the same class"
    except Exception as e2:
        print("same-class construct:", type(e2).__name__, e2)
with open("/tmp/<dir>/latin1.yaml", "rb") as f:       # binary mode: PyYAML decodes
    try: yaml.safe_load(f)
    except Exception as e: print("binary:", type(e).__name__, isinstance(e, yaml.YAMLError))
'
```

Output:

```text
read: (<class 'UnicodeDecodeError'>, <class 'UnicodeError'>, <class 'ValueError'>) False False
same-class construct: TypeError function takes exactly 5 arguments (1 given)
binary: ReaderError True
```
