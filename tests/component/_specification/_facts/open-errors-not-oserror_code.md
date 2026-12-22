# Probe for open-errors-not-oserror.md

```python
import json, os, tempfile
d = tempfile.mkdtemp()
for name in (json.loads(r'"a\u0000b"'), json.loads(r'"a\ud800"'), "caf\udce9"):
    p = os.path.join(d, name)
    try: open(p, "x").close(); os.remove(p); print(ascii(name), "opened", os.path.isabs(p))
    except Exception as e: print(ascii(name), type(e).__name__, isinstance(e, OSError), isinstance(e, ValueError), os.path.isabs(p))
os.rmdir(d)
```

Output: `'a\x00b' ValueError False True True`; `'a\ud800' UnicodeEncodeError False True True`; `'caf\udce9' opened True`.
