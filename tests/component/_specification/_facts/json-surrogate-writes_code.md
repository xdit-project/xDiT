# Probe for json-surrogate-writes.md

```python
import json, os, subprocess, sys, tempfile
child = "import os, sys; print(ascii(sys.argv[1]), ascii(os.environ['V']))"
print(subprocess.run([sys.executable, "-I", "-c", child, b"caf\xe9"], env={**os.environ, "V": os.fsdecode(b"caf\xe9")},
                     capture_output=True, text=True).stdout.strip())
text = os.fsdecode(b"caf\xe9")
for ascii_only in (True, False):
    line = json.dumps(text, ensure_ascii=ascii_only)
    with tempfile.TemporaryFile("w+", encoding="utf-8") as f:
        try:
            f.write(line); f.flush(); f.seek(0)
            print(ascii_only, "written", json.loads(f.read()) == text)
        except UnicodeEncodeError as e:
            print(ascii_only, type(e).__name__)
    print(ascii_only, len(json.dumps("a\u2028b\x85c", ensure_ascii=ascii_only).splitlines()))
```

Output: `'caf\udce9' 'caf\udce9'`; `True written True`; `True 1`; `False UnicodeEncodeError`; `False 3`.
