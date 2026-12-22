# Probe for failed-flush-partial-line.md

```python
import errno, os, resource, signal, tempfile
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
d = tempfile.mkdtemp()
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
for raise_limit in (False, True):
    p = os.path.join(d, "log")
    f = open(p, "x", encoding="utf-8")
    f.write("first\n"); f.flush()
    resource.setrlimit(resource.RLIMIT_FSIZE, (10, hard))
    f.write("second\n")
    try: f.flush()
    except OSError as e: print("flush", errno.errorcode[e.errno], "closed", f.closed, open(p).read().encode())
    if raise_limit: resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    try: f.close(); print("close ok")
    except OSError as e: print("close", errno.errorcode[e.errno])
    f.close()
    print("closed", f.closed, open(p).read().encode())
    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard)); os.remove(p)
os.rmdir(d)
```

Output: `flush EFBIG closed False b'first\nseco'`; `close EFBIG`; `closed True b'first\nseco'`; `flush EFBIG closed False b'first\nseco'`; `close ok`; `closed True b'first\nsecond\n'`.
