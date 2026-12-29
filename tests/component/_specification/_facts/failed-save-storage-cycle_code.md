# Probe of storages after a failed save

See [failed-save-storage-cycle.md](failed-save-storage-cycle.md). Run from `tests/component/` with `PYTHONPATH=.` on CPU.

```python
import dataclasses, gc, sys, weakref, torch
from tempfile import TemporaryDirectory
from pathlib import Path
from harness.data_files import save_inputs

class FullDisk:
    def write(self, data): raise OSError(28, "full")
    def flush(self): pass

def probe(kind, path):
    @dataclasses.dataclass
    class Local:
        x: object
    x = torch.ones(3)
    storage = x.untyped_storage()
    rng = (torch.get_rng_state(), None)
    try:
        if kind == "write error":
            torch.save({"x": x}, FullDisk())
        else:
            save_inputs(path, {"good": (x,), "class error": (x, Local(1)), "class error first": (Local(1), x)}[kind], {}, rng)
    except Exception as e:
        print(type(e).__name__, e)
    return weakref.ref(x), weakref.ref(storage)

print(sys.version, torch.__version__)
with torch.inference_mode(), TemporaryDirectory() as d:
    gc.collect(); gc.disable()
    for kind in ("good", "class error", "class error first", "write error"):
        refs = probe(kind, Path(d) / kind)
        print(kind, [r() is not None for r in refs])
        gc.collect(); print([r() is not None for r in refs])
```
