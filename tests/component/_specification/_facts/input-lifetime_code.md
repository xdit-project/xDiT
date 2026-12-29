# Input lifetime probe

Run from `tests/component/` in a separate Python process.

```python
import gc, weakref, sys, torch, tempfile
from pathlib import Path
from harness.data_files import rebuild_inputs, save_inputs
print(sys.version, torch.__version__)
def copy_test():
    x = torch.ones(3)
    (y,), _ = rebuild_inputs((x,), {}, lambda t: t.double())
    return weakref.ref(x), weakref.ref(y)
def save_test(path, fail):
    x = torch.ones(3)
    storage = x.untyped_storage()
    try:
        save_inputs(path, (x, x.view(torch.int32)) if fail else (x,), {}, (torch.get_rng_state(), None))
    except RuntimeError as e:
        print(str(e))
    return weakref.ref(x), weakref.ref(storage)
with torch.inference_mode(), tempfile.TemporaryDirectory() as d:
    gc.collect()
    gc.disable()
    for test in (copy_test, lambda: save_test(Path(d)/'good',False), lambda: save_test(Path(d)/'bad',True)):
        refs = test()
        print([r() is not None for r in refs])
        gc.collect()
        print([r() is not None for r in refs])
```
