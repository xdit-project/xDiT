# Input lifetime probe

Run from `tests/component/` in a separate Python process.

```python
import gc, weakref, sys, torch, tempfile
from pathlib import Path
from harness.data_files import rebuild_inputs, save_inputs
print(sys.version, torch.__version__)
def nested_copy(args, kwargs, replace):
    memo = {}
    def copy(value):
        if id(value) not in memo:
            new = replace(value) if isinstance(value, torch.Tensor) else tuple(map(copy, value))
            memo[id(value)] = (value, new)
        return memo[id(value)][1]
    return copy(args), kwargs
def copy_test(rebuild):
    x = torch.ones(3)
    (y,), _ = rebuild((x,), {}, lambda t: t.double())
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
    for test in (lambda: copy_test(nested_copy), lambda: copy_test(rebuild_inputs), lambda: save_test(Path(d)/'good',False), lambda: save_test(Path(d)/'bad',True)):
        refs = test()
        print([r() is not None for r in refs])
        gc.collect()
        print([r() is not None for r in refs])
```
