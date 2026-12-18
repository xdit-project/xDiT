# Code of class-swap-breaks-pickle.md

Run with `python` from any directory; the script puts `xDiT/tests/component` on `sys.path` to import `harness`.

```python
import copy, io, pickle, sys, torch
sys.path.insert(0, "/app/xDiT/tests/component")
from harness import call_tracking as ct

class Proc:
    def __call__(self, x):
        return x

table = ct._SubclassTable()
p = Proc(); p.__class__ = table.subclass_of(Proc)
for proto in range(0, pickle.HIGHEST_PROTOCOL + 1):
    try:
        pickle.dumps(p, protocol=proto); print(proto, "ok")
    except Exception as e:
        print(proto, type(e).__name__, str(e)[:90])
try:
    torch.save(p, io.BytesIO()); print("torch.save ok")
except Exception as e:
    print("torch.save", type(e).__name__, str(e)[:90])
print("copy keeps subclass:", type(copy.copy(p)) is type(p), type(copy.deepcopy(p)) is type(p))
p.__class__ = Proc
print("after undo pickles:", len(pickle.dumps(p)) > 0)
```

Output: protocols 0 to 5 and `torch.save` print
`PicklingError Can't pickle <class '__main__.Proc'>: it's not the same object as __main__.Proc`; then
`copy keeps subclass: True True` and `after undo pickles: True`.
