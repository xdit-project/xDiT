# Experiment of dispatch-mode-thread-local.md

Run with `python -I` on the CPU.

```python
import threading
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class Count(TorchDispatchMode):
    def __init__(self): super().__init__(); self.operations = 0
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.operations += 1
        return func(*args, **(kwargs or {}))


def worker(res):
    res.append((torch.ones(2) * 2).sum().item())


mode, res = Count(), []
with torch.inference_mode(), mode:
    torch.ones(1) + 1
    n0 = mode.operations
    t = threading.Thread(target=worker, args=(res,)); t.start(); t.join()
    n1 = mode.operations
print("ops seen from another thread:", n1 - n0, "thread result", res)
```

Output:

```text
ops seen from another thread: 0 thread result [4.0]
```

The same result came with the `DtypeAudit` class of `harness/_temp/spike_wan22.py` as the mode.
