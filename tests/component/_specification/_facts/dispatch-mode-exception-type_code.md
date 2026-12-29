# Code of dispatch-mode-exception-type.md

```python
import torch, torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

class X(Exception): pass

class Broken(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        func(*args, **(kwargs or {}))
        try: raise AttributeError("defect of the mode")
        except Exception as e: raise X("mode") from e

class Wide(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        try: return func(*args, **(kwargs or {}))
        except Exception as e: raise X("mode") from e

x = torch.ones(1, 2, 4, 4); m = torch.nn.Conv2d(2, 2, 3)
ops = {"add": lambda: x + x, "conv": lambda: m(x), "sdpa": lambda: F.scaled_dot_product_attention(x, x, x),
       "einsum": lambda: torch.einsum("bcij,bcjk->bcik", x, x)}
for inference in (False, True):
    with torch.inference_mode(inference):
        for name, op in ops.items():
            try:
                with Broken(): op()
            except BaseException as e: print(inference, name, type(e), type(e.__cause__))  # X, AttributeError

try:
    with Wide(): torch.ones(2, 3) @ torch.ones(2, 3)
except Exception as e: print(type(e), type(e.__cause__))  # X, RuntimeError

def component():
    try: return x + x
    except Exception: return x

with Broken(): component()  # raises nothing
```
