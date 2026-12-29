# Experiment of dispatch-mode-exit-pops-top.md

Run with `python -I` on the CPU.

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _len_torch_dispatch_stack, _pop_mode


class Record(TorchDispatchMode):
    def __init__(self): super().__init__(); self.seen = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.seen.append(str(func))
        return func(*args, **(kwargs or {}))


x = torch.ones(2)
for inference in (False, True):
    with torch.inference_mode(inference):
        try:
            with Record():
                _pop_mode()  # one mode too many
        except RuntimeError as e:
            print("fact 3:", str(e).splitlines()[0])
        audit, leaked, second = Record(), Record(), Record()
        with audit:
            leaked.__enter__()  # never exited
        x * 2
        print("fact 1:", _len_torch_dispatch_stack(), audit.seen)  # 1 ['aten.mul.Tensor']
        with second:
            x - 1
        print("fact 2:", second.seen, audit.seen)  # both have aten.sub.Tensor
        _pop_mode()  # clean up for the next round
```
