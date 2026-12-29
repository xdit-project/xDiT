# Reproduction of tensor property dispatch

Run from `tests/component/` on CPU.

```python
import torch
from harness.data_files import compare_outputs, is_supported_tensor, input_tensors

class Restricted(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return NotImplemented

t = torch.ones(1).as_subclass(Restricted)
print(is_supported_tensor(t))
for probe in (lambda: t.layout, lambda: input_tensors((t,), {}),
              lambda: compare_outputs({"[0]": torch.ones(1), "[1]": 1}, (t, 2))):
    try:
        print(probe())
    except Exception as error:
        print(type(error).__name__, str(error).splitlines()[0])
```
