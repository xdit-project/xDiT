# CPU probe

```python
import torch
from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module

torch.distributed.init_process_group("gloo", store=torch.distributed.HashStore(), rank=0, world_size=1)
mesh = torch.distributed.init_device_mesh("cpu", (1,))
with torch.inference_mode():
    linear = torch.nn.Linear(4, 8, dtype=torch.bfloat16)
    parallelize_module(linear, mesh, ColwiseParallel())
    weight = linear.weight
    copy = weight.to(torch.float32)
print(vars(weight), weight.requires_grad)
print(vars(copy), isinstance(copy, torch.nn.Parameter), copy.requires_grad)
copy._is_param = True
print(isinstance(copy, torch.nn.Parameter), copy.requires_grad)
print(vars(torch.nn.Parameter(torch.ones(1))))
torch.distributed.destroy_process_group()
```
