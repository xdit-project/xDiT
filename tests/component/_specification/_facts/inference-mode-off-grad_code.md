# CPU probe

```python
import torch

# Fact 1: the gradient mode inside `inference_mode(False)`.
for outer in (torch.inference_mode, torch.no_grad):
    with outer(), torch.inference_mode(False):
        weight = torch.ones(2, dtype=torch.bfloat16, requires_grad=True)
        print(outer.__name__, torch.is_grad_enabled(), weight.to(torch.float32).grad_fn)

# Fact 2: a normal weight, cast inside inference mode.
net = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
with torch.inference_mode():
    for p in net.parameters():
        p.data = p.data.to(torch.float32)
print("is_inference", net.weight.is_inference())
for mode in (torch.inference_mode, torch.no_grad, torch.enable_grad):
    try:
        with mode():
            net(torch.ones(2, 4, requires_grad=True))
        print(mode.__name__, "ok")
    except RuntimeError as e:
        print(mode.__name__, e)
```
