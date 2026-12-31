# CPU Linear probe

```python
import torch

with torch.inference_mode():
    for w in [torch.bfloat16, torch.float32]:
        layer = torch.nn.Linear(3, 3, dtype=w, device="cpu")
        layer.weight.copy_(2 * torch.eye(3))
        layer.bias.fill_(1)
        # Vary input precision independently of both parameters.
        for x in [torch.bfloat16, torch.float32]:
            try:
                print(w, x, layer(torch.ones(2, 3, dtype=x, device="cpu")).dtype)
            except RuntimeError as error:
                print(w, x, str(error))
```
