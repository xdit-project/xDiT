# Experiment for [moduledict-proxy-index.md](moduledict-proxy-index.md)

Run with `python -I -B` on CPU.

```python
import torch
print(torch.__version__)

class Keys(dict):
    __class__ = torch.nn.ModuleDict

class Container(list):
    @property
    def __class__(self):
        raise RuntimeError("no class read")

for obj in (Keys({0: "integer", "0": "string", "tag": "tag"}), Container(["integer"])):
    print(type(obj).__name__, issubclass(type(obj), torch.nn.ModuleDict), obj[0])
    try:
        print(isinstance(obj, torch.nn.ModuleDict), obj["0"], obj["tag"])
    except RuntimeError as exc:
        print(type(exc).__name__, str(exc))
```
