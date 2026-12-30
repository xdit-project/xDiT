# Experiment of legacy-wrapper-hides-modules.md

Run with `python` on the CPU.

```python
# The walk of _set_eval_mode() (two levels) and a three-level walk on a legacy wrapper and on a plain pipeline.
import os
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"] = ""
from types import SimpleNamespace
import torch, xfuser
from diffusers import DiffusionPipeline
class Plain(DiffusionPipeline):
    def __init__(self, transformer):
        super().__init__(); self.register_modules(transformer=transformer)
def walk(obj, depth, seen):
    found = []
    for value in vars(obj).values():
        if id(value) in seen: continue
        seen.add(id(value))
        if isinstance(value, torch.nn.Module): found.append(value)
        elif depth > 1 and isinstance(getattr(value, "__dict__", None), dict): found += walk(value, depth - 1, seen)
    return found
plain = Plain(torch.nn.Linear(2, 2))
wrapper = xfuser.xFuserStableDiffusion3Pipeline.__new__(xfuser.xFuserStableDiffusion3Pipeline)
vars(wrapper)["module"] = plain
from xfuser.model_executor.models.runner_models.base_model import xFuserModel
for name, pipe in (("plain", plain), ("legacy", wrapper)):
    model = SimpleNamespace(pipe=pipe)
    plain.transformer.train(); xFuserModel._set_eval_mode(model)
    print(name, {d: len(walk(model, d, set())) for d in (1, 2, 3)}, "training after _set_eval_mode:", plain.transformer.training)
import sys; sys.path.insert(0, "/app/xDiT/tests/component")
from harness.testing.fake_runner import Transformer, Vae, Pipeline
t = Transformer(); m = SimpleNamespace(pipe=Pipeline(transformer=t, vae=Vae()), second_pipe=Pipeline(transformer=t))
print("fake", {d: [type(x).__name__ for x in walk(m, d, set())] for d in (1, 2, 3)})
```
