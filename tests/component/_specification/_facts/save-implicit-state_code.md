# CPU probe for save-implicit-state.md

```python
import dataclasses as dc
import io
import numpy as np
from PIL import Image
import torch


def saved(obj):
    f = io.BytesIO()
    torch.save(obj, f)
    f.seek(0)
    return f


def load(f):
    return torch.load(f, weights_only=False)


@dc.dataclass
class D:
    x: torch.Tensor = dc.field(init=False, default=torch.tensor([1.]))


a = D()
f = saved([a, a.x])
a.x.add_(1)
b, t = load(f)
print(vars(b), b.x, b.x is a.x, t, b.x is t)


class Field:
    def __get__(self, obj, cls=None):
        if obj is None:
            raise AttributeError
        return obj.data['x']

    def __set__(self, obj, v):
        obj.data['x'] = 2 * v


@dc.dataclass
class Obj:
    data: dict
    x: torch.Tensor = Field()


a = Obj({}, torch.tensor(1.))
v = load(saved(a))
w = object.__new__(type(v))
for k, x in ({f.name: getattr(v, f.name) for f in dc.fields(v)} | vars(v)).items():
    object.__setattr__(w, k, dict(x) if isinstance(x, dict) else x)
print(a.x, v.x, w.x)

with torch.inference_mode():
    for n in [0, 4]:
        a = torch.empty(n)
        for x in [a[:], a.view(torch.int32)]:
            try:
                l, r, s = load(saved([a, x, a]))
                print(n, x.dtype, a.untyped_storage().data_ptr() == 0,
                      a.untyped_storage()._cdata == x.untyped_storage()._cdata,
                      l.untyped_storage()._cdata == r.untyped_storage()._cdata, l is s)
            except RuntimeError as e:
                print(e)

x = torch.from_numpy(np.array(Image.new('1', (1, 1), 1)))
y = torch.ones_like(x)
print(torch.equal(x, y), x.view(torch.uint8), y.view(torch.uint8), load(saved(x)).view(torch.uint8))
```
