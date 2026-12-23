# CPU probe of save and conversion boundaries

Run with `/venv/bin/python -IB` on standard input. The file objects are in memory.

```python
import io
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image


def rt(obj):
    file = io.BytesIO()
    torch.save(obj, file)
    file.seek(0)
    return torch.load(file, weights_only=False)


x = torch.arange(8, dtype=torch.uint8)
for a, b in [(x, x.view(torch.uint16)), (x.view(torch.uint16), x.view(torch.uint32)),
             (x.view(torch.float32), x.view(torch.int16)[1:2].expand(4)),
             (x.view(torch.float32), x.view(torch.int32))]:
    print(a.dtype, b.dtype, a.data_ptr() == b.data_ptr(), a.untyped_storage() is b.untyped_storage())
    try:
        p, q = rt((a, b))
        print('loaded', p.untyped_storage()._cdata == q.untyped_storage()._cdata)
    except RuntimeError as exc:
        print(str(exc))


class Base:
    pass


@dataclass(frozen=True, slots=True)
class D(Base):
    value: int


obj = D(1)
object.__setattr__(obj, 'extra', x)
print(vars(obj), vars(rt(obj)))
for v in (float('1.25'), int('1234567'), x):
    a, b = rt((v, v))
    print(type(v), a is b)
print('empty tuple', tuple([]) is tuple([]))
m = OrderedDict()
m.extra = x
im = Image.new('RGB', (1, 1))
im.info['tensor'] = x
m, im = rt((m, im))
print('hidden tensor', m.extra is im.info['tensor'])
g = torch.default_generator
h = rt(g)
print('default generator', g is h, torch.equal(g.get_state(), h.get_state()))
for mode in ('I;16B', 'I;16'):
    a = np.array(Image.new(mode, (2, 2)))
    print(mode, a.dtype)
    try:
        print(torch.from_numpy(a).dtype)
    except Exception as exc:
        print(type(exc).__name__, str(exc))
```
