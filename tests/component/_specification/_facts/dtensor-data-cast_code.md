# CPU probe from `tests/component` with `python -IB`

```python
import torch as t, torch.distributed as d
from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel
d.init_process_group('gloo',store=d.HashStore(),rank=0,world_size=1)
with t.inference_mode():
    mesh=d.init_device_mesh('cpu',(1,))
    for cast in [False,True]:
        m=t.nn.Linear(4,4,bias=False,dtype=t.bfloat16)
        parallelize_module(m,mesh,ColwiseParallel(),src_data_rank=None)
        w=m.weight
        if cast:
            with t.inference_mode(w.is_inference()): w.data=w.data.to(t.float32)
        print(type(w),w.is_inference(),w.dtype,w.to_local().dtype,w._spec.tensor_meta.dtype)
        try: print(m(t.ones(1,4,dtype=w.dtype)).dtype)
        except RuntimeError as e: print(e)
d.destroy_process_group()
```
