# Experiment of dispatch-mode-composite-ops.md

Run with `python -I` on the CPU.

[dispatch-mode-composite-ops.md](dispatch-mode-composite-ops.md): facts 1-2: the operations that a recording mode sees, by grad mode.

```python
import torch, torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


class Rec(TorchDispatchMode):
    def __init__(s): super().__init__(); s.ops = []
    def __torch_dispatch__(s, func, types, args=(), kwargs=None):
        s.ops.append(str(func)); return func(*args, **(kwargs or {}))


def work():
    x = torch.randn(2, 8, 16); w = torch.randn(16, 16)
    y = F.linear(x, w); y = F.layer_norm(y, (16,)); y = y.to(torch.bfloat16).to(torch.float32)
    q = y.view(2, 8, 2, 8).transpose(1, 2)
    o = F.scaled_dot_product_attention(q, q, q)
    z = torch.matmul(o, o.transpose(-1, -2)); return z


for label, ctx in (("no_grad", torch.no_grad), ("inference_mode", torch.inference_mode), ("grad", torch.enable_grad)):
    r = Rec()
    with ctx(), r:
        work()
    print(label, r.ops)
```

Output (abridged):

```text
no_grad ['aten.randn.default', 'aten.randn.default', 'aten.t.default', 'aten.view.default', 'aten.mm.default', 'aten._unsafe_view.default', 'aten.native_layer_norm.default', 'aten._to_copy.default', 'aten._to_copy.default', 'aten.view.default', 'aten.transpose.int', 'aten._scaled_dot_product_flash_attention_for_cpu.default', 'aten.transpose.int', 'aten.expand.default', 'aten.clone.default', ..., 'aten.bmm.default', 'aten._unsafe_view.default']
inference_mode ['aten.randn.default', 'aten.randn.default', 'aten.linear.default', 'aten.layer_norm.default', 'aten.to.dtype', 'aten.to.dtype', 'aten.view.default', 'aten.transpose.int', 'aten.scaled_dot_product_attention.default', 'aten.transpose.int', 'aten.matmul.default']
grad (the same as no_grad)
```

dispatch-mode-composite-ops.md: fact 1, normal tensors: `x` and `w` made outside `inference_mode()`, then
`F.linear(x, w)`, `F.rms_norm(y, (16,))` and `F.group_norm(y.view(2, 8, 16), 2)` inside it gave
`['aten.linear.default', 'aten.rms_norm.default', 'aten.view.default', 'aten.group_norm.default']`.

dispatch-mode-composite-ops.md: fact 4: the handler with `decompose()`, everything inside `inference_mode()`.

```python
class Rec(TorchDispatchMode):
    def __init__(s): super().__init__(); s.ops = []
    def __torch_dispatch__(s, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        s.ops.append(str(func))
        with s:  # Without this line, the mode sees no inner operation.
            r = func.decompose(*args, **kwargs)
        if r is not NotImplemented:
            return r
        return func(*args, **kwargs)


with torch.inference_mode():
    x = torch.randn(2, 8, 16); w = torch.randn(16, 16)
    r = Rec()
    with r:
        y = F.linear(x, w); y = F.layer_norm(y, (16,)); y = y.to(torch.bfloat16).to(torch.float32)
        q = y.view(2, 8, 2, 8).transpose(1, 2); o = F.scaled_dot_product_attention(q, q, q)
    ref = F.scaled_dot_product_attention(q, q, q)
print(r.ops)
print("same result:", torch.equal(o, ref))
```

Output:

```text
['aten.linear.default', 'aten.t.default', 'aten.matmul.default', 'aten.reshape.default', 'aten.view.default', 'aten.mm.default', 'aten._unsafe_view.default', 'aten.layer_norm.default', 'aten.native_layer_norm.default', 'aten.to.dtype', 'aten._to_copy.default', 'aten.to.dtype', 'aten._to_copy.default', 'aten.view.default', 'aten.transpose.int', 'aten.scaled_dot_product_attention.default', 'aten._scaled_dot_product_flash_attention_for_cpu.default']
same result: True
```

dispatch-mode-composite-ops.md: fact 4.1 against fact 4.2: `decompose()` against the C++ composite kernel only, everything inside `inference_mode()`.

```python
import torch, torch.nn.functional as F
from torch._C import DispatchKey
from torch.utils._python_dispatch import TorchDispatchMode

CIA = DispatchKey.CompositeImplicitAutograd


class Rec(TorchDispatchMode):
    def __init__(s, how): super().__init__(); s.ops = []; s.how = how
    def __torch_dispatch__(s, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        s.ops.append(str(func))
        if s.how == "decompose":
            with s:
                r = func.decompose(*args, **kwargs)
            if r is not NotImplemented:
                return r
        elif s.how == "cpp_cia" and torch._C._dispatch_has_kernel_for_dispatch_key(func.name(), CIA):
            with s:
                return func._op_dk(CIA, *args, **kwargs)
        return func(*args, **kwargs)


with torch.inference_mode():
    x = torch.randn(1, 4, 8, 8); w = torch.randn(8, 8)
    for how in ("decompose", "cpp_cia"):
        r = Rec(how)
        with r:
            a = F.interpolate(x, scale_factor=2.0, mode="nearest")
            b = F.interpolate(x, scale_factor=2.0, mode="nearest-exact")
            c = F.linear(x, w)
            q = x.view(1, 4, 8, 8); o = F.scaled_dot_product_attention(q, q, q)
        ref = (F.interpolate(x, scale_factor=2.0, mode="nearest"),
               F.interpolate(x, scale_factor=2.0, mode="nearest-exact"), F.linear(x, w),
               F.scaled_dot_product_attention(q, q, q))
        print(how, r.ops)
        print(how, "equal:", [torch.equal(u, v) for u, v in zip((a, b, c, o), ref)])
```

Output (the `decompose` list abridged):

```text
decompose ['aten.upsample_nearest2d.vec', 'aten.to.dtype', 'aten.arange.default', 'aten.add.Tensor', 'aten.mul.Tensor', ..., 'aten._unsafe_index.Tensor', 'aten.to.dtype', 'aten._upsample_nearest_exact2d.vec', ..., 'aten._unsafe_index.Tensor', 'aten.to.dtype', 'aten.linear.default', 'aten.t.default', 'aten.matmul.default', 'aten.reshape.default', 'aten.view.default', 'aten.mm.default', 'aten._unsafe_view.default', 'aten.view.default', 'aten.scaled_dot_product_attention.default', 'aten._scaled_dot_product_flash_attention_for_cpu.default']
decompose equal: [True, True, True, True]
cpp_cia ['aten.upsample_nearest2d.vec', 'aten.upsample_nearest2d.default', 'aten._upsample_nearest_exact2d.vec', 'aten._upsample_nearest_exact2d.default', 'aten.linear.default', 'aten.t.default', 'aten.matmul.default', 'aten.reshape.default', 'aten.view.default', 'aten.mm.default', 'aten._unsafe_view.default', 'aten.view.default', 'aten.scaled_dot_product_attention.default', 'aten._scaled_dot_product_flash_attention_for_cpu.default']
cpp_cia equal: [True, True, True, True]
```
