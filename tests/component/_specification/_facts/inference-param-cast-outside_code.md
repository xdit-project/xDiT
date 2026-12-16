# Experiment of inference-param-cast-outside.md

Run with `python -I` on the CPU.

```python
"""Cast of bf16 parameters that were created under torch.inference_mode(), by method and mode of the cast."""
import torch


def make():
    with torch.inference_mode():
        return torch.nn.Linear(4, 3).to(torch.bfloat16)


def set_data(m):
    for t in m.parameters():
        t.data = t.data.to(torch.float32)


def module_to(m):
    m.to(torch.float32)


def follow(m):
    # Cast each tensor in the mode in which it was made.
    for t in m.parameters():
        with torch.inference_mode(t.is_inference()):
            t.data = t.data.to(torch.float32)


def fwd(m, inf):
    try:
        with torch.inference_mode(inf):
            return f"ok {m(torch.randn(2, 4)).dtype}"
    except Exception as e:
        return f"FAIL {type(e).__name__}: {e}"


for name, fn in (("set_data", set_data), ("module.to", module_to), ("follow", follow)):
    for ctx_name, ctx in (("normal", torch.enable_grad), ("no_grad", torch.no_grad),
                          ("inference_mode", torch.inference_mode)):
        m = make()
        try:
            with ctx():
                fn(m)
            cast = "ok"
        except Exception as e:
            cast = f"FAIL {type(e).__name__}: {e}"
        w = m.weight
        print(f"{name:9s} under {ctx_name:14s}: cast {cast}; is_inference={w.is_inference()} dtype={w.dtype}; "
              f"fwd(inference_mode)={fwd(m, True)}; fwd(normal)={fwd(m, False)}")
```

Output (each cast prints `cast ok`):

| Cast | Mode of the cast | `is_inference()` after | Forward inside / outside `inference_mode()` |
|---|---|---|---|
| `.data` assignment | none, `no_grad()` | `False` | `RuntimeError: Inference tensors do not track version counter.` / the same |
| `.data` assignment | `inference_mode()` | `True` | fp32 / fp32 |
| `module.to(torch.float32)` | none, `no_grad()` | `False` | `RuntimeError: Inference tensors do not track version counter.` / the same |
| `module.to(torch.float32)` | `inference_mode()` | `True` | fp32 / fp32 |
| `.data` assignment in `inference_mode(t.is_inference())` | any | `True` | fp32 / fp32 |

A second run with modules made outside `inference_mode()` and the `.data` assignment gave working forwards inside and
outside `inference_mode()`, for a cast inside and outside `inference_mode()`.
