# In-place dtype cast of a distributed parameter with swap_tensors

## Facts

1. On one and on two CPU ranks, a model of two bias-free `Linear` layers with `ColwiseParallel` and `RowwiseParallel` and `bfloat16` weights was cast inside `torch.inference_mode()`: a copy `w.to(torch.float32)`, wrapped in `torch.nn.Parameter`, then `torch.utils.swap_tensors(w, copy)`. Each weight stayed the same object. The outer dtype, the dtype of the local tensor and the dtype of the distribution metadata were `float32`, and the placements and the local values were correct. The forward pass agreed with the plain `float32` model (largest difference 0.0 on one rank, 6e-8 on two ranks).
2. `swap_tensors()` also exchanges the instance `__dict__`. An attribute that was set on the weight stays on it only if the code first copies it to the copy.
3. If a weak reference to the weight exists, `swap_tensors()` raises `RuntimeError: Cannot swap t1 because it has weakref associated with it`, and the weight stays `bfloat16`.
4. `torch.utils._python_dispatch.is_traceable_wrapper_subclass()` is true for the distributed weights and false for a plain tensor and a plain `Parameter`.

## Consequences

This cast works where an assignment to `.data` leaves the local tensor in the old dtype ([dtensor-data-cast.md](dtensor-data-cast.md)). Code that holds weak references to the weights blocks it with an error, not silently.

## Evidence

[CPU probe](dtensor-swap-cast_code.md) with `gloo`, Python 3.12.3, torch 2.13.0+git3369fa2. `torch.nn.Module._apply()` uses the same method for such parameters (`/venv/lib/python3.12/site-packages/torch/nn/modules/module.py:967-986`). Not tested: GPUs and a full model, so it is not known if xDiT holds weak references to such weights.
