# A distributed parameter is a `Parameter` only through the attribute `_is_param` in its `__dict__`

## Facts

1. A `bfloat16` weight of a `Linear` split with `ColwiseParallel` had `vars(weight) == {'_is_param': True}`. A plain `torch.nn.Parameter` has an empty `__dict__`.
2. `weight.to(torch.float32)` inside `inference_mode()` gave a tensor with an empty `__dict__`, for which `isinstance(copy, torch.nn.Parameter)` was false and `requires_grad` was false.
3. After `copy._is_param = True`, `isinstance(copy, torch.nn.Parameter)` was true, but `requires_grad` stayed false.

## Consequences

1. Code that copies the attributes of a split weight to a cast copy also makes the copy a `Parameter` for `isinstance()`, without a call of `torch.nn.Parameter()`.
2. A test of the cast that checks only `isinstance(weight, torch.nn.Parameter)` passes when the code does not wrap the copy. A check of `requires_grad`, for a weight with `True` and one with `False`, shows a missing wrap and a missing `requires_grad` argument.

## Evidence

[CPU probe](dtensor-param-marker_code.md) with one `gloo` rank, Python 3.12.3, torch 2.13.0+git3369fa2. The metaclass of `Parameter` reads the attribute, and its constructor sets it for tensor subclasses (`/venv/lib/python3.12/site-packages/torch/nn/parameter.py:20-24,69`). For consequence 2, the cast of [dtensor-swap-cast.md](dtensor-swap-cast.md) was run without the wrap and without the argument: the weight lost `requires_grad=True`, or got it instead of `False`.
