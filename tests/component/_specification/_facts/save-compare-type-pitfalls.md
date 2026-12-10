# `torch.save()` preserves `t.__dict__` and `requires_grad`; `float4`/`bits*` fail `.to(float64)`

## Facts

In torch `2.13.0+git3369fa2` (Python `3.12.3`, CPU):

1. `torch.save()` and `torch.load()` pickle and restore `t.__dict__` on plain `torch.Tensor` and `torch.nn.Parameter`
   objects (including any tensors or arbitrary objects attached as Python attributes).
2. Inside `torch.inference_mode()`, `torch.load()` preserves `requires_grad=True` on plain `torch.Tensor` objects and
   marks loaded tensors with `is_inference() == True`.
3. `torch.float4_e2m1fn_x2`, `torch.bits8`, `torch.bits16`, `torch.bits1x8`, `torch.bits2x4`, `torch.bits4x2`, and
   `torch.int1`–`torch.int7` / `torch.uint1`–`torch.uint7` all raise `NotImplementedError: "copy_" not implemented` on
   `.to(torch.float64)`.
4. `isinstance(numpy.float64("nan"), float)` is `True`, yet `numpy.float64("nan") == numpy.float64("nan")` is `False`
   and `numpy.float64(0.0) == numpy.float64(-0.0)` is `True`.

## Consequences

1. `torch.save()` saves the Python attributes of a tensor (`t.__dict__`), with any objects in them. A check of the types
   of the saved data that walks only containers does not see these objects.
2. A tensor that `set_()` makes on a clone has no Python attributes and `requires_grad=False`, so it differs from the
   original in these properties unless the code copies them.
3. Tensors that `torch.load()` makes inside `torch.inference_mode()` are inference tensors, so code that leaves
   inference mode cannot change them in place.
4. `float4_e2m1fn_x2`, `bits*` and sub-byte integer tensors cannot be converted to `float64`, so metrics that compute in
   `float64` must reject them or handle them separately.
5. A bitwise comparison of `float` values must test `isinstance(a, float)`, not `type(a) is float`. Otherwise it
   compares `numpy.float64` values with `==`, which is not bitwise.

## How the facts were established

CPU probe on 2026-12-09 with `/venv/bin/python` (Python `3.12.3`, torch `2.13.0+git3369fa2`): saved a plain
`torch.Tensor` with `requires_grad=True` and `t.custom_attr = torch.zeros(1)` and loaded it under
`torch.inference_mode()` (`requires_grad == True`, `is_inference() == True`, `__dict__` keys `['custom_attr']`);
called `.to(torch.float64)` on `float4_e2m1fn_x2`, `bits8`, `bits16`, and `int1`; tested `numpy.float64` equality.
