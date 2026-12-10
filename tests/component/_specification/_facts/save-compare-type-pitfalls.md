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

1. Walking only container elements in `save_inputs()` misses tensors or unsupported objects stored in `t.__dict__` of
   plain `torch.Tensor`/`torch.nn.Parameter` inputs, violating FD30.3; cloning plain tensors via `set_()` without
   restoring `requires_grad=True` drops `requires_grad`.
2. Allowing `float4_e2m1fn_x2` and `bits*` in `save_outputs()` passes tensors to pytest that TM30's `float64` metric
   computation cannot convert.
3. In `compare_outputs()`, using `type(a) is float` instead of `isinstance(a, float)` routes `numpy.float64` leaves to
   `a == b` instead of bitwise `struct.pack("<d", ...)`, breaking NaN and `-0.0` bitwise equality.

## How the facts were established

CPU probe on 2026-12-09 with `/venv/bin/python` (Python `3.12.3`, torch `2.13.0+git3369fa2`): saved a plain
`torch.Tensor` with `requires_grad=True` and `t.custom_attr = torch.zeros(1)` and loaded it under
`torch.inference_mode()` (`requires_grad == True`, `is_inference() == True`, `__dict__` keys `['custom_attr']`);
called `.to(torch.float64)` on `float4_e2m1fn_x2`, `bits8`, `bits16`, and `int1`; tested `numpy.float64` equality.
