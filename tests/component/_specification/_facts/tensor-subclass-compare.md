# `torch.Tensor` subclasses in outputs: save, load, and byte-view comparison

## Facts

1. `DTensor` (with `Replicate()` and `Shard(0)` placements), `FakeTensor`, a plain `torch.Tensor` subclass
   (`_make_subclass`), and a custom `__torch_dispatch__` wrapper subclass (`_make_wrapper_subclass`) all satisfy
   `isinstance(t, torch.Tensor)`, `t.layout == torch.strided`, `not t.is_nested`, `t.device.type == "cpu"`, and
   `not t.is_quantized`.
2. In `t.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)` and `torch.equal()` on CPU
   (torch 2.13):
   1. `torch.nn.Parameter`: the byte view returns a plain `torch.Tensor`, and `torch.equal()` against a plain
      `torch.Tensor` byte view returns `True`.
   2. A plain `torch.Tensor` subclass (`_make_subclass`): the byte view stays an instance of the subclass; extra
      Python attributes on the subclass are ignored.
   3. A `__torch_dispatch__` wrapper subclass that does not support `aten.view.dtype`: `.view(torch.uint8)` raises
      `RuntimeError`.
   4. `FakeTensor`: `torch.equal()` on the byte views raises `DataDependentOutputException` (`aten.equal.default`).
   5. `DTensor`: the byte view stays a `DTensor`. Comparing a `DTensor` byte view with a plain `torch.Tensor` byte
      view via `torch.equal()` raises `RuntimeError: aten.equal.default got mixed torch.Tensor and DTensor, need to
      convert all torch.Tensor to DTensor before calling distributed operators!`.
3. `DTensor` saves with `torch.save()` and loads with `torch.load(weights_only=False, map_location="cpu")` even
   after `torch.distributed.destroy_process_group()` (emitting a `DeviceMesh` warning). On the unpickled `DTensor`
   with no default process group initialized, `torch.equal(loaded, loaded)` raises
   `ValueError: Default process group has not been initialized, please make sure to call init_process_group.`.
   (For a 1-rank mesh, `.to(torch.float64)`, subtraction, `.abs().max().item()`, `torch.linalg.vector_norm().item()`,
   and `torch.isnan().any().item()` did not require a collective; multi-rank `Shard` meshes were not probed.)
4. Probed on the CPU only; `DTensor` only with a 1-rank `gloo` process group.

## Consequences

1. Passing `is_supported_tensor()` (`layout == torch.strided`, `not is_nested`, `device.type in ("cpu", "cuda")`)
   and `not is_quantized` does not prevent arbitrary `torch.Tensor` subclasses from reaching `save_outputs()` and
   `compare_outputs()`.
2. A tensor subclass in `result` or `expected` can raise inside `compare_outputs()` (either in `.view(torch.uint8)`
   or in `torch.equal()`, including mixed subclass vs plain `torch.Tensor`), crashing the rank if `compare_outputs()`
   exceptions are treated as harness defects ([instance_a.md](../instance_a.md), section 7.3.5).
3. Restricting output tensors to exact `torch.Tensor` or `torch.nn.Parameter` (as FD30.3 does for inputs), or
   explicitly handling non-base subclasses in `save_outputs()` and `compare_outputs()`, closes this failure mode.

## How the facts were established

Probes on 2026-12-09, torch 2.13.0+git3369fa2 (the ROCm build in `/venv`), Python 3.12.3, CPU only:

1. Tested `MySub` (`torch.Tensor._make_subclass`), `DispatchSub` (`torch.Tensor._make_wrapper_subclass` rejecting
   `aten.view.dtype`), `torch.nn.Parameter`, and `FakeTensor` (inside `FakeTensorMode()`).
2. Tested `DTensor` with a 1-rank `gloo` process group (`init_device_mesh("cpu", (1,))`, `Replicate()` and
   `Shard(0)`): saved with `torch.save()`, ran `torch.equal(bv(dt_rep), bv(plain))` and `bv(dt_shd)` inside the
   group, then destroyed the process group and loaded with `torch.load(buf, weights_only=False, map_location="cpu")`,
   running `.to(torch.float64)`, `loaded - loaded`, `bv()`, `torch.equal()`, `.abs().max().item()`,
   `torch.linalg.vector_norm().item()`, and `torch.isnan().any().item()`.
