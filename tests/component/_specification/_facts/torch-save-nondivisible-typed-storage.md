# `torch.save()` silently writes unloadable files for non-divisible `TypedStorage`

## Fact

In torch `2.13.0+git3369fa2` (Python `3.12.3`):

1. Dtypes outside `_new_dtypes()` (`int16`, `int32`, `int64`, `float16`, `bfloat16`, `float32`, `float64`, `complex64`,
   `complex128`) serialize through `TypedStorage`
   ([storage.py:539-558](../../../../../../venv/lib/python3.12/site-packages/torch/storage.py#L539-L558),
   [_tensor.py:505-517](../../../../../../venv/lib/python3.12/site-packages/torch/_tensor.py#L505-L517)).
2. `TypedStorage._size()` computes `self._untyped_storage.nbytes() // self._element_size()`
   ([storage.py:1231-1234](../../../../../../venv/lib/python3.12/site-packages/torch/storage.py#L1231-L1234)), whereas
   `_save()` writes `storage.nbytes()` bytes to the zip record
   ([serialization.py:1206-1214](../../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1206-L1214),
   [serialization.py:1286-1305](../../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1286-L1305)).
3. When `storage.nbytes() % tensor.element_size() != 0`, `torch.save()` succeeds without error, and `torch.load()` later
   raises `RuntimeError: record size (...) does not match expected size (...)`.

## How it was established

CPU probe on 2026-12-09 with `/venv/bin/python` (Python `3.12.3`, torch `2.13.0+git3369fa2`):
`u8 = torch.arange(10, dtype=torch.uint8); f32 = u8[:8].view(torch.float32); torch.save(f32, buf)` succeeded;
`torch.load(buf, weights_only=False)` raised
`RuntimeError: record size (10 bytes) does not match expected size (8 bytes = 8 elements * 1 bytes/element) for dtype Byte`.

## Consequences

1. `save_inputs()` cannot rely on `torch.save()` to reject tensors whose storage size is not divisible by
   `element_size()`; it must check `t.untyped_storage().nbytes() % t.element_size() != 0` explicitly (raising
   `UnsupportedData`) so the call gets `UNSUPPORTED` in `phase=run` rather than `FIDELITY_READ_FAILED` or
   `REPLAY_READ_FAILED` in `phase=replay`.
2. `save_outputs()` (which only needs dtype, sizes, and values under FD30.2) must clone/compact such tensors onto an
   exact-sized storage before `torch.save()`.
