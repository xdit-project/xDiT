# Implicit state and byte representation in saved data

## Facts

1. A non-slotted dataclass with `field(init=False, default=torch.tensor([1.]))` had an empty instance dictionary. After saving the instance and its field together, changing the tensor to 2 and loading both, the field was the original tensor (2), not the separately restored tensor (1).
2. A descriptor field whose setter doubles the value stored 2 for an argument of 1. The save and load kept 2. Rebuilding the fields in order with `object.__setattr__()` on a new instance gave 4, even without a cast. The field stored its value in another field, a dictionary copied first.
3. Under `torch.inference_mode()`, two distinct views of one zero-byte CPU storage loaded with distinct `untyped_storage()._cdata` values. Both `float32` with `float32` and `float32` with `int32` saved and loaded. Repeated references to the same tensor kept object identity. With four elements, equal dtypes kept storage sharing and different dtypes raised `RuntimeError` at the save.
4. A PIL image of mode `1` with a set pixel gave a boolean tensor through `torch.from_numpy(numpy.array(image))`. Its byte was 255 before and after the save and load. `torch.ones_like()` gave 1. `torch.equal()` on the boolean tensors returned true.

## Consequences

1. A walk with `getattr()` can see data that default serialization does not capture. The replay can change both the value and identity of an input without any file damage.
2. Bypassing `__init__()` does not bypass descriptor setters. A copy can apply the original transformation twice.
3. Sharing of a zero-byte storage is not equivalent to identity of a repeated tensor. No data bytes overlap in this case.
4. A comparison of logical values and a comparison of raw bytes can disagree even for boolean outputs.

## How the facts were established

[CPU probes](save-implicit-state_code.md), 2026-12-23, CPython 3.12.3, torch `2.13.0+git3369fa2`, NumPy 2.5.3, Pillow 12.3.0. In-memory files, one process, default serialization and `weights_only=False`. No GPU tested. The observations apply to the classes, layouts and image mode shown.

1. [Dataclass field initialization](/usr/lib/python3.12/dataclasses.py#L519-L537) omits the assignment for this default; lookup uses the class attribute.
2. The [save](/venv/lib/python3.12/site-packages/torch/serialization.py#L1224-L1234) skips the dtype check for pointer zero. The [load](/venv/lib/python3.12/site-packages/torch/serialization.py#L2158-L2187) does not cache the storage for that pointer.
3. [Pillow's array interface](/venv/lib/python3.12/site-packages/PIL/Image.py#L805-L815) expands mode `1` to bytes with the raw `L` encoder.
