# Boundaries of a single `torch.save()` and of image conversion

## Facts

1. For two views of the same eight bytes, `torch.save()` followed by `torch.load(weights_only=False)` kept one storage for `uint8` with `uint16` and for `uint16` with `uint32`. The save raised `RuntimeError` for `float32` with `int32`, and for `float32` with an `int16` view at element offset 1 expanded to four elements. In the last case the tensor data pointers differed. All four pairs had the same Python storage object within each pair in this run.
2. Two references to one `float` (`1.25`) or one `int` (`1234567`) loaded as different objects. Two references to one tensor loaded as one object. Two evaluations of `tuple([])` returned the same object in the interpreter, without a save.
3. A tensor in `PIL.Image.Image.info` and the same tensor in a non-item attribute of an `OrderedDict` loaded as one tensor. Neither a walk of mapping entries nor a walk that stops at the image reaches these references.
4. A frozen dataclass with `slots=True` inherited an instance dictionary from an ordinary class. A tensor added to that dictionary was absent after the load, without an exception. No class declared slots by hand.
5. The loaded `torch.default_generator` had the same state as the CPU default generator but was a different generator object.
6. On a little-endian host, `torch.from_numpy(numpy.array(image))` raised `ValueError` for a PIL image of mode `I;16B` (`>u2`, non-native byte order). Mode `I;16` gave a `torch.uint16` tensor.

## Consequences

1. Different tensor dtypes alone do not predict a save error. To force a conflict, use different legacy storage dtypes on the same nonzero storage pointer. Comparing tensor pointers can miss a conflict. Separating every pair of different tensor dtypes is a stronger policy than the serializer requires.
2. A single file cannot by itself guarantee identity for all repeated scalars. Rebuilding an exact empty tuple cannot guarantee a new object on this interpreter.
3. Serialized state outside container entries or in an image can escape tensor checks and casts. Conversely, a walk of dataclass fields and the instance dictionary can find values that the file omits.
4. If a call draws both through a default generator argument and implicitly, restoring the default state separately from the argument can split one stream into two.
5. Failure of the array-to-tensor conversion is possible for an image as well as for a direct array argument.

## How the facts were established

CPU probe on 2026-12-23, CPython 3.12.3, torch `2.13.0+git3369fa2`, NumPy 2.5.3 and Pillow 12.3.0 ([save-payload-boundaries_code.md](save-payload-boundaries_code.md)). The observations cover these values and classes only. No accelerator, file corruption or custom pickle methods were involved.

1. [Tensor reduction](/venv/lib/python3.12/site-packages/torch/_tensor.py#L497-L509) uses untyped storage for [new dtypes](/venv/lib/python3.12/site-packages/torch/storage.py#L539-L558). [The serializer](/venv/lib/python3.12/site-packages/torch/serialization.py#L1205-L1234) counts an untyped storage as `uint8` for the pointer check and deduplicates by `_cdata`.
2. [Pillow](/venv/lib/python3.12/site-packages/PIL/Image.py#L827-L840) saves `info`. Python [generates state methods](/usr/lib/python3.12/dataclasses.py#L1230-L1235) that [save only fields](/usr/lib/python3.12/dataclasses.py#L1159-L1166) for frozen slotted dataclasses.
3. The [generator reduction](/app/_my_src/pytorch/torch/csrc/Generator.cpp#L234-L279) gives a constructor, device and state, not a reference to the default generator.
