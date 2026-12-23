# `torch.save()`/`torch.load()` of values that are not tensors

## Facts

In torch `2.13.0+git3369fa2`, `torch.load(weights_only=False)` of a file of `torch.save()`:

1. Keeps the exact class and the value of: `PIL.Image.Image` (modes RGB, L and P, also `info`),
   `PIL.JpegImagePlugin.JpegImageFile`, `torch.Generator` on the CPU, NumPy arrays, `numpy.float64`, `numpy.int64`,
   `numpy.bool_`, `torch.dtype`, `torch.device`, `torch.Size`, `torch.layout`, `enum.Enum` (also with a `str` base), `slice`,
   `range`, `Ellipsis`, `bytes`, `complex`, a function that the reader can import, named tuples, `OrderedDict`,
   `defaultdict` with an importable `default_factory`, and dataclasses, also frozen ones.
2. Keeps the identity: an object at two places of one saved object is one object after the load. Probed for a PIL image,
   a `torch.Generator`, a frozen dataclass and a tensor; views keep their common storage.
3. Keeps the insertion order of `dict` and `defaultdict`.
4. Does not call `__init__()` or `__post_init__()` of a dataclass. A field with `field(init=False)` keeps its saved value.
5. A CPU `torch.Generator` continues with the same draws as the original, also when it holds a cached normal value.
6. Fails for `torch.memory_format` (`TypeError`), a lambda, and a `defaultdict` whose `default_factory` is a lambda
   (`PicklingError`).
7. `torch.Generator` on a CUDA device: `__reduce__()` gives `torch.Generator`, its device **with the index**, and the initial
   seed, the offset and the state; `__setstate__()` restores all three
   ([Generator.cpp:234-300](/app/_my_src/pytorch/torch/csrc/Generator.cpp)). So the load makes a generator on the saved
   device index, and `map_location` has no effect on it. A run without `map_location` confirmed the device, the seed and the
   draws ([cuda-save-load-cross-process.md](cuda-save-load-cross-process.md): fact 2). The effect of `map_location` is from the
   source only.

`diffusers.utils.load_image()`, `Image.convert("RGB")` and `Image.resize()` return the exact class `PIL.Image.Image`, also
for a JPEG file.

`torch.Size` is an instance of `tuple` without `_fields`, `bool` is an `int`, and `numpy.float64` is a `float`.

## Consequences

1. A list of permitted types is a decision of scope: `torch.save()` itself does not force one, except for item: fact 6.
2. A rebuild with `cls(**fields)` differs from the load: it runs `__init__()` and `__post_init__()` again, and it raises
   `TypeError` for a field with `field(init=False)`.
3. A file with a generator of a CUDA device needs that device index in the process that loads it.

## How the facts were established

CPU probe on 2026-12-23, Python 3.12.3, torch 2.13.0+git3369fa2, Pillow 12.3.0
([leaf-types-save-round-trip_code.md](leaf-types-save-round-trip_code.md)); item: fact 7 from the source at commit
`3369fa23f83`.
