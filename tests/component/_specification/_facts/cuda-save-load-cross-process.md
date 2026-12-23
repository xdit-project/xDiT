# Inputs on CUDA, saved in one process and replayed in another

## Facts

Two ranks started by torchrun with `nccl`, under `torch.inference_mode()`. One process group saved the inputs and the
outputs. A second process group, started after the first ended, read them. Rank r used `cuda:r` in both. The results were
the same on both ranks.

1. **One file.** One `torch.save()` call of a `dict` with `args`, `kwargs`, the random-number states and the data pointers,
   and `torch.load(weights_only=False)` without `map_location`, restored:
   1. for each tensor (slices, a transpose, a one-element tensor with stride 0, other dtypes): the device with its index, the
      dtype, the sizes, the strides, the storage offset, the storage size and the values, and one shared storage for the views
      of one storage;
   2. one object for a tensor, a `torch.Generator` or a PIL image that the inputs contain two times;
   3. the exact type of `tuple`, `list`, a named tuple, `dict`, `OrderedDict`, `defaultdict` (with its `default_factory`) and
      the xDiT dataclasses `AttentionMaskWithMeta` and `_TextKeys`;
   4. both random-number states as 1-D CPU `uint8` tensors.
2. **Generator on a CUDA device.** The loaded object is a `torch.Generator` on the same device index, with the same initial
   seed. Its next draws are bitwise those of the original, which had made draws before the save. The save does not change
   the state of the original (separate probe in one process, on the CPU and on one GPU: the states before and after the save are equal).
3. **Replays in the second process.** With the saved states set, these calls gave bitwise the saved outputs:
   1. a function that adds draws of the default CPU generator, of the default CUDA generator and of a CUDA generator argument;
   2. `FlowMatchEulerDiscreteScheduler.step()` with `stochastic_sampling=True` and `generator=`;
   3. a small random bf16 `WanTransformer3DModel`, its block and its `attn1`, captured with hooks in two calls.
4. **Cast.** A cast that converts each bf16 storage once to fp32 and makes each view again with `Tensor.set_()` kept the
   sizes, the strides, the offsets (in elements), the storage sharing and the object identity, also inside the dataclasses that
   were made again with `cls(**fields)`. It left the arguments unchanged. The small Wan model in fp32 ran with these inputs
   (relative L2 deviation from the bf16 outputs at most 0.0053).
5. **Two dtypes on one CUDA storage.** `torch.save()` raises `RuntimeError` (view the same data as different types). With
   `UntypedStorage.clone()`, which keeps the device, for one of the dtypes, the save and the load give both values.
6. **State checks of torch.** The CUDA state has 16 bytes. `torch.cuda.set_rng_state()` raises `RuntimeError("RNG state is
   wrong size")` for 15 and 17 bytes and `TypeError` for a float tensor. It accepts a 2-D tensor with 16 elements.

## Consequences

1. `torch.Generator` and `PIL.Image.Image` can be permitted input leaves without code of their own for the save or the load.
2. Rank r of the process that reads needs the device index of rank r of the process that wrote.
3. torch itself rejects a random-number state of a wrong size when it is set, on the CPU and on CUDA.

## Limits

1. One run. It shows that these round trips and replays work, not that each replay in another process is bitwise equal.
2. The Wan model was small and used SDPA attention, not the wrappers and the attention backends of xDiT. For the real model in
   one process, see [wan22-spike-a-results.md](wan22-spike-a-results.md).
3. A PIL image was saved and loaded, but no pipeline got it as an argument.

## How the facts were established

GPU probe on 2026-12-23 with `/opt/brr/brr run --gpus 2`, Python 3.12.3, torch 2.13.0+git3369fa2 (ROCm), Pillow 12.3.0,
gfx950, xDiT commit `48e6ae4a` ([cuda-save-load-cross-process_code.md](cuda-save-load-cross-process_code.md)).
