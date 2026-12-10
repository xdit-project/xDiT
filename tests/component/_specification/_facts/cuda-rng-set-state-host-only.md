# `torch.cuda.set_rng_state` and `CUDAGeneratorImpl::set_state`

## Facts

In torch `2.13.0+git3369fa2`:

1. `CUDAGeneratorImpl::get_state()` and `CUDAGeneratorImpl::set_state()`
   ([CUDAGeneratorImpl.cpp](/app/_my_src/pytorch/aten/src/ATen/cuda/CUDAGeneratorImpl.cpp)) read and
   write only host-side state (the 8-byte `seed` and 8-byte `philox_offset` in a 16-byte CPU `uint8` tensor); they
   make no CUDA/HIP runtime calls themselves.
2. In Python, `torch.cuda.set_rng_state(new_state, device="cuda")`
   ([random.py:49-79](/venv/lib/python3.12/site-packages/torch/cuda/random.py#L49-L79)) calls
   `current_device()` inside the callback when `device.index is None` (the default `device="cuda"`), before indexing
   `torch.cuda.default_generators[idx]` and calling `default_generator.set_state(new_state)`. Passing an explicit
   device index (e.g., `device=torch.device("cuda", idx)`) avoids calling `current_device()`.
3. Both facts come from reading the source only; they were not observed in a run.

## Consequences

1. Restoring a saved CUDA RNG state with `default_generator.set_state()` neither launches device work nor synchronizes
   the device. `torch.cuda.set_rng_state(saved)` with the default `device="cuda"` also calls `current_device()`; an
   explicit device index avoids that call.
2. After a failure on the device, a restore of the RNG state does not show whether the device is healthy. An explicit
   device synchronization is still necessary.

## How the facts were established

Source inspection on 2026-12-09 of `/venv/lib/python3.12/site-packages/torch/cuda/random.py` (lines 1-90) and
`/app/_my_src/pytorch/aten/src/ATen/cuda/CUDAGeneratorImpl.cpp` (commit `3369fa23f83`, matching
`torch.__version__ == "2.13.0+git3369fa2"` in `/venv`).
