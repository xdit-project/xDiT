# Size of the CPU random-number state, and what `torch.set_rng_state()` checks

## Facts

In torch `2.13.0+git3369fa2`:

1. `torch.get_rng_state()` returns a contiguous 1-D CPU `uint8` tensor with 5056 elements. The size is the same for each
   CPU generator, and draws do not change it. It is `sizeof(CPUGeneratorImplState)`, thus a property of the torch
   version ([CPUGeneratorImpl.cpp:133-148](/app/_my_src/pytorch/aten/src/ATen/CPUGeneratorImpl.cpp)).
2. `torch.set_rng_state()` raises:
   1. `TypeError` for `None`, and `TypeError("RNG state must be a torch.ByteTensor")` for another dtype;
   2. `RuntimeError` for a tensor that is not contiguous;
   3. `RuntimeError("Expected a CPUGeneratorImplState of size 5056 but found the input RNG state size to be N")` for each
      other number of elements, also 0;
   4. `RuntimeError("Invalid mt19937 state")` for the right size with zeros or random bytes.
3. It accepts a 2-D tensor with 5056 elements: it checks `numel()`, not the shape.

## Consequences

1. A check of a saved state compares its size with `torch.get_rng_state().numel()`, not with the literal 5056.
2. A state of the right size can still make `torch.set_rng_state()` raise, so a size check alone does not guarantee a
   successful restore. `torch.Generator().set_state(state)` tests the content without a change of the default generator.

## How the facts were established

CPU probe on 2026-12-23, Python 3.12.3, torch 2.13.0+git3369fa2
([cpu-rng-state-size-checks_code.md](cpu-rng-state-size-checks_code.md)), and the cited source (commit `3369fa23f83`).
The remark about `torch.Generator().set_state()` in item: consequence 2 comes from the source only: it runs the same
`CPUGeneratorImpl::set_state()`.
