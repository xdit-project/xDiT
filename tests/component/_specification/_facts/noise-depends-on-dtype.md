# The same random-number state gives other noise in another dtype

## Facts

In torch `2.13.0+git3369fa2` on the CPU, from one state of the default CPU generator, compared with `torch.float32`:

1. `torch.randn()` in `torch.bfloat16` or `torch.float16`:
   1. With at most 16 elements, or with a multiple of 16 elements (1024 and 100000), the values are close: the median difference is below 1e-3, and no value differs by more than 0.05. The state after the draw is the same.
   2. With 17, 24 and 1000 elements, 16 values differ by more than 0.05, up to about 2.9, and the state after the draw is another one. Thus each later draw also differs.
2. `torch.rand()` in `torch.bfloat16` or `torch.float16`: the state after the draw is always the same, and the median difference is below 1e-3. Some values differ by more than 0.05: 197 of 100000 in `torch.bfloat16` (one of them by 0.9996 in a draw of 1000 elements), and 22 of 100000 in `torch.float16`.
3. `torch.float64` gives unrelated values, except `torch.randn()` with at most 6 elements, the only such sizes of the probe (4 and 6), where the values are equal.

Limits: one seed, a contiguous result, CPU only. The generators of CUDA devices were not examined. The causes were not examined.

## Consequences

1. A component that draws noise in the dtype of its input or of its weights gets other noise in an instance that runs in `torch.float32`, although the replay restores the same random-number state. A comparison of the outputs of A and B then contains this difference.
2. For some sizes, 16 values are unrelated, so the largest difference between A and B can be much larger than the rounding error of the dtype.
3. A fake component whose output must differ from A only by rounding draws its noise in one fixed dtype and then casts it.
4. A replay in the same dtype is not affected.

## How the facts were established

[CPU probes](noise-depends-on-dtype_code.md) on 2026-12-30, Python 3.12.3, no visible GPU.
