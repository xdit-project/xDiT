# Future work after version 1

Follow a title for the limitation and proposed work. For additions, see [plan.md](../plan.md): 3.8.

## 1 [Shallow and deep copies can share an attribute wrapper, advancing the wrong scheduler or counter](items/1.md)

## 2 [Move duplicated CI code from `.ci/run.py` into xDiT](items/2.md)

## 3 [Forwarded attribute reads can hide internal calls to wrapped functions or `torch.compile()` modules’ `forward` (NOT_REACHED)](items/3.md)

## 4 [VDN-H3 permits TF32 for one `float32` matrix product, so B can have less than full `float32` precision](items/4.md)

## 5 [With `bfloat16` inputs, Z-Image can run a custom Triton kernel of xDiT in A and in B, so an error of the kernel stays hidden](items/5.md)

## 6 [LingBot-Video might fail in B with a dtype error (`bfloat16` inputs, `float32` expert weights)](items/6.md)

## 7 [An xDiT option inside a list value of a setting that B replaces or removes gives A and B different run arguments, for example another seed, number of ranks or parallel layout](items/7.md)

## 8 [The launcher does not set `expandable_segments:True` for B, because the option can silently corrupt tensors on ROCm (memory fragmentation, `PYTORCH_ALLOC_CONF`)](items/8.md)

## 9 [Very large rank logs make each poll of the launcher slow (about 15 s for 1 million records), so it finds a missed deadline later](items/9.md)
