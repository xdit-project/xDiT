# Capture, budget memory and replay real pipelines

## wan22-spike-a-results.md

On Wan2.2 I2V with 8 Ulysses ranks, hooks and a `decode` wrapper see all component calls, `torch.save()`/`torch.load()` restore them, and same-process replays are bitwise equal.

1. The interception mechanisms of [component_paths_5.md](../../component_paths_5.md): 5 work on the real objects without xDiT changes.
2. Data files must keep tuples, dicts, `None`, `bool` and strided CUDA tensors, including stride-0 one-element views.
3. Chunk views make `blocks[0]` input files 8 times larger than the views; budget about 18 GB per rank.
4. The original signature of `pipe.vae.decode` is already `(*args, **kwargs)`.

## wan22-spike-b-results.md

On Wan2.2 I2V with 8 Ulysses ranks, B builds and runs with blocked vendor packages, `sdpa_efficient` and fp32 weights; the dtype audit finds no sub-fp32 operation, and A's calls replay.

1. A reference instance B needs no xDiT change for this configuration.
2. An in-place `t.data` cast of `pipe.components`, in each tensor's inference mode, reaches all Wan2.2 weights.
3. fp32 weights add about 64 GiB per rank; the reserved peak is about 171 GiB.
4. A plain cast of A's inputs loses storage offsets, sizes and sharing; [requirements_RL.md](../../requirements_RL.md): RL100.2 needs its own cast.
5. A-vs-B deviations reach relative L2 about 1 % and cosine 0.99994 for these elements.

## ltx2-scheduler-deepcopy.md

The diffusers LTX-2 pipelines of the xDiT LTX-2.x runners deep-copy the scheduler in each call and step the copy.

1. Wrapping `scheduler.step` changes each call of that LTX-2 pipeline and counts its audio steps.
2. Affected-code lists for owner copies include the LTX-2.x runners but not the current Cosmos3 runner.
