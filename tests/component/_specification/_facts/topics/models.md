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

## wan22-m1-harness-run.md

On Wan2.2 I2V with 8 Ulysses ranks, the harness captures and replays all selected calls of A bitwise equal, also blocks replayed before their transformer call.

1. The rank program of A needs no xDiT change for this configuration.
2. State that a parent call sets for its blocks can matter when it changes between calls.
3. The default deadlines of A have a large reserve for this configuration.
4. One fidelity check can take ten times longer than a similar one, probably because of GPU queue evictions.
5. Four cases at 5 steps need about 36 GB of disk space.

## wan22-m2-harness-run.md

On Wan2.2 I2V with 8 Ulysses ranks, the harness runs B in fp32 after A: all fidelity checks pass, and all inputs of A replay.

1. The rank program of B needs no xDiT change for this configuration.
2. The default deadlines of B have a large reserve for this configuration.
3. One call can take more than two times longer than a similar one, probably because of GPU queue evictions.
4. Four cases at 5 steps need about 113 GB of disk space for A and B, partly estimated.
5. B deletes all its dumped files and keeps its replay files.

## ltx2-scheduler-deepcopy.md

The diffusers LTX-2 pipelines of the xDiT LTX-2.x runners deep-copy the scheduler in each call and step the copy.

1. Wrapping `scheduler.step` changes each call of that LTX-2 pipeline and counts its audio steps.
2. Affected-code lists for owner copies include the LTX-2.x runners but not the current Cosmos3 runner.

## component-argument-types.md

Component calls take tensors, plain values, `tuple`, `list`, `dict` and few dataclasses; whole pipelines also take generators and images, and only a few return tensors: the Wan pipeline returns a NumPy array.

1. LTX-2 pipelines, and Krea2 and Ideogram4 with `--output_type`, return tensors and take generators or images.
2. Embedding modules take `torch.dtype`, and rotary embeddings take `torch.device`.
3. No input dataclass has `field(init=False)` or `__post_init__()`.
4. Qwen-Image-2.1 caches and flex-attention masks have no general walk rule.
5. CausalWan calls change their cache arguments in place.
6. Image helpers take PIL images and can return PIL images or NumPy arrays.

## set-timesteps-encoder-types.md

Pipelines pass NumPy arrays and `torch.device` to `scheduler.set_timesteps()`, and `vae.encode()` and LLM text encoders return objects that are not tensors.

1. A harness without `torch.device` inputs rejects the tested `set_timesteps()` arguments and those of Wan I2V.
2. A walk restricted to plain leaves rejects the distribution in `AutoencoderKL.encode()` and `AutoencoderKLWan.encode()`.
3. The tested Qwen3 and Mistral models returned a cache by default, unlike the tested UMT5 encoder.

## legacy-wrapper-hides-modules.md

The eval-mode walk of xDiT finds no module of a legacy pipeline wrapper, which SD3.5 and Lumina2 always use.

1. A component search two attribute levels deep misses every weight of SD3.5 and Lumina2.
2. A search needs three levels, or the `module` attribute of the wrapper.
3. xDiT does not switch modules of these pipelines to eval mode.
