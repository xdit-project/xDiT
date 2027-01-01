# CFG parallelism

[中文](cfg_parallel_zh.md)

Classifier-free guidance (CFG) combines positive and negative prompt predictions.
`--use_cfg_parallel` assigns ranks to two prediction branches, then gathers their
predictions before guidance and the scheduler step. Its degree is fixed at 2.

[![Two CFG branches compute predictions separately, then gather before guidance](../assets/cfg-parallel.svg)](../assets/cfg-parallel.svg)

Z-Image supports CFG parallelism and defaults to guidance scale 4:

```bash
xdit --model Z-Image --use_cfg_parallel \
    --prompt "A cat running in a garden"
```

This command launches two ranks. For eight ranks, add `--ulysses_degree 4`.
Each branch then uses four sequence-parallel ranks. See [hybrid layouts](hybrid.md) and the
[model capability matrix](../runner/models.md) for supported combinations.

Use CFG parallelism only while both prediction branches are active.
Z-Image requires Diffusers 0.36 or newer. Z-Image-Turbo does not support CFG
parallelism and disables CFG by default. FLUX.1-dev uses a guidance embedding
instead of two branches and does not support CFG parallelism.

Ordinary CFG also works on one rank. Parallelism benefits depend on the workload
and communication cost.

## FLUX.3: image blocks shared by both branches

FLUX.3's image-only blocks read the latents, the timestep, and the image positions, but
not the prompt, so both branches would compute the same. With `--use_cfg_parallel`, the
ranks of both branches run these blocks once, as one Ulysses group:

```bash
xdit --model flux-3-image-klein-base --use_cfg_parallel --ulysses_degree 4 \
    --prompt "A lighthouse on a rocky coast"
```

Here, the image-only blocks run on eight ranks and the joint blocks on four per branch.
There is no option to set. Each branch runs its own image-only blocks when the run uses:

- Ring, or a number of ranks that does not divide FLUX.3's 24 attention heads
- one GPU per branch (`--ulysses_degree 1`), where the added exchanges cost at least as
  much time as sharing saves
- ranks on more than one node
- reference images
- a prompt or negative prompt of more than 512 tokens
- an image whose tokens do not divide over all ranks
- a sparse attention backend that selects blocks of neighbouring tokens
- an attention window (`--spd_window`), on the steps where it applies
