# Spectral Progressive Diffusion

Spectral Progressive Diffusion (SPD) starts denoising on a reduced spatial grid.
At expansion, a discrete cosine transform (DCT) gives the low-frequency
coefficients. SPD adds higher-frequency coefficients from the request's
original noise. An inverse DCT reconstructs the full spatial grid. SPD adjusts
the scheduler time and finishes denoising with the same checkpoint weights.

[![SPD starts on a reduced grid, restores frequency bands from the original noise, and finishes on the full grid](../assets/spectral-progressive-diffusion.svg)](../assets/spectral-progressive-diffusion.svg)

Use SPD with [Wan2.2 I2V](#wan22-image-to-video) or
[FLUX.3 klein base](#flux3-klein-base). For another checkpoint,
[fit a power law](#fit-a-power-law) to its latents.

## Runner settings

| Option | Meaning |
| --- | --- |
| `--use_spd` | Enable SPD on a supported checkpoint. |
| `--spd_scales` | Increasing spatial scales ending at `1.0`. The default is `0.75 1.0`. The runner rounds each scale to a supported grid. |
| `--spd_tolerance` | Error tolerance for leaving a reduced stage. Use a value strictly between zero and one. FLUX.3 only. |
| `--spd_full_steps` | Steps at full size before the reduced stages. The default is `5`. FLUX.3 only. |
| `--spd_window` | Scale of the attention window. The default `0` keeps the backend's own attention. FLUX.3 only. |

See the [CLI reference](cli.md#spectral-progressive-diffusion) for defaults.
Each stage needs a distinct grid. `--spd_scales 1` keeps the native run. Use
Ulysses with Ring and PipeFusion disabled. To use [step caching](caching.md) with SPD,
select `--cache_method dbcache`. A change of grid forces DBCache to compute
fresh residuals on the new grid. On a grid between the first and the last, every
step computes.

## Wan2.2 image-to-video

Select `Wan2.2-I2V` and use one reduced stage followed by full resolution.
Use a schedule with at least two high-noise steps and one low-noise step.
Expansion occurs on the last high-noise step. At 40 steps and flow shift 5,
the high-noise expert runs at full resolution on step 14 (zero-based), and
the low-noise expert starts on step 15. The expert boundary sets the expansion
step, so the runner ignores `--spd_tolerance`, `--spd_full_steps` and
`--spd_window`, and warns if you change them.

The pipeline derives effective dimensions from the reference. Use a reference
with the desired aspect ratio or add `--resize_input_images`.

```bash
xdit --model Wan2.2-I2V --input_images reference.jpg \
    --prompt "A tabby cat turns to watch the waves come in" \
    --width 832 --height 1104 --num_frames 81 --num_inference_steps 40 \
    --flow_shift 5 --ulysses_degree 8 --attention_backend aiter_bf16 \
    --use_parallel_vae --use_torch_compile --use_spd
```

For the tested DBCache configuration, add `--cache_method dbcache` and pass
`'{"Fn_compute_blocks":1,"residual_diff_threshold":0.2,"enable_taylorseer":false}'`
to `--cache_config`.

## FLUX.3 klein base

Select `flux-3-image-klein-base`. The runner plans the stages as in
[Coarse-to-Sparse Diffusion](https://arxiv.org/abs/2612.10446), from a power law
of the clean latents: a stage ends when the noise no longer covers its highest
frequency. After each change of grid, the runner spaces the remaining steps
evenly again. Scales start from `0.25` (tested with up to three reduced stages):

```bash
xdit --model FLUX.3-image-klein-base --prompt "A lighthouse on a cliff at dawn" \
    --height 4096 --width 4096 --num_inference_steps 50 \
    --use_cfg_parallel --ulysses_degree 4 \
    --attention_backend aiter_bf16 --use_parallel_vae --use_torch_compile \
    --use_spd --spd_scales 0.25 0.5 0.75 1
```

The first `--spd_full_steps` steps run at full size, because they settle the
composition. The run then drops to the smallest stage that the noise still
covers. These steps are not part of the paper. Set `--spd_full_steps 0` for the
paper's schedule, which is faster but changes the composition of an image much
more. The run needs at least two more steps than `--spd_full_steps`.

A higher `--spd_tolerance` accepts more estimated error from discarded
frequencies and ends each stage later. SPD changes the image. Compare outputs
on your own prompts before you use it. SPD pays off on high-resolution grids
(for example `2048x4096` and `4096x4096`), where attention dominates; on small
grids such as `1024x1024`, compiled dense runs with CUDA graphs are faster.

### Attention window

`--spd_window 1` also limits attention to a window that shrinks as the noise
falls, as in the paper. It needs `--attention_backend aiter_bf16` or
`aiter_fp8`, on a GPU for which AITER has a block-sparse MHA v4 kernel. The
prompt attends everywhere, and every token attends to the prompt.

The window covers whole rows of the image. Odd steps pass the image column by
column, so that both axes stay local. Attention stays dense while the window
covers most of the image, and on grids of up to 128x128 tokens (2048x2048
pixels), where the sparse kernels save no time. The window does not support
reference images or `--cache_method`.

### Step caching

To add DBCache, use Cache-DiT 1.5.7, `--use_cfg_parallel`, and
`--ulysses_degree 4` with Ring and PipeFusion disabled. The preset uses two
probe blocks, threshold `0.16`, the `fast` step mask, and TaylorSeer.

## Fit a power law

A checkpoint whose stages follow a power law needs two numbers, which belong to
its VAE: the `amplitude` and `beta` of `PowerLaw` (`amplitude * f**-beta`, with
frequency `f` in cycles per full-grid cell, so one law covers every output size
and aspect ratio).

### Capture native sampler cells

Record the checkpoint and xDiT revisions, dependency versions, device
allocation, and command for each capture.

Run from the repository root. Give each capture its own output directory. Use
one prompt and one iteration, with SPD, compilation, caching, and warmup
disabled. This example captures one fitting case on a single accelerator.
Choose hardware and parallelism that can run your target grid.

```bash
PYTHONPATH="$PWD" torchrun --standalone --nproc-per-node=1 \
    scripts/diagnostics/capture_spd_latents.py \
    --model flux-3-image-klein-base --height 1024 --width 1024 \
    --prompt "A red bicycle beside a brick wall" --seed 1 \
    --output_directory captures/fit-a
```

Check that each case writes `sampler_cells_dp0_call0.pt` with the prepared
noise and final native sampler state. Measure latency in separate runs to
exclude capture overhead.

### Fit the captures

Run the fit on CPU.

```bash
PYTHONPATH="$PWD" python scripts/diagnostics/fit_spd_power_law.py \
    captures/fit-*/sampler_cells_dp0_call0.pt
```

It prints `amplitude` and `beta` for all captures together and for each capture
alone. Capture several prompts at each output size that you want to support,
and compare the separate fits. Give the result to the runner's
`PowerLawPlanner`. Then compare native and SPD outputs, and warmed end-to-end
latency, on the target workloads.
