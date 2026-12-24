# Spectral Progressive Diffusion

Spectral Progressive Diffusion (SPD) starts denoising on a reduced spatial grid.
At expansion, a discrete cosine transform (DCT) gives the low-frequency
coefficients. SPD adds higher-frequency coefficients from the request's
original noise. An inverse DCT reconstructs the full spatial grid. SPD adjusts
the scheduler time and finishes denoising with the same checkpoint weights.

[![SPD starts on a reduced grid, restores frequency bands from the original noise, and finishes on the full grid](../assets/spectral-progressive-diffusion.svg)](../assets/spectral-progressive-diffusion.svg)

Use SPD with [Wan2.2 I2V](#wan22-image-to-video) or
[FLUX.3 klein base](#flux3-klein-base). For another checkpoint that uses a
spectrum-based schedule, [calibrate a preset](#calibrate-a-spectrum-preset).

## Runner settings

| Option | Meaning |
| --- | --- |
| `--use_spd` | Enable SPD on a supported checkpoint. |
| `--spd_scales` | Increasing spatial scales ending at `1.0`. The default is `0.75 1.0`. The runner rounds each scale to a supported grid. |
| `--spd_tolerance` | Error tolerance for spectrum-based scheduling. Use a value strictly between zero and one. |
| `--spd_schedule` | How the stages are planned: the calibrated `spectrum` (default), or `c2s` for [Coarse-to-Sparse Diffusion](#coarse-to-sparse-diffusion). |
| `--spd_window` | Scale of the `c2s` attention window. `0` keeps the backend's own attention. |
| `--spd_full_steps` | Steps that `c2s` runs at full size before its reduced stages. The default is `5`. |

See the [CLI reference](cli.md#spectral-progressive-diffusion) for defaults.
Each stage needs a distinct grid and at least one denoising step. Use Ulysses
with Ring and PipeFusion disabled. To use [step caching](caching.md) with SPD,
select `--cache_method dbcache`. Expansion forces DBCache to compute fresh
residuals on the new grid.

## Wan2.2 image-to-video

Select `Wan2.2-I2V` and use one reduced stage followed by full resolution.
Use a schedule with at least two high-noise steps and one low-noise step.
Expansion occurs on the last high-noise step. At 40 steps and flow shift 5,
the high-noise expert runs at full resolution on step 14 (zero-based), and
the low-noise expert starts on step 15. Leave `--spd_tolerance` at its default.
The runner warns if SPD is enabled with a custom tolerance because the expert
boundary sets the expansion step.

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

Select `flux-3-image-klein-base` and set both output dimensions to 2048 or both
to 4096, including for reference edits. For the 50-step native schedule, use
the default scales with `--spd_tolerance 0.04`. The spectrum also covers
`--spd_scales 0.5 1`. A higher tolerance accepts more estimated error from
discarded frequencies and can move expansion to a later denoising step.

To add DBCache, use Cache-DiT 1.5.7, `--use_cfg_parallel`, and
`--ulysses_degree 4` with Ring and PipeFusion disabled. The preset uses two
probe blocks, threshold `0.16`, and disables TaylorSeer.

## Coarse-to-Sparse Diffusion

[Coarse-to-Sparse Diffusion](https://arxiv.org/abs/2612.10446) (C2S) extends SPD
on FLUX.3 klein base. It runs the first steps at full size, because they settle
the composition. It then drops to a reduced grid, stays there longer than the
default schedule, and re-spaces the remaining steps after each change of grid.
It also shrinks an attention window at every step. Image tokens attend to nearby rows, or columns on every other step.
Prompt tokens attend everywhere, and every token attends to them.

```bash
xdit --model FLUX.3-image-klein-base --prompt "A lighthouse on a cliff at dawn" \
    --height 4096 --width 4096 --use_cfg_parallel --ulysses_degree 4 \
    --attention_backend aiter_bf16 --use_parallel_vae --use_torch_compile \
    --use_spd --spd_schedule c2s --spd_scales 0.25 0.5 0.75 1
```

The full-size first steps are not part of the paper. Set `--spd_full_steps 0` for
the paper's schedule, which is faster but changes the composition of an image
much more. Compare outputs on your own prompts before you use C2S.

The window needs `aiter_bf16` or `aiter_fp8`, and turns CUDA graphs off for the
transformer. With another backend, such as Sol-Attn, set `--spd_window 0` to use
the C2S stages alone. C2S does not support step caching. The window does not
support reference images.

## Calibrate a spectrum preset

### Choose the inputs

Use a checkpoint with sampler-cell capture support and install its
[Diffusers requirements](models.md). Before inspecting spectra, choose the
target grids, schedules, reduced scales, fit rules, and acceptance gates.
Assign prompts and seeds to fitting and held-out cases. Use at least three
distinct fitting grids and at least one independent held-out case.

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

### Analyze the fitting spectra

Run the analyzer on CPU. Check `spectra.json` for power per channel and the
cutoff for each reduced scale.

```bash
PYTHONPATH="$PWD" python scripts/diagnostics/analyze_spd_spectra.py \
    --input captures/fit-*/sampler_cells_dp0_call0.pt \
    --scales 0.5 0.75 --tolerance 0.01 --output spectra.json
```

### Fit and validate the preset

Fit the power envelope on CPU. Pass the fitting captures to `--train`.
The fitter estimates the slope from those profiles and bounds the cutoffs at
each tested scale. The largest fitting grid must have at least
`--min-area-ratio` times the area of the smallest grid.

```bash
python scripts/diagnostics/fit_spd_spectrum.py \
    --train captures/fit-*/sampler_cells_dp0_call0.pt \
    --heldout captures/heldout-*/sampler_cells_dp0_call0.pt \
    --scales 0.5 0.75 --tolerance 0.01 --fit-band 0.08 0.45 \
    --train-margin 1.2 --loo-margin 1.0 --heldout-margin 1.0 --min-area-ratio 1.5 \
    --output fit-raw.json
```

Require `gates.candidate_passes_all_gates: true` in `fit-raw.json`. The gate
checks fitting-set, leave-one-out and held-out margins, coverage of discarded
radial bands, and repeated envelope violations in the same channel.

Keep the raw report. Repeat the command with the same inputs and settings
and add `--round-coefficients 12 --output fit-rounded.json`. Require the same
gate in the rounded report. Use `fit.rounded_empirical_spectrum` for the preset
and keep its measured frequency and area ranges.

Before enabling the preset, compare native and SPD outputs and warmed
end-to-end latency on the target workloads.
