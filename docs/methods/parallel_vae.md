<a id="patch-parallel-vae"></a>

# Parallel VAE

The VAE converts between images or video and model latents. Its activations can
be a memory bottleneck at high resolution. xDiT uses
[DistVAE](https://github.com/xdit-project/DistVAE) to distribute supported VAEs.

## Start with row sharding

With tiling disabled and a supported VAE, **`--use_parallel_vae` enables row
sharding**. Supported decoder layers process local rows. Convolutions exchange
boundary rows. GroupNorm shares statistics where required.

Some work remains replicated. The 2D adapter starts sharding after the input
convolution and mid-block. Row sharding aims to reduce activation memory while
matching unsharded decoding within numerical tolerance.

```bash
xdit --model FLUX.1-dev \
    --prompt "A spectacular sunset over the ocean" \
    --ulysses_degree 2 --use_parallel_vae
```

This uses two ranks for both transformer sequence parallelism and VAE decoding.
The runner reuses tensor, sequence, pipeline, and CFG ranks within each data-parallel
group. The flag does not add ranks. For models with parallel encoding support,
the same flag also distributes encoding. There is no separate encoder CLI flag.

[![Default row sharding and optional whole-tile distribution](../assets/parallel-vae.svg)](../assets/parallel-vae.svg)

## Enable tiling when needed

Tiling is a separate memory option, useful on one GPU as well as with parallel
VAE. It decodes overlapping spatial windows instead of the full image or frame.

| Options | Decode path |
| --- | --- |
| `--use_parallel_vae` | Row sharding when tiling is disabled and the VAE supports row adapters. |
| `--enable_tiling` | Local tiled decoding, subject to the VAE's tiling threshold. |
| Both | Whole tiles are assigned to ranks when the VAE has a supported tile adapter; otherwise supported decoders shard rows within each tile. |
| `--enable_slicing` | Slice the batch where supported. This is independent of spatial tiling. |

Whole-tile distribution avoids per-layer row exchange. Overlapping tiles repeat
some decoder work. Tile-local normalization and blending can change the output.
Memory use depends mainly on the tile window, rather than the rank count.
If there are fewer tiles than ranks, DistVAE falls back to decoding the full tile
grid locally on every rank. Smaller tiles do not always reduce peak memory,
especially for video VAEs with temporal state outside the spatial window.

MiniMax-H3 uses native tile dispatch instead of DistVAE row adapters. LTX-2's
diffusion decoder enables native tiling with parallel VAE. Some pipelines enable
VAE tiling during loading. These pipelines use tiling without an explicit
`--enable_tiling` flag. Qwen-Image-2.1's VAE has no DistVAE row adapter: there
`--use_parallel_vae` needs `--enable_tiling` and distributes whole tiles, unless
it uses the sharded decode below.

## Sharded VAE decode

For Wan's `AutoencoderKLWan` (Wan2.1 and Wan2.2 A14B), Qwen-Image's
`AutoencoderKLQwenImage` (Qwen-Image, Qwen-Image-Edit), Qwen-Image-2.1's
`AutoencoderKLQwenImage21`, HunyuanVideo-1.5's `AutoencoderKLHunyuanVideo15`,
`AutoencoderKL` (FLUX.1, FLUX.1 Kontext, Z-Image) and FLUX.2's `AutoencoderKLFlux2`,
`--parallel_vae_impl sharded`
replaces the DistVAE decoder with a row-sharded decode on fused channels-last
kernels. Each rank decodes a band of latent rows. Before each 3x3 convolution
it exchanges boundary rows with its neighbors. On ROCm the exchange uses the SDMA
copy engines, with the copies issued by a GPU kernel on MI300X, MI325X, MI350X
and MI355X; otherwise it uses NCCL (`--parallel_vae_halo`). With
`--ulysses_a2a sdma` at `--ulysses_degree 2`, the SDMA copies are issued the way the
Ulysses copies are
([`--ulysses_sdma_kernel_issue`](../runner/communication.md#sdma-ulysses-transport)). A GroupNorm
all-gathers each band's per-group mean and variance, so every rank normalizes
with the whole image's statistics. The
mid-block attention gathers keys and values at latent resolution, and the decoded
bands are gathered into the full output on every rank. Wan's encoder is sharded
the same way, when the model parallelizes its encoder (Wan2.1 and Wan2.2 A14B
image-to-video): each rank encodes a band of whole latent rows, and the stride-2
downsampling convolutions read one boundary row from the neighbor below. Other
encoders, when parallelized, still use DistVAE, except a GroupNorm encoder (`AutoencoderKL`,
`AutoencoderKLFlux2`) on ROCm with AITER: every rank runs it whole on AITER's
GroupNorm, which is faster than DistVAE's split.

```bash
xdit --model Wan-AI/Wan2.2-T2V-A14B-Diffusers \
    --prompt "A coastal lighthouse above calm water at sunrise" \
    --ulysses_degree 8 --use_parallel_vae --parallel_vae_impl sharded
```

The convolutions use AITER's FlyDSL implicit-GEMM kernel when it is available,
and a built-in Triton kernel otherwise. Set `XDIT_VAE_SHARDED_CONV=triton` to force
the Triton kernel. Results are bitwise reproducible run to run, and identical
for every halo transport. Other VAEs, tiling, patched Wan VAEs (TI2V-5B),
VAEs not loaded in bf16, and group or sequential CPU offload keep the DistVAE
path. Batches decode one sample at a time.

Without `--use_parallel_vae`, on MI355X-class GPUs (gfx950), each rank of the Wan
runners and of Qwen-Image-2.1 decodes `AutoencoderKLWan` and
`AutoencoderKLQwenImage21` alone with the same kernels.
On one rank, the decode exchanges no rows and gathers nothing. The conditions above
apply, and `--use_torch_compile` does not compile these decoders. On one MI355X, a
Wan2.1 decode at 1280x720 with 81 frames takes 0.91 s instead of 3.34 s, and peak
decode memory increases from 10 GiB to 29 GiB.
A Qwen-Image-2.1 decode at 2048x2048 takes the same time as the compiled decoder
and uses 10 GiB instead of 23 GiB. The first decode in each process compiles the
kernels. The runner keeps this out of its average: with `--use_torch_compile`, its
compile warmup runs a decode, and otherwise it drops the first of several timed
iterations. With a single timed iteration and no compile, set
[`--warmup_calls 1`](../runner/cli.md#--warmup_calls). Set
`XDIT_VAE_SHARDED_SINGLE_RANK=0` to use the VAE's own decoder.

## Set an exact tile window

| Options | Units and requirements |
| --- | --- |
| `--vae_tile_size_height`, `--vae_tile_size_width` | Positive output-pixel dimensions; supply both with `--enable_tiling`. |
| `--vae_tile_overlap_height`, `--vae_tile_overlap_width` | Non-negative output-pixel overlap; supply both with `--enable_tiling`. Use zero on an axis that spans the output without tiling. |

The window and overlap must map exactly to the VAE's latent scale and strides.
xDiT rejects unsupported geometry. Clipped edge tiles must also be large enough
for decoder padding. Row sharding needs a valid split with at least one latent row per rank.
Whole-tile dispatch does not have this row-split requirement.

For example, this two-device FLUX.2 Klein configuration uses full-width strips:

```bash
xdit --model black-forest-labs/FLUX.2-klein-4B \
    --prompt "A spectacular sunset over the ocean" \
    --height 2048 --width 2048 \
    --num_inference_steps 4 --guidance_scale 1.0 \
    --ulysses_degree 2 \
    --use_parallel_vae --enable_tiling \
    --vae_tile_size_height 352 --vae_tile_size_width 2048 \
    --vae_tile_overlap_height 88 --vae_tile_overlap_width 0
```

The geometry comes from [AMD's RDNA 4 recipe](https://github.com/AMD-AGI/diffusion-models-inference/blob/13fbb792d3c447e7356114ad219940f5b337c778/benchmark_configs/xdit/flux2_klein.yaml#L139-L163).
Its additional precision, attention, and loading settings require the matching
hardware and software environment.

Compare row sharding, tiling, and unsharded decoding on your workload with fixed
seeds. Measure end-to-end peak memory and latency. Inspect output quality.
VAE weights and final output assembly still consume memory on each rank.
DistVAE's [decode strategy guide](https://github.com/xdit-project/DistVAE/blob/main/docs/strategies.md)
and [tile-window guide](https://github.com/xdit-project/DistVAE/blob/main/docs/tiling.md)
explain the family-specific tradeoffs. See the [runner guide](../runner/runner.md)
for model support. The `xdit` CLI uses existing model ranks for parallel VAE.
