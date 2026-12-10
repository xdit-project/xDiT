# GEMM and text-encoder quantization

GEMM means general matrix multiplication. Quantization reduces precision in
the linear layers declared by each model. Other components keep their normal
data type. Compare generated output against a run without quantization.

## Formats and hardware

Select `--gemm_quantization fp8`, `fp4`, `fp6`, `a6w4`, or `int8` on a model
that supports it, or two formats as `low=<format>,high=<format>`. The older
`--use_fp8_gemms`, `--use_fp4_gemms`, `--use_int8_gemms`, and
`--use_fp8_text_encoder` flags are deprecated; they still work and print a
warning. The [model table](models.md#memory-and-precision) lists the formats
each model declares. The loader then selects a backend for each format and
checks the installed packages and hardware:

| Format | Hardware and backend requirements |
| --- | --- |
| FP8 | AITER block-scale FP8 on RDNA 4 (`gfx1200`/`gfx1201`) when AITER is installed; otherwise torchao. CUDA FP8 requires compute capability 8.9 or newer. |
| FP4 | AITER MXFP4 on ROCm `gfx950`/`gfx1250`, or torchao NVFP4 on CUDA compute capability 10.0 or newer. RDNA 4 does not support this path. |
| FP6 / A6W4 | AITER MXFP6 and A6W4 on ROCm `gfx950` with the corresponding AITER ASM kernels. A6W4 requires eager, GPU-resident loading. |
| INT8 | torchao on CUDA, declared by Z-Image and Z-Image-Turbo; AITER's 4-wave INT8 GEMM on ROCm `gfx950`, declared by Wan2.2 T2V. A model runs INT8 only on the platform whose backend it declares. Linear layers the backend cannot take remain unquantized. |

To also quantize a supported text encoder, add `--quantize_text_encoder` to
any GEMM profile. Text encoders load as FP8: a profile without FP8, such as
`fp4`, still quantizes the encoder to FP8. For AITER streaming text-encoder FP8
on RDNA 4, use Transformers 5 or newer. Older Transformers uses post-load
conversion where supported; memory-efficient FSDP rejects that fallback.
Native torchao loading also depends on compatible Diffusers/Transformers APIs.
The loader reports its selected route and any fallback.

<a id="per-model-fp4-and-int8-targets"></a>

## Targets and schedules

The runner declares the eligible transformer blocks and text encoders, and the
blocks or layers that matter most for quality. The declaration names modules,
not formats; the profile supplies the formats:

- One format, such as `--gemm_quantization fp8`, quantizes every declared
  target to that format. A model can limit a single-format run to the layers
  that tolerate one format for the whole run: MiniMax-H3 then quantizes only
  each block's fused QKV projection and feed-forward input projection, whatever
  the format.
- Two formats, such as `--gemm_quantization low=fp4,high=fp8`, quantize every
  layer of the declared targets to the low format and keep the
  quality-sensitive blocks or layers at the high format. On dual-transformer
  Wan 2.2, the low format covers the first transformer and the second stays at
  the high format.

See `gemm_targets` in the selected model's `settings` for its exact targets.
The run log lists the format that each target takes.

On supported ROCm/AITER paths, `--use_hybrid_gemm_schedule` runs the high format
at the start and end of denoising and the low format in between. CUDA does not
support this per-step precision schedule.
Advanced target overrides and explicit schedules belong in
[`examples/gemm_config.yaml`](https://github.com/xdit-project/xDiT/blob/main/examples/gemm_config.yaml):

```bash
xdit --model Wan2.2-T2V --prompt "Clouds over a mountain lake" \
    --gemm_quantization low=fp4,high=fp6 \
    --gemm_config examples/gemm_config.yaml
```

This profile requires `gfx950` and the corresponding AITER kernels. The YAML
configures the selected profile; it does not select a precision by itself.

<a id="flag-combinations-and-exclusions"></a>
Explicit `--gemm_quantization` takes precedence over deprecated format selectors.
`--gemm_config` takes precedence over the deprecated prefix/suffix overrides;
an explicit YAML schedule cannot be combined with the simple schedule flags.
Advanced target overrides and schedules require a profile with two precision
formats. A run fails at load time, before it reads any weights, when the model
does not declare a selected format or no installed backend can store it on
this hardware.

## Examples

FP8 on RDNA 4, including the supported FLUX text encoder:

```bash
xdit --model FLUX.1-dev --prompt "A lighthouse in a winter storm" \
    --gemm_quantization fp8 --quantize_text_encoder
```

NVFP4 on CUDA Blackwell:

```bash
xdit --model FLUX.2-dev --prompt "A studio photograph of a glass sculpture" \
    --gemm_quantization fp4
```

Check [model capabilities](models.md) and installed kernels before using either
command. For loading routes and offload restrictions, see [memory controls](memory.md).
