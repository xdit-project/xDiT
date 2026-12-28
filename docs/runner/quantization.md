# GEMM and text-encoder quantization

GEMM means general matrix multiplication. Quantization reduces precision in
the linear layers declared by each model. Other components keep their normal
data type. Compare generated output against a run without quantization.

## Formats and hardware

Select `--gemm_quantization fp8`, `fp4`, `fp6`, `a6w4`, or `int8` on a model
that supports it. The older `--use_fp8_gemms`, `--use_fp4_gemms`, and
`--use_int8_gemms` flags are deprecated. The backend also checks the installed
packages and hardware:

| Format | Hardware and backend requirements |
| --- | --- |
| FP8 | With AITER installed: block-scale FP8 on RDNA 4 (`gfx1200`/`gfx1201`), and per-token FP8 on hipBLASLt for the transformer on `gfx950` unless it compiles without CUDA graphs (see below). Otherwise torchao, with per-row scales on `gfx942`. CUDA FP8 requires compute capability 8.9 or newer. |
| FP4 | AITER MXFP4 on ROCm `gfx950`/`gfx1250`, or torchao NVFP4 on CUDA compute capability 10.0 or newer. RDNA 4 does not support this path. |
| FP6 / A6W4 | Supported Wan runners on ROCm `gfx950` with the corresponding AITER ASM kernels. A6W4 requires eager, GPU-resident loading. |
| INT8 | torchao on CUDA, declared by Z-Image and Z-Image-Turbo; AITER's 4-wave INT8 GEMM on ROCm `gfx950`, declared by Wan2.2 T2V. A model runs INT8 only on the platform whose backend it declares. Linear layers the backend cannot take remain unquantized. |

On `gfx950`, `--gemm_quantization fp8` selects per-token FP8 for the
transformer, except where `--use_torch_compile` compiles it without CUDA graphs:
there each per-token linear takes more host time than a compiled torchao one.
Host-issued `--ulysses_a2a sdma` sends compile the transformer without graphs,
as does the `default` compile mode; kernel-issued ones keep them
(`--ulysses_sdma_kernel_issue on`, or `auto` where a kernel can issue them).
The two backends give different images, so the same FP8 command gives other images when
the transformer compiles without CUDA graphs; `fp8_gemm_backend: torchao` in
`--gemm_config` keeps torchao in every mode. Torchao stays for FP8 weights under
FSDP2, with `--attention_a2a_output mori`, and for text
encoders unless `--gemm_config` sets `fp8_text_encoder_backend: per_token`.
Where the runner loads its transformer through `loader.load_transformer`, the
load fills it block by block if the model supports that, on any number of
ranks. Otherwise each rank loads the BF16 weights onto its GPU and converts
them there, unless CPU offload is on.

To quantize a supported text encoder, set `--use_fp8_text_encoder` and a GEMM
profile containing FP8. For AITER streaming text-encoder FP8
on RDNA 4, use Transformers 5 or newer. Older Transformers uses post-load
conversion where supported; memory-efficient FSDP rejects that fallback.
Native torchao loading also depends on compatible Diffusers/Transformers APIs.
The loader reports its selected route and any fallback.

<a id="per-model-fp4-and-int8-targets"></a>

## Targets and schedules

The runner declares eligible transformer blocks and text encoders. Some FP4
models retain selected blocks or layers at higher precision for quality. On
dual-transformer Wan 2.2, the FP4 targets cover the first transformer and the
second stays at higher precision. See the selected model's `settings` for its
exact targets and overrides.

Profiles such as `--gemm_quantization low=fp4,high=fp8` select two precision formats.
On supported ROCm/AITER paths, `--use_hybrid_gemm_schedule` uses higher precision
at the start and end of denoising. CUDA does not support this per-step precision schedule.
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
With `--gemm_quantization fp8`, the YAML key `fp8_gemm_backend: torchao` keeps
torchao where AITER FP8 is the default. With `--use_fp8_text_encoder`,
`fp8_text_encoder_backend: per_token` gives the text encoders the transformer's
per-token FP8 where the transformer runs it.
`--gemm_config` takes precedence over the deprecated prefix/suffix overrides;
an explicit YAML schedule cannot be combined with the simple schedule flags.
Do not mix INT8 with other formats. Advanced target overrides require a
profile with two precision formats.

On `gfx950` with AITER's per-token FP8 and `--use_torch_compile`,
`XFUSER_FLUX3_LN_MOD_FP8=1` computes each FLUX.3 block's LayerNorm, modulation
and FP8 quantization of its input in one Triton kernel. The block's Q/K/V and
gate-up GEMMs take its FP8 codes instead of quantizing that input themselves.

- Before compiling, each GPU checks on probe rows that the codes and scales are
  those of the path it replaces, bit for bit. Where they are not, and under CPU
  offload or `--inductor_autotune_reductions`, the runner logs a warning and
  the blocks keep their own quantizations.
- Where a rank's rows span the image and a reference, the joint blocks also keep
  their own quantizations, without a warning.

## Examples

FP8 on RDNA 4, including the supported FLUX text encoder:

```bash
xdit --model FLUX.1-dev --prompt "A lighthouse in a winter storm" \
    --gemm_quantization fp8 --use_fp8_text_encoder
```

NVFP4 on CUDA Blackwell:

```bash
xdit --model FLUX.2-dev --prompt "A studio photograph of a glass sculpture" \
    --gemm_quantization fp4
```

Check [model capabilities](models.md) and installed kernels before using either
command. For loading routes and offload restrictions, see [memory controls](memory.md).
