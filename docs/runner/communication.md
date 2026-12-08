# Communication options

[Ulysses](../methods/usp.md) exchanges attention tokens and heads using all-to-all
collectives. The default path uses the selected device runtime and attention
backend, including supported CUDA, ROCm, and Ascend environments. Start with that
path and measure your workload before changing the transport.

| Control | What changes | Current requirements |
| --- | --- | --- |
| Default | Regular Ulysses collectives | A supported model, layout, and device backend |
| `--ulysses_a2a sdma` | Uses SDMA copy engines for eligible input and output exchanges | ROCm, one node, and supported dense attention calls |
| `--ulysses_a2a flydsl` | Uses AITER's FlyDSL attention all-to-all for eligible bf16 input and output exchanges | ROCm/AITER, one node, Ulysses degree 2 or 4 |
| `--use_fp8_comms` | Quantizes eligible Q/K/V and attention-output exchanges | Model support and a pre-quantization attention backend; current kernels use ROCm/AITER |
| `--attention_a2a` | Replaces the input exchange with AITER's intranode transport | Supported Wan models, ROCm/AITER, and MORI SHMEM |
| `--attention_a2a_output mori` | Also replaces the output exchange, sending the attention output already quantized for the output projection | `--attention_a2a`, Wan2.2 T2V or Wan2.1/2.2 I2V on `gfx950`, and a quantized output-projection GEMM profile |

These controls affect communication tensors. [GEMM quantization](quantization.md)
controls linear-layer compute precision. [Attention backend selection](attention.md)
controls the attention kernel. Check the [model tables](models.md) before combining features.

## SDMA Ulysses transport

On ROCm, `--ulysses_a2a sdma` uses GPU copy engines for both Ulysses exchanges.
It can overlap communication with attention and Q/K/V projections. Support was
validated upstream on `gfx942` and `gfx950`; measure latency on your workload.

SDMA pays where each rank's share of the sequence is large. With a small share, its
cost per exchange outweighs the overlap, and every head group adds exchanges.
`--ulysses_sdma_kernel_issue` lowers that cost: a GPU kernel issues the copies instead
of the host, so CUDA graphs replay the exchange and the transformer keeps its graphs.
FLUX.3-klein-base on eight MI355X (`gfx950`), CFG parallel with `--ulysses_degree 4`,
latency against the default all-to-all:

| Size | `--ulysses_a2a sdma` | with `--ulysses_sdma_overlap_qkv` | with `--ulysses_sdma_kernel_issue` | with both |
| --- | --- | --- | --- | --- |
| 1024x1024 | +34% (+7% with `--ulysses_sdma_head_groups 1`) | +34% | -10% | -14% |
| 1536x1536 | -5% | -10% | -12% | -16% |
| 2048x2048 | -10% | -15% | -13% | -17% |
| 4096x4096 | -7% | -10% | -8% | -10% |

The other models ran on the same machine with `--ulysses_degree 8` and no CFG parallel.
MiniMax-H3 at 768x1344 was 7% faster, and 10% with `--ulysses_sdma_overlap_qkv`.
Z-Image at 1088x1920, FLUX.2-dev at 1024x1024, and Qwen-Image and Qwen-Image-Edit at
2048x2048 were 4% to 12% slower with `--ulysses_a2a sdma`. With
`--ulysses_sdma_kernel_issue` as well, FLUX.2-dev was 5% faster than the default
all-to-all, Z-Image and Qwen-Image 1% to 2% faster, and MiniMax-H3 as fast as without it.
On `gfx950` the FLUX.3-klein-base image is not bit-identical to the default
all-to-all's (42 to 43 dB PSNR at 2048x2048) but repeats from run to run, with either
option.
On eight MI325X (`gfx942`), where FLUX.3-klein-base stores its linear weights
transposed, `--ulysses_sdma_overlap_qkv` took 2048x2048 another 4% below
`--ulysses_a2a sdma` alone (46 dB PSNR from its image, which repeats from run to run).
There, with `--ulysses_degree 8` and `--ulysses_sdma_kernel_issue`, FLUX.2-dev at
1024x1024 was 5% faster than the default all-to-all and Z-Image at 1088x1920 9% slower
(1% slower with `--ulysses_sdma_head_groups 1`); FLUX.3-klein-base and MiniMax-H3 were
as fast as with host-issued copies. The images repeat from run to run, and with one
head group they are bit-identical to the default all-to-all's.

```bash
xdit --model flux-3-image-klein-base --prompt "A lighthouse on a rocky coast" \
    --height 2048 --width 2048 \
    --use_cfg_parallel --ulysses_degree 4 --attention_backend aiter_bf16 \
    --ulysses_a2a sdma --ulysses_sdma_overlap_qkv --use_torch_compile
```

Use one node with peer-accessible GPUs. The transport builds with `hipcc` on first
use, or loads a prebuilt library from `XDIT_SDMA_LIB`. See the
[build script](https://github.com/xdit-project/xDiT/blob/main/xfuser/core/distributed/sdma/build.py).
`--attention_a2a` and SDMA are mutually exclusive.

| Option | Effect |
| --- | --- |
| `--ulysses_sdma_head_groups` | Splits each rank's heads into groups; effective default 2. Exchanges overlap other groups' attention. |
| `--ulysses_sdma_group_streams` | Runs each group's attention on a separate stream. |
| `--ulysses_sdma_overlap_qkv` | Overlaps projection with exchange. MiniMax-H3 and FLUX.3 project per group and retain a second Q/K/V weight copy. Wan sends Q/K before projecting V, without that copy. With CPU offload, only Wan's approach applies. |
| `--ulysses_sdma_kernel_issue` | Issues the copies from a GPU kernel on the compute stream instead of from the host: CUDA graphs replay the exchange, and a send costs no host work. Validated on `gfx942` and `gfx950`. Needs a ROCm installation that ships the KFD thunk as a static library (`libhsakmt.a` with its headers), which the transport links to open copy-engine queues of its own. |

These options require `--ulysses_a2a sdma`. Unsupported calls fall back to regular
collectives with a warning: Ring, FP8 communication, PipeFusion KV caching, head
balancing, sparse kernels, attention masks, and certain padded joint-text layouts.
FP8 communication is carried only where `--ulysses_sdma_overlap_qkv` projects Q/K/V
one head group at a time and a kernel quantizes each group as it packs it (FLUX.3
on `gfx950` or `gfx942` with FlyDSL): once the scales are calibrated, the SDMA copies
move FP8 tensors.
While SDMA is selected without `--ulysses_sdma_kernel_issue`, the runner disables
transformer CUDA graphs because host-issued copies cannot replay; other components
can retain their graphs.
Where `--ulysses_sdma_overlap_qkv` projects Q/K/V one head group at a time, it also
compiles the transformer in Inductor's deterministic mode and without persistent
reductions: per-group projections leave a reduction whose block size Inductor would
otherwise pick by timing, which changed the image between runs, and whose form it
would pick from the resolution compiled first and then serve from its cache to every
resolution. Models that send Q/K first (Wan) and runs under
CPU offload project all heads at once and compile as before.
`XDIT_SDMA_WAIT_S` sets the wait timeout in seconds (default 30). A rank that is still
compiling when its peers reach an exchange counts against it: raise the timeout if a
recompilation in the middle of a run (a new resolution, the end of the FP8 calibration)
can take one rank that much longer than the others.
`XDIT_SDMA_ALLOW_UNTESTED=1` permits other GPU architectures.
With `--ulysses_a2a sdma` the runner starts ROCr with `HSA_ENABLE_SDMA_HDP_FLUSH=0`,
which drops a flush of the host data path that ROCr otherwise queues before every SDMA
copy in the process; the transport's GPU-to-GPU copies do not need it. Set the variable
to `1` to keep ROCr's default.

## FlyDSL Ulysses transport

On ROCm, `--ulysses_a2a flydsl` moves both Ulysses exchanges onto AITER's FlyDSL
attention all-to-all, which writes straight into peer GPUs' receive buffers. The data
stays bf16, so the output matches the default path bit for bit. It was measured on
MI350P (PCIe only) with MiniMax-H3, where it helps most at Ulysses degree 2; measure
your workload.

```bash
xdit --model MiniMax-H3 --prompt "A lighthouse on a rocky coast" \
    --ulysses_degree 2 --attention_backend aiter_bf16 \
    --ulysses_a2a flydsl --use_torch_compile
```

A call takes this path when Q, K and V share one shape with batch size 1, head dim 128,
dtype bf16 and heads divisible by the Ulysses degree. Ring attention, joint tensors,
grouped-query K/V, extra Ulysses inputs and head balancing stay on regular collectives
with a warning. `--attention_a2a` and `--use_fp8_comms` are mutually exclusive with it.
At startup every rank checks for ROCm on `gfx942` or `gfx950`, AITER's FlyDSL attention
all-to-all, and Ulysses groups within one host; the run stops if any check fails.
The transport keeps receive buffers for up to four exchange shapes; further shapes use
regular collectives with a warning. The exchanges are issued from the host, so a compiled
transformer runs them between its CUDA graph partitions.

## FP8 communication

Q, K, and V are the attention queries, keys, and values.
For a supported ROCm/AITER environment, this example uses four Ulysses ranks:

```bash
xdit --model FLUX.1-dev --prompt "A lighthouse in a winter storm" \
    --ulysses_degree 4 --attention_backend aiter_fp8 --use_fp8_comms
```

Requirements:

- Ulysses degree must exceed 1, and the model must declare FP8 communication support.
- At least one selected or scheduled backend must accept pre-quantized inputs.
  Current choices are `aiter_fp8` and `aiter_flydsl_fp8`; the latter requires
  `gfx1201`. Their Ring path is unsupported, so use `--ring_degree 1`.
  An FP8 attention backend that lacks this capability cannot enable FP8 comms.
- CPU offload and PipeFusion are rejected. Joint/replicated text can impose further
  model restrictions: FLUX.1-dev rejects FP8 comms when text cannot be split evenly.
- The required AITER APIs and supported tensor layouts must be available. Check
  the installed kernel requirements before enabling the flag.

The runner uses the generation inputs for an additional calibration run before
inference and compilation. It discards that output and keeps per-layer Q/K/V/output scales.
FP8 can reduce exchanged tensor sizes, but adds quantization work and can change
output. It does not guarantee lower latency. Compare the same prompts and seeds with regular communication.

| Scale option | Use |
| --- | --- |
| `--fp8_comms_scale` | Positive fixed scale; skips automatic per-layer calibration. Use only with a scale validated for your workload. |
| `--fp8_comms_safety_factor` | Calibration headroom in `(0, 1]`, default `0.85`. A smaller value increases the scale and leaves more room before saturation. |

## Attention A2A

Supported Wan2.2 T2V and Wan2.1/2.2 I2V adapters can use AITER's intranode
Attention A2A transport for the input Ulysses exchange. The output exchange uses
the regular collective unless the [output hop](#output-hop) is enabled.
`--attention_a2a` and `--use_fp8_comms` are mutually exclusive. Choose one
transport optimization.

```bash
xdit --model Wan2.2-T2V --prompt "A motorcycle on a coastal highway" \
    --ulysses_degree 8 --attention_backend aiter_fp8 \
    --attention_a2a auto --use_torch_compile
```

The transport requires compatible AITER and MORI SHMEM, batch size 1, head
dimension 128, and intranode Ulysses degree 2, 4, or 8. Ring and sparse-attention
head balancing are unsupported. **MX profiles require `gfx950`**; on `gfx942`,
`e4m3-e4m3` and `int8-e4m3` run either explicitly or through auto.

Auto selects a recipe from the dense attention backend:

| Backend | Profile |
| --- | --- |
| `aiter_fp8` | `e4m3-e4m3` |
| `aiter_i8fp8` | `int8-e4m3` |
| `aiter_mxfp8` | `mxfp8-e4m3` |
| `aiter_f8f6` | `e4m3-mxfp6` |
| `aiter_mxfp6` | `mxfp6-e4m3` |
| `aiter_f6f6` | `mxfp6-mxfp6` |
| `aiter_f6f4` | `mxfp6-mxfp4` |
| `aiter_mxfp4`, `aiter_f4f4` | `mxfp4-mxfp4` |

An explicit profile requires the matching attention backend from this table.
For hybrid attention, set `--attention_a2a auto`. Every scheduled backend must
have an A2A recipe. A BF16 endpoint such as `aiter` has no recipe, so the ordinary
BF16/FP8 hybrid example cannot also enable A2A. These transport requirements are
stricter than selecting the attention kernel alone.

`--attention_a2a_hadamard auto` uses the recipe's validated rotation placement.
Overrides are `preprocess`, `transport`, `epilogue`, and `none`.
The `int8-e4m3` profile rejects `transport` rotation; use `auto`/`none` for its
native recipe or `preprocess` for explicit rotation. The runner rejects unsupported
Torch/AITER interfaces. Set `--attention_a2a none` to use the default transport.

### Output hop

`--attention_a2a_output mori` also replaces the output Ulysses exchange. xDiT
quantizes the attention output directly into the activation format of the
following output projection and sends it with AITER's intranode transport, so the
projection skips its own activation quantization:

```bash
xdit --model Wan2.2-T2V --prompt "A motorcycle on a coastal highway" \
    --ulysses_degree 8 --attention_backend aiter_fp8 \
    --attention_a2a auto --attention_a2a_output mori \
    --gemm_quantization fp8 --use_torch_compile
```

Each block transports the format its output projection consumes:

| Output projection | Transported activation |
| --- | --- |
| TorchAO FP8 (`fp8`) | `e4m3_external_scale`: FP8 with one descale per destination rank, derived exactly as TorchAO's dynamic per-tensor activation quantization would |
| MXFP4 (`fp4`) | `mxfp4`: E2M1 with E8M0 per-1x32 scales in the A4W4 layout |
| MXFP6 (`fp6`) and A6W4 (`a6w4`) | `mxfp6`: packed values and scales in the A6W6/A6W4 layout |

The output hop requires an enabled `--attention_a2a` profile, `gfx950`, and a
`--gemm_quantization` profile built from `fp8`, `fp4`, `fp6`, or `a6w4`,
including the `low=fp4` pairs and `--use_hybrid_gemm_schedule`. A projection that
consumes BF16 is an error rather than a silent fallback to the regular
collective. Wan2.2 T2V and Wan2.1/2.2 I2V support the output hop.

See the [CLI reference](cli.md#attention-backends-and-communication) for syntax,
[FP8 communication implementation](https://github.com/xdit-project/xDiT/blob/main/xfuser/core/distributed/fp8_comms.py),
and [A2A validation](https://github.com/xdit-project/xDiT/blob/main/xfuser/core/distributed/attention_a2a.py)
for current contracts.
