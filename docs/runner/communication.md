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
| `--attention_a2a` | Replaces the input exchange with AITER's intranode transport | Supported Wan models, ROCm/AITER, and MORI SHMEM. Not enabled on an Ascend NPU (rejected at startup: the transport is the AITER CUDA/ROCm quantized-sidestream path) |
| `--attention_a2a_output mori` | Replaces the output exchange, sending the attention output already quantized for the output projection; with or without `--attention_a2a` | Wan2.2 T2V or Wan2.1/2.2 I2V, and a quantized output-projection GEMM profile (`fp8` only on `gfx942`) |
| `--pre_attention_monokernel` | Runs the Q/K/V projection, Q/K preparation, quantization and input exchange of each self-attention as one kernel | A [model that takes it](models.md#communication-caching-and-adapters), MXFP6 GEMMs (or INT8 where the model has them on ROCm), and the Attention A2A requirements |
| `--post_attention_monokernel` | Also runs the output exchange and the rest of each block on AITER's A6W6 GEMM, with the norms and residuals fused into it | `--pre_attention_monokernel` and MXFP6 GEMMs |

On Ascend NPU, `--ulysses_a2a sdma` is rejected (SDMA copy engines are ROCm-only);
use the default HCCL all-to-all. The AITER transport options above stay unavailable
on NPU.

These controls affect communication tensors. [GEMM quantization](quantization.md)
controls linear-layer compute precision. [Attention backend selection](attention.md)
controls the attention kernel. Check the [model tables](models.md) before combining features.

## SDMA Ulysses transport

On ROCm, `--ulysses_a2a sdma` uses GPU copy engines for both Ulysses exchanges.
It can overlap communication with attention and Q/K/V projections. Support was
validated upstream on `gfx942` and `gfx950`; measure latency on your workload.

SDMA pays where each rank's share of the sequence is large. With a small share, its
cost per exchange outweighs the overlap, and every head group adds exchanges.
Kernel-issued sends lower that cost: a GPU kernel issues the copies instead of the host,
so CUDA graphs replay the exchange and the transformer keeps its graphs.
`--ulysses_sdma_kernel_issue` selects who issues the sends. Its default, `auto`, selects
the kernel where the kernel can issue them (see the options below).
FLUX.3-klein-base on eight MI355X (`gfx950`), CFG parallel with `--ulysses_degree 4`,
latency against the default all-to-all, with host-issued sends
(`--ulysses_sdma_kernel_issue off`) and kernel-issued sends (`on`):

| Size | Host-issued | Host-issued, with `--ulysses_sdma_overlap_qkv` | Kernel-issued | Kernel-issued, with `--ulysses_sdma_overlap_qkv` |
| --- | --- | --- | --- | --- |
| 1024x1024 | +34% (+7% with `--ulysses_sdma_head_groups 1`) | +34% | -10% | -14% |
| 1536x1536 | -5% | -10% | -12% | -16% |
| 2048x2048 | -10% | -15% | -13% | -17% |
| 4096x4096 | -7% | -10% | -8% | -10% |

The other models ran on the same machine with `--ulysses_degree 8` and no CFG parallel.
MiniMax-H3 at 768x1344 was 7% faster, and 10% with `--ulysses_sdma_overlap_qkv`.
Z-Image at 1088x1920, FLUX.2-dev at 1024x1024, and Qwen-Image and Qwen-Image-Edit at
2048x2048 were 4% to 12% slower with host-issued sends. With kernel-issued sends,
FLUX.2-dev was 5% faster than the default all-to-all, Z-Image and Qwen-Image 1% to 2%
faster, and MiniMax-H3 as fast as with host-issued sends.
On `gfx950` the FLUX.3-klein-base image is not bit-identical to the default
all-to-all's (42 to 43 dB PSNR at 2048x2048) but repeats from run to run, with either
option.
On eight MI325X (`gfx942`), where FLUX.3-klein-base stores its linear weights
transposed, `--ulysses_sdma_overlap_qkv` took 2048x2048 another 4% below
`--ulysses_a2a sdma` alone, both with host-issued sends (46 dB PSNR from its image,
which repeats from run to run).
There, with `--ulysses_degree 8` and kernel-issued sends, FLUX.2-dev at
1024x1024 was 5% faster than the default all-to-all and Z-Image at 1088x1920 9% slower
(1% slower with `--ulysses_sdma_head_groups 1`); FLUX.3-klein-base and MiniMax-H3 were
as fast as with host-issued copies. The images repeat from run to run, and with one
head group they are bit-identical to the default all-to-all's.
With 3 K/V heads per rank the default is one head group: FLUX.1 at 2048x2048 is 3% to
7% faster than with two, but long sequences such as HunyuanVideo at 720x1280 with 129
frames (about 15k rows per rank on eight MI355X) are 1.8% slower, so pass
`--ulysses_sdma_head_groups 2` there.

```bash
xdit --model flux-3-image-klein-base --prompt "A lighthouse on a rocky coast" \
    --height 2048 --width 2048 \
    --use_cfg_parallel --ulysses_degree 4 --attention_backend aiter_bf16 \
    --ulysses_a2a sdma --ulysses_sdma_overlap_qkv --use_torch_compile
```

Use one node with peer-accessible GPUs. The transport builds with `hipcc` on first
use, or loads a prebuilt library from `XDIT_SDMA_LIB`. With `--ulysses_sdma_kernel_issue
auto` and more than one Ulysses rank, first use is at startup, where the runtime checks
the library. See the
[build script](https://github.com/xdit-project/xDiT/blob/main/xfuser/core/distributed/sdma/build.py).
`--attention_a2a` and SDMA are mutually exclusive.

| Option | Effect |
| --- | --- |
| `--ulysses_sdma_head_groups` | Splits each rank's heads into groups; default 2, or 1 with 3 K/V heads per rank. Exchanges overlap other groups' attention. |
| `--ulysses_sdma_overlap_qkv` | Overlaps projection with exchange. MiniMax-H3 and FLUX.3 project per group and retain a second Q/K/V weight copy; FLUX.3 also issues each block's feed-forward during the exchange: its first GEMM before the waits for the inputs, its second before the waits for the outputs. Wan sends Q/K before projecting V, without that copy, in one head group; on `gfx942` it keeps the base path, whose head groups overlap more. With CPU offload, only Wan's approach applies. |
| `--ulysses_sdma_kernel_issue` | Selects who issues the copies: a GPU kernel (`on`), the host (`off`), or the kernel where it can, else the host (`auto`, the default). The flag without a value means `on`. |

A kernel on the compute stream that issues the copies lets CUDA graphs replay the
exchange, and a send costs no host work. It needs a transport library built with the
KFD thunk. The library gets the thunk where the ROCm installation ships it as a static
library (`libhsakmt.a` with its headers), which the transport links to open copy-engine
queues of its own. Kernel-issued sends are validated on `gfx942` and `gfx950`; on other
architectures, `on` needs `XDIT_SDMA_ALLOW_UNTESTED=1`. `on` fails where the library
has no thunk or the architecture is not validated. `auto` selects kernel-issued sends
where every rank has a library with the thunk and a validated GPU. Elsewhere it selects
host-issued sends, and each rank logs a warning that gives the reason.
The transport issues the sends of one set of ranks in one way only. With
`--ulysses_a2a sdma` at `--ulysses_degree 2`, the pairs of neighboring ranks of the
sharded VAE decode's halo exchange (`--parallel_vae_impl sharded`) can match the
Ulysses groups. An SDMA halo then issues the sends of all its pairs the way the Ulysses
sends are issued, whichever SDMA transport `--parallel_vae_halo` selects, and warns
when that differs from the transport it names.

These options require `--ulysses_a2a sdma`, except `--ulysses_sdma_kernel_issue auto`
and `off`. Unsupported calls fall back to regular
collectives with a warning: Ring, FP8 communication with extra per-head inputs,
PipeFusion KV caching, head balancing, sparse kernels, attention masks, and certain
padded joint-text layouts. Qwen-Image-2.1 and Qwen-Image-2.1-Turbo do their own Ulysses
exchange, so all their calls use the default all-to-all; the runner warns at startup.
Under FP8 communication the SDMA copies move FP8 tensors once the scales are
calibrated. Where `--ulysses_sdma_overlap_qkv` projects Q/K/V one head group at a
time, that needs a kernel that quantizes each group as it packs it (FLUX.3 on
`gfx950` or `gfx942` with FlyDSL); without one, Q/K/V are projected whole and
quantized before the exchange. Wan's Q/K-first path quantizes Q/K in its packing
kernel (`gfx950` with FlyDSL); elsewhere it takes the base path.
With AITER's MXFP6 attention (`--attention_backend aiter_f6f6`), FLUX.3 converts each
head group to the attention's MXFP6 operands in the kernel that packs it, so about 0.9
bytes a value travel and not 2. K is converted as it is: the attention's own conversion
may take a mean of K across the whole sequence from it first, which no sender has.
This needs `--ulysses_sdma_overlap_qkv`, kernel-issued sends, `gfx950` and FlyDSL, and
at least 128 tokens per rank. A sequence that needs padding, and FP8 communication, send
the group as before.
While the host issues the SDMA sends (`--ulysses_sdma_kernel_issue off`, or `auto`
where a kernel cannot issue them), the copies run outside CUDA graphs, because
host-issued copies cannot replay. A runner that would compile the transformer with
CUDA graphs compiles it without them, except LTX-2, LTX-2.3 and LTX-2.5: these
compile the transformer's blocks with CUDA graphs and keep them, and the copies run
outside the graphs. Other components can retain their graphs.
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
with a warning. `--attention_a2a`, `--use_fp8_comms` and Attention2D are mutually exclusive
with it.
At startup every rank checks for ROCm on `gfx942` or `gfx950`, AITER's FlyDSL attention
all-to-all as of ROCm/aiter#7469, Ulysses groups within one host, and the same
`XDIT_FLYDSL_ULYSSES_MAX_SHAPES` on all ranks of a group; the run stops if any check fails.
The transport is benchmarked on PCIe only. On xGMI links it runs with a warning: the output
still matches the default path, but it may be slower there, so measure your workload.

The transport keeps receive buffers for up to four attention shapes per Ulysses group, each
with one input and one output exchange; `XDIT_FLYDSL_ULYSSES_MAX_SHAPES` changes that limit.
Further shapes, and shapes that AITER rejects, use regular collectives with a warning.
Any other failure to build an exchange, such as a rank running out of memory for its
receive buffers, stops the run. The exchanges are issued from the host, so each exchange
splits a CUDA graph.
MiniMax-H3 therefore compiles its transformer without CUDA graphs under this transport.
Other models that compile with CUDA graphs run the exchanges between graph partitions.
An exchange that runs during CUDA graph capture uses regular collectives and warns.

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

Auto selects a recipe from the attention backend:

| Backend | Profile |
| --- | --- |
| `aiter_fp8`, `aiter_fp8_sol` | `e4m3-e4m3` |
| `aiter_i8fp8`, `aiter_i8fp8_sol` | `int8-e4m3` |
| `aiter_mxfp8`, `aiter_mxfp8_sol` | `mxfp8-e4m3` |
| `aiter_f8f6`, `aiter_f8f6_sol` | `e4m3-mxfp6` |
| `aiter_f6f8`, `aiter_f6f8_sol` | `mxfp6-e4m3` |
| `aiter_mxfp6`, `aiter_f6f6`, `aiter_mxfp6_sol`, `aiter_f6f6_sol` | `mxfp6-mxfp6` |
| `aiter_f6f4`, `aiter_f6f4_sol` | `mxfp6-mxfp4` |
| `aiter_mxfp4`, `aiter_f4f4`, `aiter_mxfp4_sol` | `mxfp4-mxfp4` |

Sol-Attn's rows take the dense rows' profiles. The FP8, INT8 and MXFP8 rows
route and pool on the quantized codes (MXFP8's under their block scales), so the
operands the hop delivers serve them directly. The rows with an MXFP4 or MXFP6
operand route and pool on block means, which AITER's `mha_v4_sol_prequantized`
takes from the received codes rather than the BF16 input; with an AITER without
it, their steps keep the output hop alone. The means then carry the codes'
rounding: a few blocks near the routing threshold land differently, at the same
accuracy against dense attention. Over the hop, `--solattn_tilt_rank` is served
by the FP8, INT8 and MXFP8 rows only; with another row on any step, the runner
refuses it at startup.

An explicit profile requires a matching attention backend from this table.
For hybrid attention, set `--attention_a2a auto`. Every scheduled backend must
have an A2A recipe, unless the [output hop](#output-hop) is enabled: a backend
without a recipe then keeps the output hop alone for its steps. A BF16 endpoint
such as `aiter` has no recipe, so the ordinary BF16/FP8 hybrid example cannot
enable the input hop on its BF16 steps. These transport requirements are stricter
than selecting the attention kernel alone.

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
| TorchAO FP8 (`fp8`) | `e4m3_external_scale`: the device's native FP8 (E4M3FNUZ on `gfx942`) with one descale per destination rank, derived exactly as TorchAO's dynamic per-tensor activation quantization would. A projection with per-row scales applies that descale to every row |
| MXFP4 (`fp4`) | `mxfp4`: E2M1 with E8M0 per-1x32 scales in the A4W4 layout |
| MXFP6 (`fp6`) and A6W4 (`a6w4`) | `mxfp6`: packed values and scales in the A6W6/A6W4 layout |

The output hop requires a `--gemm_quantization` profile built from `fp8`, `fp4`,
`fp6`, or `a6w4`, including the `low=fp4` pairs and `--use_hybrid_gemm_schedule`.
The MX formats require `gfx950`. On `gfx942` the output hop serves `fp8`, and
needs an AITER that transports `e4m3_external_scale` there. Its FP8 projections
quantize their activations per row, except where FSDP2 wraps the TorchAO FP8
blocks and the loader keeps per-tensor scales. The output hop quantizes each
destination's activation with one scale either way, so it does not reproduce
per-row projections bit for bit. A projection that consumes BF16 is an error
rather than a silent fallback to the regular collective. Wan2.2 T2V and
Wan2.1/2.2 I2V support the output hop.

The output hop serves any attention backend, because it starts from the attention
output. Without the input hop, Q/K/V take the regular Ulysses exchange and the
attention backend runs as usual. In this Sol-Attn schedule every step takes both
hops, and the MXFP4 steps the output hop alone with an AITER that cannot serve
their input:

```bash
xdit --model Wan2.2-I2V --prompt "A cat on a surfboard" --ulysses_degree 8 \
    --use_hybrid_attn_schedule --hybrid_attn_low_precision_backend aiter_mxfp4_sol \
    --hybrid_attn_high_precision_backend aiter_i8fp8_sol --solattn_beta 0.5 \
    --attention_a2a auto --attention_a2a_output mori \
    --gemm_quantization low=fp4,high=fp6 --use_torch_compile
```

Under `--attention_a2a auto`, a step whose backend has an input recipe takes both
hops and a step whose backend has none takes the output hop alone.
`--attention_a2a none --attention_a2a_output mori` runs the output hop alone for
every step. Either way the batch size 1, Ulysses-only, intranode and
no-FP8-communication requirements above still apply.

## Pre-attention monokernel

On the [models that take it](models.md#communication-caching-and-adapters),
`--pre_attention_monokernel` runs each self-attention's input as one AITER kernel: the
fused Q/K/V projection, the Q/K RMSNorm, RoPE and Hadamard, the quantization into the
Attention A2A profile, and the input exchange. The attention that follows reads the
same packed buffers as with Attention A2A.

```bash
xdit --model Wan2.2-T2V --prompt "A motorcycle on a coastal highway" \
    --ulysses_degree 8 --attention_backend aiter_fp8 \
    --gemm_quantization fp6 --pre_attention_monokernel --use_torch_compile
```

`--pre_attention_monokernel` implies `--attention_a2a auto` unless a profile is given,
and has the same requirements. With `--attention_a2a_output mori`, the monokernel's
attention output takes the output hop.

The monokernel runs in every self-attention or the run stops: a configuration it
cannot serve is refused with the reason, and with Attention A2A as the alternative
where Attention A2A serves it. It needs:

- `--gemm_quantization fp6`, or `int8` where the [model](models.md#memory-and-precision)
  has INT8 GEMMs on ROCm, whose Q/K/V projections the runner fuses into one GEMM; other
  formats, `low=...,high=...` pairs included, are refused.
- a dense MHA v4 backend with an Attention A2A input recipe on every step, hybrid
  schedules included. Sol-Attn backends are refused: they run on Attention A2A's
  input hop.
- `--attention_a2a_hadamard auto` or `preprocess`; the monokernel applies the Q/K
  Hadamard in its GEMM epilogue. `auto` follows each profile's recipe, so `int8-e4m3`
  runs without the rotation; `preprocess` rotates Q and K on every profile,
  `int8-e4m3` included, as on the Attention A2A path.
- no `--enable_sequential_cpu_offload`, `--enable_model_cpu_offload`,
  `--enable_group_cpu_offload` or `--fully_shard_degree` above 1, which move the
  weights it reads.

The sequence is padded to a multiple of 128 tokens per rank, as the tiled MX profiles
need. Each sequence length opens a session of its own, so a run with `--use_spd` has one
per stage. Shapes or environments that AITER's monokernel refuses stop the run at the
first self-attention, with AITER's reason.

## Post-attention monokernel

With `--post_attention_monokernel`, on the
[models that take it](models.md#communication-caching-and-adapters), the rest of each
block also runs on AITER's A6W6 host GEMM:

- AITER's post-attention monokernel quantizes the attention output to MXFP6 once and
  sends each peer its rows on the SDMA engines. The output projection runs as one
  persistent GEMM that starts once every peer's rows have landed, with the bias and
  the gated residual in its epilogue, so the separate output all-to-all collective and
  the projection's own quantization are gone.
- Each LayerNorm and modulation writes the next GEMM's MXFP6 input directly: the
  pre-attention monokernel's, the cross-attention Q projection's and the FFN's.
- The cross-attention's Q and output projections and the FFN's two projections run
  on the same GEMM, with their biases, the GELU and the residuals in the epilogues.

```bash
xdit --model Wan2.2-T2V --prompt "A motorcycle on a coastal highway" \
    --ulysses_degree 8 --attention_backend aiter_fp8 --gemm_quantization fp6 \
    --pre_attention_monokernel --post_attention_monokernel --use_torch_compile
```

It requires `--pre_attention_monokernel` and `--gemm_quantization fp6`. It does not
combine with `--attention_a2a_output mori`, whose output exchange it replaces, or with
`--enable_sequential_cpu_offload`. The sequence is padded to a multiple of 256 tokens
per rank, the GEMM's row blocks. With `--use_torch_compile`, the transformers compile
block by block. `--text_kv_cache`, on the models that take it, also keeps each block's
cross-attention K and V of the text across the denoising steps of a generation.

See the [CLI reference](cli.md#attention-backends-and-communication) for syntax,
[FP8 communication implementation](https://github.com/xdit-project/xDiT/blob/main/xfuser/core/distributed/fp8_comms.py),
and [A2A validation](https://github.com/xdit-project/xDiT/blob/main/xfuser/core/distributed/attention_a2a.py)
for current contracts.
