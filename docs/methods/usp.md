# Unified sequence parallelism (USP)

Use Ulysses, Ring, or both. Their product is the sequence-parallel degree:
`ulysses_degree × ring_degree`. Set an unused degree to 1.

[![Ulysses exchanges token shards for head shards, then restores token order](../assets/usp.svg)](../assets/usp.svg)

| Option | Communication and constraints |
| --- | --- |
| `--ulysses_degree` | All-to-all exchanges redistribute attention tokens and heads. The degree must divide query and KV head counts unless the model supports head padding. |
| `--ring_degree` | Ring ranks exchange KV blocks while accumulating attention. Availability depends on the model and selected attention backend. |
| `--attention_backend` | Select the attention kernel. Model capabilities, device architecture, head shape, and installed packages restrict the choices. |
| `--use_fp8_comms` | Quantize supported Ulysses exchanges; it does not quantize model weights or every collective. Requires a supported model/backend combination and can change output. |

With both methods, the sequence-parallel degree can exceed the head count, provided
the Ulysses degree remains valid. Attention size and interconnect determine whether
communication costs outweigh the saved compute time. More ranks do not guarantee
lower latency.

Sequence parallelism divides attention work. For weight memory limits, combine it
with supported [FSDP or PipeFusion](hybrid.md) layouts.

```bash
xdit --model FLUX.1-dev \
    --prompt "A cat running in a garden" \
    --ulysses_degree 2 --ring_degree 2
```

Before running this four-rank example, check that your attention backend supports Ring. xDiT's `USP` implementation integrates attention backends,
Ulysses exchanges, Ring communication, and the patch-aware KV cache needed by
[PipeFusion](pipefusion.md). Causal attention and joint text/image
layouts depend on the model.
For supported FP8 exchanges, see [communication options](../runner/communication.md).
See the [runner launch guide](../runner/launching.md)
and [CLI reference](../runner/cli.md) for current flags and backend choices.

The current implementation is [in-tree USP](https://github.com/xdit-project/xDiT/blob/main/xfuser/model_executor/layers/usp.py).
For the method, see the [USP paper](https://arxiv.org/abs/2405.07719).

## Combine Ulysses with Attention2D

Attention2D distributes dense attention over a grid of query and key/value
sequence partitions. Use `--attn2d_row_degree` and `--attn2d_col_degree` to
set the grid dimensions. The sequence-parallel degree is
`ulysses_degree × attn2d_row_degree × attn2d_col_degree`.
Set `--ring_degree 1` with this grid.

The rank order is `[row, column, Ulysses]`. Ulysses first exchanges sequence
shards for head shards. Attention2D gathers queries within each row and gathers
key/value tensors within each column. A stable softmax-statistics reduction
combines the partial attention outputs and restores each rank's query shard.
The Ulysses output exchange restores the original head layout.

Only the Ulysses degree must divide the attention head counts. The Attention2D
grid dimensions partition sequences. They can scale beyond that head-count
limit. Padding consumes memory and computation, and the collective costs depend
on the interconnect and sequence length.

The initial model integrations cover Wan text-to-video, including
`Wan2.1-T2V-1.3B` and `Wan2.2-TI2V`. Use an inference-only dense backend that
returns softmax log-sum-exp, such as `SDPA_FLASH`, `SDPA_EFFICIENT`, or `CUDNN`.
This path requires noncausal attention and zero attention dropout. Packed
attention, attention masks, FP8 communication, SDMA, Attention A2A transport,
sparse attention, and pipeline KV caches require separate integration.

For four ranks, run pure Attention2D on a 2 × 2 grid:

```bash
xdit --model Wan2.1-T2V-1.3B --attention_backend CUDNN \
    --ulysses_degree 1 --attn2d_row_degree 2 --attn2d_col_degree 2 \
    --prompt "A red fox walks through a snowy forest"
```

For eight ranks, combine Ulysses degree 2 with the same 2 × 2 grid:

```bash
xdit --model Wan2.2-TI2V --task t2v --attention_backend CUDNN \
    --ulysses_degree 2 --attn2d_row_degree 2 --attn2d_col_degree 2 \
    --prompt "A red fox walks through a snowy forest"
```

### Fused key/value gather on ROCm

On gfx942 and gfx950 with an AITER build that provides `FusedGatherAttention`, Attention2D
runs the grid inside the attention kernel instead of the generic gathers and
merge. Each rank puts its key/value chunk to the peers of its key/value group
on SDMA copy engines while MHA v4 attends the chunks that have already arrived.
Query groups exchange query chunks and merge the partial outputs by their
log-sum-exp. The kernel lays out its own grid over the ranks of each Ulysses
index: its key/value groups are `--attn2d_row_degree` consecutive ranks, which
must be on one host, and its query groups have `--attn2d_col_degree` ranks.

The attention backend selects the precision. `AITER_BF16` runs BF16.
`AITER_FP8`, `AITER_I8FP8`, the MX formats, and the mixed formats such as
`AITER_F6F4` quantize Q, K, and V per call with scales agreed across the grid,
and move them quantized. The MX and mixed formats need gfx950; on gfx942 the
path runs `AITER_BF16`, `AITER_FP8`, `AITER_BF16FP8`, and `AITER_I8FP8`, with
FP8 E4M3 FNUZ. `AITER_FP8` returns no log-sum-exp, so it runs with
Attention2D only on this path. Calls with joint tensors, masks, packed keys, other
head dimensions than 128, or grouped key/value heads take the generic path.
Set `MORI_ENABLE_SDMA=1` and `HSA_ENABLE_IPC_MODE_LEGACY=1`. To enable expandable
segments, set them in `PYTORCH_HIP_ALLOC_CONF`: AITER turns them off around the
buffers it shares between ranks, and it reads that variable and
`PYTORCH_CUDA_ALLOC_CONF` but not `PYTORCH_ALLOC_CONF`. With
`XDIT_ATTENTION2D_CHECK=1`, a peer chunk that misses the arrival timeout raises
an error, at the cost of a host synchronization per call. Besides Wan
text-to-video, this path covers Wan image-to-video and MiniMax-H3.

```bash
MORI_ENABLE_SDMA=1 HSA_ENABLE_IPC_MODE_LEGACY=1 \
xdit --model Wan2.2-I2V --attention_backend AITER_MXFP4 \
    --attn2d_row_degree 8 --attn2d_col_degree 1 \
    --prompt "A red fox walks through a snowy forest"
```

### Compare generated videos and request latency

Install FFmpeg and FFprobe. Use a complete Hugging Face checkpoint cache with
`refs/main` pointing to the revision under test. Set `HF_HUB_CACHE` to that cache.
Keep the model revision, backend, prompt, seed, precision, resolution, frame
count, guidance, and scheduler settings equal between configurations.

The E2E helper runs the ordinary model runner, checks every encoded video's
dimensions and frame count, and decodes the complete MP4. It saves pre-encoding
RGB frames from the first timed request. The following command uses a one-step
warmup and three full 50-step requests for Wan2.1 T2V 1.3B:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
PYTHONPATH=. python -m torch.distributed.run --standalone --nproc-per-node=4 \
    tests/e2e/run_attention2d_requests.py --model wan21 \
    --checkpoint-revision 0fad780a534b6463e45facd96134c9f345acfa5b \
    --ulysses 1 --rows 2 --columns 2 --backend CUDNN \
    --warmup-steps 1 --steps 50 --repeat 3 --save-latents \
    --output results/wan21-2d
```

Use `--ulysses 4 --rows 1 --columns 1` and another output directory for the
four-rank USP reference. For eight ranks, compare U4/R2 for Wan2.1 or U8/R1 for
Wan2.2 against `--ulysses 2 --ring 1 --rows 2 --columns 2`. Also compare U2/R4
to hold the Ulysses degree constant. Wan2.2 uses `--model wan22` and checkpoint
revision `b8fff7315c768468a5333511427288870b2e9635`. The helper selects its
text-to-video task. Each model uses xDiT's resolution and frame-count presets.

Request latency includes generation and the normal MP4 writer after engine
initialization. Media checks, raw-frame exports, and optional VAE-input exports
occur after timing. CUDA-event observers measure transformer and VAE decode
intervals on every configuration. Their intervals include observer overhead.
Run configurations sequentially on the same devices without competing work.

Compare the first timed outputs on CPU:

```bash
CUDA_VISIBLE_DEVICES="" python tests/e2e/compare_attention2d_outputs.py \
    results/wan21-usp/run1 results/wan21-2d/run1 results/wan21-comparison
```

This writes raw-frame MAE, PSNR, cosine similarity, optional VAE-input latent
differences, and a contact sheet. Inspect motion and continuity in the videos
as well. Small tensor correctness tests and full-video quality comparisons
measure different properties. Floating-point reduction order can change the
generated frames without a bitwise match.

The algorithm follows the query and key/value decomposition in
[Attention2D](https://arxiv.org/abs/2503.15758). NVIDIA describes the
Ulysses composition in its
[TensorRT-LLM video generation scaling article](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog25_Scaling_Video_Generation_Across_NVL72_Rack_with_TensorRT-LLM.md).
