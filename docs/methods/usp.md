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
xdit --model Wan2.2-TI2V --attention_backend CUDNN \
    --ulysses_degree 2 --attn2d_row_degree 2 --attn2d_col_degree 2 \
    --prompt "A red fox walks through a snowy forest"
```

The algorithm follows the query and key/value decomposition in
[Attention2D](https://arxiv.org/abs/2503.15758). NVIDIA describes the
Ulysses composition in its
[TensorRT-LLM video generation scaling article](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog25_Scaling_Video_Generation_Across_NVL72_Rack_with_TensorRT-LLM.md).
