"""USP for the packed, noncausal self-attention in MAGI-2 Preview."""

import torch

from xfuser.core.distributed import (
    get_ring_parallel_rank,
    get_ring_parallel_world_size,
    get_ulysses_parallel_rank,
    get_ulysses_parallel_world_size,
)
from xfuser.model_executor.layers import usp
from xfuser.model_executor.layers.magi2_cudnn import cudnn_attention


def _local_attention(query, key, value):
    # Both operators return softmax log-sum-exp. It is required for the
    # learned denominator-only sinks and for the merge of ring partitions.
    if query.device.type == "cpu":
        return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(query, key, value)
    out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(query, key, value)
    return out, lse[..., : query.size(2)]


def _packed_flash_attention(query, key, value, offsets, log_sink):
    # PyTorch's varlen flash forward consumes [tokens, heads, dim] and
    # returns one [heads, tokens] LSE spanning every packed example.
    q, k, v = (t.squeeze(0).transpose(0, 1) for t in (query, key, value))
    # The full pack length is a conservative scheduling bound. Reading a
    # per-prompt maximum from CUDA would synchronize every transformer layer.
    max_tokens = q.size(0)
    out, lse, *_ = torch.ops.aten._flash_attention_forward(
        q, k, v, offsets, offsets, max_tokens, max_tokens, 0.0, False, False
    )
    if log_sink is not None:
        factor = torch.sigmoid(lse - log_sink.view(-1, 1))
        out.mul_(factor.transpose(0, 1).unsqueeze(-1))
    return out.transpose(0, 1).unsqueeze(0)


def packed_attention_with_sinks(query, key, value, offsets, sinks, *, use_cudnn=False):
    """Attend within each packed example and return the local sequence shard.

    Inputs and output have shape [1, heads, local_tokens, head_dim]. Each rank
    owns an equal contiguous sequence shard. Offsets refer to the global pack
    and include the separate padding example inserted by MAGI-2's data proxy.
    Sinks are replicated [sink_tokens, heads] logit parameters.
    """
    ring_size = get_ring_parallel_world_size()
    ring_rank = get_ring_parallel_rank()
    ulysses_size = get_ulysses_parallel_world_size()
    query, key, value = usp._combined_qkv_all_to_all(query, key, value)
    shard_len = query.size(2)
    log_sink = None
    if sinks is not None and sinks.numel():
        local_sinks = sinks.chunk(ulysses_size, dim=-1)[get_ulysses_parallel_rank()]
        log_sink = (local_sinks.float() if local_sinks.size(0) == 1 else local_sinks.float().logsumexp(dim=0)).view(
            1, -1, 1
        )
    if (
        not use_cudnn
        and ring_size == 1
        and query.is_cuda
        and not torch.version.hip
        and isinstance(offsets, torch.Tensor)
    ):
        output = _packed_flash_attention(query, key, value, offsets, log_sink)
        return usp._ft_c_output_all_to_all(output)

    if isinstance(offsets, torch.Tensor):
        offsets = offsets.tolist()
    if offsets[0] != 0 or offsets[-1] != shard_len * ring_size:
        raise ValueError("MAGI-2 packed offsets must cover the full sequence-parallel input")

    # The Ulysses exchange partitions heads and restores sequence order within
    # a ring shard. Each query attends only to keys in the same packed sample.
    def spans(rank):
        base = rank * shard_len
        return [(max(0, lo - base), min(shard_len, hi - base)) for lo, hi in zip(offsets, offsets[1:])]

    local_attention = cudnn_attention if use_cudnn else _local_attention
    q_spans = spans(ring_rank)
    step = 0

    def attend_shard(q, k, v, **kwargs):
        nonlocal step
        source_rank = (ring_rank - step) % ring_size
        out = torch.zeros_like(q)
        lse = torch.full(q.shape[:-1], -torch.inf, device=q.device, dtype=torch.float32)
        for (q0, q1), (k0, k1) in zip(q_spans, spans(source_rank)):
            if q0 < q1 and k0 < k1:
                block_out, block_lse = local_attention(q[:, :, q0:q1], k[:, :, k0:k1], v[:, :, k0:k1])
                out[:, :, q0:q1] = block_out
                lse[:, :, q0:q1] = block_lse
        # Count the sink mass once per query, regardless of the ring degree.
        # In self-attention the first (local) block has at least its own key
        # for every row, including rows in the separate padding example.
        if step == 0 and log_sink is not None:
            out = (out.float() * torch.sigmoid(lse - log_sink).unsqueeze(-1)).to(q.dtype)
            lse = torch.logaddexp(lse, log_sink)
        step += 1
        return out, lse

    if ring_size > 1:
        output = usp.ring_attn(attend_shard, query, key, value)
    else:
        output, _ = attend_shard(query, key, value)
    return usp._ft_c_output_all_to_all(output)
