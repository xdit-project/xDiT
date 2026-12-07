"""Dense cuDNN attention over independent packed samples in the MAGI-2 Preview model."""

import torch

from xfuser.core.distributed import get_ulysses_parallel_rank, get_ulysses_parallel_world_size
from xfuser.model_executor.layers import usp
from xfuser.model_executor.layers.ulysses_layout import from_send_layout


def cudnn_attention(query, key, value):
    result, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(query, key, value, None, True)
    if lse.ndim == 4:
        lse = lse.squeeze(-1)
    return result, lse[..., : query.size(2)]


def _exchange_inputs(query, key, value, world):
    if world == 1:
        return tuple(t.transpose(1, 2).to(dtype=torch.bfloat16).contiguous() for t in (query, key, value))
    # Pack MAGI's fp32 RoPE Q/K and bf16 V into the same destination-major send buffer.
    shards = [t.squeeze(0).unflatten(1, (world, -1)).transpose(0, 1) for t in (query, key, value)]
    _, local_len, heads, dim = shards[0].shape
    send = torch.empty((world, local_len, 3, heads, dim), device=query.device, dtype=torch.bfloat16)
    torch.stack(shards, dim=2, out=send)
    recv = usp._sdpa_all_to_all_single(send)
    # One reorder produces all three head-major buffers. Dense cuDNN can use
    # contiguous slices on the sequence axis with the original head stride.
    qkv = recv.permute(2, 3, 0, 1, 4).contiguous().flatten(2, 3)
    return tuple(t.unsqueeze(0) for t in qkv.unbind(0))


def segmented_cudnn_r1(query, key, value, offsets, sinks):
    world = get_ulysses_parallel_world_size()
    # One read of the small offsets tensor for this call. The upstream data
    # proxy rebuilds it for CFG and I2V. Allocator addresses can be reused.
    positions = offsets.tolist()
    q, k, v = _exchange_inputs(query, key, value, world)
    if positions[0] != 0 or positions[-1] != q.size(2):
        raise ValueError("MAGI-2 packed offsets must cover the sequence")
    local_sink = None
    if sinks is not None and sinks.numel():
        selected = sinks.chunk(world, dim=-1)[get_ulysses_parallel_rank()].float()
        local_sink = (selected if selected.size(0) == 1 else selected.logsumexp(0)).reshape(1, -1, 1)

    # Write token-major slices directly to the send buffer for the return exchange.
    out = q.new_empty((q.size(2), q.size(1), q.size(3)))
    for lo, hi in zip(positions, positions[1:]):
        if lo == hi:
            continue
        if hi < lo:
            raise ValueError("MAGI-2 packed offsets must be nondecreasing")
        block, lse = cudnn_attention(q[:, :, lo:hi], k[:, :, lo:hi], v[:, :, lo:hi])
        if local_sink is not None:
            block.mul_(torch.sigmoid(lse - local_sink).unsqueeze(-1))
        out[lo:hi].copy_(block[0].transpose(0, 1))
    if world == 1:
        return out
    parts = out.view(world, -1, *out.shape[1:])
    recv = usp._sdpa_all_to_all_single(parts)
    return from_send_layout(recv).view(-1, world * out.size(1), out.size(2))
