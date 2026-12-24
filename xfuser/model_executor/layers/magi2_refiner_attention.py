"""PyTorch FlexAttention block mask for the released MAGI-2 Refiner windows."""

from functools import lru_cache
from inspect import signature

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from xfuser.model_executor.layers import usp


BLOCK_SIZE = 128
_CAN_SKIP_Q_BLOCKS = "compute_q_blocks" in signature(BlockMask.from_kv_blocks).parameters
_compiled_attention = torch.compile(flex_attention, dynamic=False)


def _axis(ranges, tokens):
    edges = np.unique(np.concatenate([ranges.reshape(-1), [0, tokens]]))
    if edges[0] != 0 or edges[-1] != tokens:
        raise ValueError("Window range exceeds sequence length")
    interval_ids = np.searchsorted(edges, ranges)
    token_to_interval = np.repeat(np.arange(len(edges) - 1, dtype=np.int32), np.diff(edges))
    tile_start = token_to_interval[::BLOCK_SIZE]
    tile_end = (
        token_to_interval[np.minimum(np.arange(BLOCK_SIZE - 1, tokens + BLOCK_SIZE - 1, BLOCK_SIZE), tokens - 1)] + 1
    )
    return interval_ids, token_to_interval, tile_start, tile_end


def _block_list(tile_mask, device, width):
    counts = tile_mask.sum(axis=1).astype(np.int32)
    ids = np.broadcast_to(np.arange(tile_mask.shape[1], dtype=np.int32), tile_mask.shape)
    rows = np.sort(np.where(tile_mask, ids, tile_mask.shape[1]), axis=1)[:, :width].copy()
    rows[rows == tile_mask.shape[1]] = 0
    return torch.from_numpy(counts).to(device)[None, None], torch.from_numpy(rows).to(device)[None, None]


@lru_cache(maxsize=4)
def _block_mask(q_ranges, k_ranges, q_tokens, k_tokens):
    qs, q_ids, q_lo, q_hi = _axis(q_ranges.detach().cpu().numpy(), q_tokens)
    ks, k_ids, k_lo, k_hi = _axis(k_ranges.detach().cpu().numpy(), k_tokens)
    # Accumulate each rectangle on the compressed axes. Per-token segment IDs
    # preserve the upstream partial spatial/temporal blocks and audio/text tail.
    q_segments = int(q_ids[-1]) + 1
    k_segments = int(k_ids[-1]) + 1
    delta = np.zeros((q_segments + 1, k_segments + 1), dtype=np.int32)
    for qi, ki, value in ((0, 0, 1), (1, 1, 1), (0, 1, -1), (1, 0, -1)):
        np.add.at(delta, (qs[:, qi], ks[:, ki]), value)
    active = delta[:-1, :-1].cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32) > 0
    # Integral sums classify each physical tile against all logical intervals
    # intersecting it. Only a mixed tile needs the token-level mask in Triton.
    integral = np.zeros((q_segments + 1, k_segments + 1), dtype=np.int32)
    integral[1:, 1:] = active.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    n_true = (
        integral[q_hi[:, None], k_hi]
        - integral[q_hi[:, None], k_lo]
        - integral[q_lo[:, None], k_hi]
        + integral[q_lo[:, None], k_lo]
    )
    full = n_true == (q_hi - q_lo)[:, None] * (k_hi - k_lo)
    partial = (n_true > 0) & ~full
    # Both lists use the same row stride. Older PyTorch also uses this width
    # as the number of key tiles when transposing the lists to build Q blocks.
    width = max(1, int(partial.sum(1).max()), int(full.sum(1).max())) if _CAN_SKIP_Q_BLOCKS else full.shape[1]
    device = q_ranges.device
    q_ids = torch.from_numpy(q_ids).to(device)
    k_ids = torch.from_numpy(k_ids).to(device)
    active = torch.from_numpy(active).to(device)

    def mask_mod(b, h, q_index, k_index):
        return active[q_ids[q_index.clamp(max=q_tokens - 1)], k_ids[k_index.clamp(max=k_tokens - 1)]]

    return BlockMask.from_kv_blocks(
        *_block_list(partial, device, width),
        *_block_list(full, device, width),
        BLOCK_SIZE=BLOCK_SIZE,
        mask_mod=mask_mod,
        seq_lengths=(q_tokens, k_tokens),
        **({"compute_q_blocks": False} if _CAN_SKIP_Q_BLOCKS else {}),
    )


def window_attention(query, key, value, q_ranges, k_ranges):
    """Apply the released union of noncausal query/key rectangles to compact GQA heads."""
    mask = _block_mask(q_ranges, k_ranges, query.shape[2], key.shape[2])
    return _compiled_attention(query, key, value, block_mask=mask, enable_gqa=True)


def _remove_padding(tensor, splits, width):
    return torch.cat([chunk[:, :, :length] for chunk, length in zip(tensor.split(width, dim=2), splits)], dim=2)


def _restore_padding(tensor, splits, width):
    return torch.cat([F.pad(chunk, (0, 0, 0, width - chunk.shape[2])) for chunk in tensor.split(splits, dim=2)], dim=2)


def refiner_ulysses_attention(q, k, v, q_ranges, k_ranges, splits):
    local_length = q.shape[1]
    width = max(splits)
    uneven = min(splits) != width

    def pack(tensor):
        tensor = tensor.transpose(1, 2).to(torch.bfloat16)
        return F.pad(tensor, (0, 0, 0, width - local_length)) if local_length < width else tensor

    q, k, v = usp._combined_gqa_qkv_all_to_all(pack(q), pack(k), pack(v))
    # The original range coordinates exclude the alignment slots that we inserted
    # for the collective. Unpack before attention, then restore for the inverse exchange.
    if uneven:
        q, k, v = (_remove_padding(tensor, splits, width) for tensor in (q, k, v))
    out = window_attention(q, k, v, q_ranges, k_ranges)
    if uneven:
        out = _restore_padding(out, splits, width)
    out = usp._ft_c_output_all_to_all(out)[:, :, :local_length]
    return out.squeeze(0).transpose(0, 1).contiguous()
