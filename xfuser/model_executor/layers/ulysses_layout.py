"""Token-major send buffers of the Ulysses all-to-all, as ``USP_bshd`` exchanges them.

A rank holds ``[B, S/P, H, D]``: its ``S/P`` tokens of ``B`` batch entries, all ``H`` heads. The send buffer is
``[P, S/P, B * H'/P, D]``: chunk ``p`` holds those tokens for the heads rank ``p`` owns, with the batch folded
into the head axis and ``H'`` being ``H`` rounded up to a multiple of ``P`` with zero heads. Attention treats
heads and batch entries alike, as independent, so after the exchange a rank reads the chunks it received as
one ``[1, S, B * H'/P, D]`` tensor in place, and its output is already the next send buffer.
"""

from typing import Optional

import torch


def to_send_layout(x: torch.Tensor, world: int) -> torch.Tensor:
    """``[B, S/P, H, D]`` -> ``[P, S/P, B * H'/P, D]``, contiguous."""
    batch, local_len, heads, head_dim = x.shape
    local_heads = -(-heads // world)
    pad_heads = world * local_heads - heads
    if pad_heads:
        x = torch.cat([x, x.new_zeros(batch, local_len, pad_heads, head_dim)], dim=2)
    x = x.reshape(batch, local_len, world, local_heads, head_dim).permute(2, 1, 0, 3, 4)
    return x.contiguous().view(world, local_len, batch * local_heads, head_dim)


def from_send_layout(x: torch.Tensor, batch: int = 1, heads: Optional[int] = None) -> torch.Tensor:
    """``[P, S/P, B * H'/P, D]`` as the output exchange delivers it -> ``[B, S/P, H * D]``.

    Chunk ``p`` now holds this rank's tokens for the heads rank ``p`` computed. ``heads`` drops the heads
    past ``H`` that the send layout added.
    """
    world, local_len, folded_heads, head_dim = x.shape
    local_heads = folded_heads // batch
    x = x.reshape(world, local_len, batch, local_heads, head_dim).permute(2, 1, 0, 3, 4)
    x = x.reshape(batch, local_len, world * local_heads, head_dim)
    if heads is not None and heads < world * local_heads:
        x = x[:, :, :heads]
    return x.flatten(2)
