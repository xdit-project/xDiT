"""A centred attention window over a row-major square image, set per denoising step.

The window changes every step and compiled blocks must not specialise on it, so traced code only asks
whether the call is windowed and hands it to an opaque op, which reads the step's window when it runs.
CUDA graphs would replay the recorded step's window: the runner compiles without them.
"""

import contextlib
from typing import List, Optional

import torch
from torch.library import custom_op, register_fake

# (query, KV) tiles of the sparse rows, by format.
_TILES = {"bf16": (256, 64), "fp8": (256, 128)}
# Above this share of selected tiles the dense kernel is faster.
_MAX_SELECTED = 0.6


class AttentionWindow:
    """The current step's window: ``rows`` image rows on a grid of ``side`` x ``side`` tokens."""

    def __init__(self):
        self.side = 0
        self.rows = 0
        self._masks: dict = {}

    def set(self, side: int, rows: float) -> None:
        if side != self.side:
            self._masks.clear()
        self.side, self.rows = side, min(side, round(rows))

    def covers(self, keys: int) -> bool:
        """Whether ``keys`` holds the image, after the prompt if any; prompt-only calls stay dense."""
        return self.side > 0 and keys >= self.side**2

    def block_mask(self, queries: int, keys: int, tile: tuple[int, int], device) -> Optional[torch.Tensor]:
        """(query tiles, KV tiles) selection, or None when the dense kernel serves the call faster.

        Prompt tokens attend everywhere and every token attends to them.
        """
        key = (queries, keys, tile, self.rows)
        if key not in self._masks:
            text, half = keys - self.side**2, self.rows * self.side // 2
            q0 = torch.arange(0, queries, tile[0])[:, None]
            k0 = torch.arange(0, keys, tile[1])[None]
            mask = (k0 + tile[1] > q0 - half) & (k0 < q0 + tile[0] + half)
            mask |= (q0 < text) | (k0 < text)
            dense = self.rows >= self.side or mask.float().mean().item() > _MAX_SELECTED
            self._masks[key] = None if dense else mask.to(device)
        return self._masks[key]


_active: Optional[AttentionWindow] = None


@contextlib.contextmanager
def attention_window():
    """Serve the block's windowed attention calls from the yielded :class:`AttentionWindow`."""
    global _active
    if _active is not None:
        raise RuntimeError("an attention window is already active")
    _active = AttentionWindow()
    try:
        yield _active
    finally:
        _active = None


def is_windowed(key: torch.Tensor) -> bool:
    """Whether the active window covers a call with BSHD ``key``."""
    return _active is not None and _active.covers(key.shape[1])


@custom_op("xfuser::mha_v4_window", mutates_args=())
def mha_v4_window(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, descales: List[torch.Tensor], fmt: str
) -> torch.Tensor:
    """MHA v4 over BSHD operands under the active window. ``descales`` come with pre-quantized FP8 operands."""
    from aiter.ops import mha_v4 as v4

    tile = _TILES[fmt]
    mask = _active.block_mask(query.shape[1], key.shape[1], tile, query.device)
    if mask is not None:
        mask = mask.expand(query.shape[0], query.shape[2], -1, -1).contiguous()
    if not descales:
        number = v4.AttentionFormat.BF16 if fmt == "bf16" else v4.native_fp8_format()
        options = {"kv_splits": "auto"} if mask is None else {"block_mask": mask, "block_tile": tile}
        return v4.mha_v4(query, key, value, number, number, number, **options)
    options = {}
    if mask is not None:
        from aiter.ops.triton.attention.utils import block_attn_mask_to_ragged_lut

        lut = block_attn_mask_to_ragged_lut(mask, num_heads=query.shape[2], return_none_if_dense=False)
        options = dict(zip(("kv_block_indices", "lut_start", "lut_count"), lut), block_tile=tile)
    number, per_tensor = v4.native_fp8_format(), v4.AttentionScaleMode.F32_PER_TENSOR
    softmax_scale = query.shape[-1] ** -0.5
    return v4.mha_v4_packed(
        query, key, value, *descales, *[number] * 3, *[per_tensor] * 3, softmax_scale=softmax_scale, **options
    )


@register_fake("xfuser::mha_v4_window")
def _mha_v4_window_fake(query, key, value, descales, fmt):
    return query.new_empty(query.shape, dtype=torch.bfloat16)
