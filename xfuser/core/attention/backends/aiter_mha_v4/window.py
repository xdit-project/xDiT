"""MHA v4 launches that attend within an ``AttentionWindow``, through AITER's block-sparse rows.

The window changes at every denoising step and compiled blocks must not specialise on it, so its
width travels as a tensor and an opaque op reads it when it runs.
"""

import functools
from typing import List, Optional

import torch
from aiter.ops.mha_v4 import AttentionFormat, AttentionScaleMode, mha_v4, mha_v4_packed, native_fp8_format
from torch.library import custom_op, register_fake

# Above this share of selected tiles the dense kernel is faster.
_MAX_SELECTED = 0.6


@functools.lru_cache(maxsize=None)
def window_tile(fmt: str) -> Optional[tuple[int, int]]:
    """The (query, key) tile that serves a window in ``fmt`` here, or None: the sparse row's default,
    or another that takes any key length, since a prompt before the image fills no whole tile."""
    # Not hoisted: the kernel module imports this one.
    from .kernel import SPARSE_GEOMETRY

    geometries = SPARSE_GEOMETRY[fmt]
    ragged = [geometry.block_tile for geometry in geometries.values() if geometry.ragged_kv]
    default = geometries.get(None)
    return default.block_tile if default is not None and default.block_tile in ragged else next(iter(ragged), None)


def tile_mask(queries: int, keys: int, tile: tuple[int, int], text: int, half: int, device=None) -> torch.Tensor:
    """(query tiles, key tiles) selection: every tile with a pair of tokens at most ``half`` apart,
    or with one of the first ``text`` tokens."""
    # Query rows past the keys are padding; they take the last key's window.
    q0 = torch.arange(0, queries, tile[0], device=device).clamp(max=keys - 1)[:, None]
    k0 = torch.arange(0, keys, tile[1], device=device)[None]
    near = (k0 + tile[1] > q0 - half) & (k0 < q0 + tile[0] + half)
    return near | (q0 < text) | (k0 < text)


@functools.lru_cache(maxsize=256)
def _selected(queries: int, keys: int, tile: tuple[int, int], text: int, half: int) -> int:
    """How many tiles the window selects, or 0 when the dense kernel serves it faster."""
    mask = tile_mask(queries, keys, tile, text, half)
    selected = int(mask.sum())
    return selected if selected <= _MAX_SELECTED * mask.numel() else 0


# The blocks of a step share an entry, and so do the images of a run: a step has one window for the
# image blocks and one for the joint blocks, each at up to two head counts (the SDMA head groups).
@functools.lru_cache(maxsize=256)
def _mask(device, batch: int, heads: int, *window) -> torch.Tensor:
    return tile_mask(*window, device=device).expand(batch, heads, -1, -1).contiguous()


@functools.lru_cache(maxsize=256)
def _lut(device, batch: int, heads: int, *window) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from aiter.ops.triton.attention.utils import block_attn_mask_to_ragged_lut

    mask = tile_mask(*window, device=device).expand(batch, heads, -1, -1).contiguous()
    indices, start, count = block_attn_mask_to_ragged_lut(mask, num_heads=heads, return_none_if_dense=False)
    # AITER allocates room for every tile.
    return indices[: batch * heads * _selected(*window)].clone(), start, count


@custom_op("xfuser::mha_v4_window", mutates_args=())
def mha_v4_window(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    descales: List[torch.Tensor],
    half: torch.Tensor,
    text: int,
    fmt: str,
) -> torch.Tensor:
    """BSHD attention within the window. ``descales`` come with pre-quantized FP8 operands."""
    from .kernel import kv_splits_kwargs

    if half.device.type != "cpu":
        raise ValueError(f"AttentionWindow.half must stay on CPU to avoid GPU sync, got {half.device}")
    tile = window_tile(fmt)
    window = (query.shape[1], key.shape[1], tile, text, int(half))
    sparse = _selected(*window) > 0
    where = (query.device, query.shape[0], query.shape[2])
    number = AttentionFormat.BF16 if fmt == "BF16" else native_fp8_format()
    if not descales and not (sparse and fmt == "BF16"):
        # Raw FP8 (AITER_FP8 without --use_fp8_comms): AITER rotates and quantizes inside mha_v4,
        # which takes only block_mask and rebuilds the ragged LUT per call; BF16 and pre-quantized
        # FP8 below reuse cached ragged LUTs via mha_v4_packed.
        options = {"block_mask": _mask(*where, *window), "block_tile": tile} if sparse else kv_splits_kwargs()
        return mha_v4(query, key, value, number, number, number, **options)
    scale = AttentionScaleMode.F32_PER_TENSOR if descales else AttentionScaleMode.NONE
    options = {}
    if sparse:
        options = dict(zip(("kv_block_indices", "lut_start", "lut_count"), _lut(*where, *window)))
        options["block_tile"] = tile
    return mha_v4_packed(
        query, key, value, *(descales or (query, key, value)), number, number, number, scale, scale, scale, **options
    )


@register_fake("xfuser::mha_v4_window")
def _mha_v4_window_fake(query, key, value, descales, half, text, fmt):
    return query.new_empty(query.shape, dtype=torch.bfloat16)
