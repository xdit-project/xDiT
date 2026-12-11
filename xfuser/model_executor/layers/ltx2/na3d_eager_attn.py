# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiled SDPA neighborhood attention processor for LTX2VideoDiffusionDecoderModel.

Provides a fallback when NATTEN kernels are unavailable.
The core `_eager_na3d` function is ported from the LTX-2 reference codebase
(comfy-kitchen, Apache-2.0), implementing 3D neighborhood attention via tiled
`torch.nn.functional.scaled_dot_product_attention` calls with additive masks.
"""

from __future__ import annotations

import functools
import math

import torch
from torch.nn import functional

# Element budget for one tile's [Nq, Nk] attention mask (bounds the mask
# allocation and, on CPU, the math-backend score materialization).
_NA_SCORE_BUDGET = 2**25
# Element budget for the stacked K/V copies of one batched SDPA call on CUDA.
_NA_KV_STACK_BUDGET = 2**28


def _window_bounds(length: int, kernel: int, causal: bool) -> tuple[list[int], list[int]]:
    """Per-index (start, end) of the attended window along one axis."""
    starts: list[int] = []
    ends: list[int] = []
    if causal:
        for i in range(length):
            starts.append(max(0, i - kernel + 1))
            ends.append(i + 1)
    else:
        kernel = min(kernel, length)
        lo = length - kernel
        half = kernel // 2
        for i in range(length):
            start = min(max(i - half, 0), lo)
            starts.append(start)
            ends.append(start + kernel)
    return starts, ends


def _pick_tiles(dims: tuple[int, int, int], kernels: list[int], budget: int) -> list[int]:
    """Per-axis query-tile lengths keeping one tile's [Nq, Nk] under budget."""
    tiles = list(dims)

    def cost(ts: list[int]) -> int:
        nq = math.prod(ts)
        nk = math.prod(min(d, t + k - 1) for t, k, d in zip(ts, kernels, dims, strict=True))
        return nq * nk

    while cost(tiles) > budget and max(tiles) > 1:
        i = max(range(3), key=lambda a: tiles[a] / kernels[a])
        if tiles[i] <= 1:
            break
        tiles[i] = max(1, (tiles[i] + 1) // 2)
    return tiles


def _group_mask(
    rel_bounds: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Additive ``[1, 1, Nq, Nk]`` mask for one tile-geometry group."""
    bools = []
    for starts, ends in rel_bounds:
        st = torch.tensor(starts, device=device)
        en = torch.tensor(ends, device=device)
        kj = torch.arange(int(en.max()), device=device)
        bools.append((kj[None, :] >= st[:, None]) & (kj[None, :] < en[:, None]))
    visible = (
        bools[0][:, None, None, :, None, None]
        & bools[1][None, :, None, None, :, None]
        & bools[2][None, None, :, None, None, :]
    )
    nq = visible.shape[0] * visible.shape[1] * visible.shape[2]
    nk = visible.shape[3] * visible.shape[4] * visible.shape[5]
    mask = torch.zeros((nq, nk), dtype=dtype, device=device)
    mask.masked_fill_(~visible.reshape(nq, nk), torch.finfo(dtype).min)
    return mask.reshape(1, 1, nq, nk)


_TileIndex = tuple[slice, slice, slice, slice]
_TileGroup = tuple[
    tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
    tuple[int, int, int],
    tuple[tuple[_TileIndex, _TileIndex], ...],
]


@functools.lru_cache(maxsize=128)
def _tile_plan(
    dims: tuple[int, int, int],
    kernels: tuple[int, int, int],
    causal: tuple[bool, bool, bool],
    score_budget: int,
) -> tuple[_TileGroup, ...]:
    """Query tiles of one geometry and score budget, grouped by mask.

    Each group is ``(rel_bounds, (tq, th, tw), tiles)``. ``rel_bounds`` gives
    the mask of the group (see ``_group_mask``). Each tile is a pair of index
    tuples ``(slice(None), t, h, w)`` that select its queries and its key/value
    window in a ``(B, T, H, W, NH, HD)`` tensor.

    The plan depends only on the geometry, and one decode calls ``_eager_na3d``
    many times with few geometries. The cache keeps the plan objects alive, so
    the calls do not allocate them again. Each call allocated one tuple and
    several slices per tile, and these objects stayed alive for the full call.
    This caused generation-0 and generation-1 collections, and the objects that
    the collections promoted caused full collections.
    """
    bounds = [_window_bounds(d, k_, c) for d, k_, c in zip(dims, kernels, causal, strict=True)]
    tile_t, tile_h, tile_w = _pick_tiles(dims, [min(k_, d) for k_, d in zip(kernels, dims, strict=True)], score_budget)
    t, h, w = dims

    groups: dict = {}
    for t0 in range(0, t, tile_t):
        t1 = min(t0 + tile_t, t)
        rt0, rt1 = bounds[0][0][t0], bounds[0][1][t1 - 1]
        rel_t = (
            tuple(s - rt0 for s in bounds[0][0][t0:t1]),
            tuple(e - rt0 for e in bounds[0][1][t0:t1]),
        )
        for h0 in range(0, h, tile_h):
            h1 = min(h0 + tile_h, h)
            rh0, rh1 = bounds[1][0][h0], bounds[1][1][h1 - 1]
            rel_h = (
                tuple(s - rh0 for s in bounds[1][0][h0:h1]),
                tuple(e - rh0 for e in bounds[1][1][h0:h1]),
            )
            for w0 in range(0, w, tile_w):
                w1 = min(w0 + tile_w, w)
                rw0, rw1 = bounds[2][0][w0], bounds[2][1][w1 - 1]
                rel_w = (
                    tuple(s - rw0 for s in bounds[2][0][w0:w1]),
                    tuple(e - rw0 for e in bounds[2][1][w0:w1]),
                )
                groups.setdefault((rel_t, rel_h, rel_w), []).append(
                    (
                        (slice(None), slice(t0, t1), slice(h0, h1), slice(w0, w1)),
                        (slice(None), slice(rt0, rt1), slice(rh0, rh1), slice(rw0, rw1)),
                    )
                )

    plan = []
    for rel, tiles in groups.items():
        _, qt, qh, qw = tiles[0][0]
        tile_shape = (qt.stop - qt.start, qh.stop - qh.start, qw.stop - qw.start)
        plan.append((rel, tile_shape, tuple(tiles)))
    return tuple(plan)


def _eager_na3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: list[int] | tuple[int, ...],
    is_causal: list[bool] | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """3D neighborhood attention over ``(B, T, H, W, NH, HD)`` tensors.

    ``scale`` defaults to ``head_dim**-0.5``. Pass ``scale=1.0`` when Q is
    already scaled.

    Ported from LTX-2 reference (comfy-kitchen, Apache-2.0).
    """
    batch, t, h, w, nh, hd = q.shape
    dims = (t, h, w)
    causal = (False, False, False) if is_causal is None else tuple(bool(c) for c in is_causal)
    kernels = tuple(k_ if c else min(k_, d) for k_, c, d in zip(kernel_size, causal, dims, strict=True))
    if scale is None:
        scale = hd**-0.5
    device = q.device
    if scale != 1.0:
        q = q * scale

    out = torch.empty((batch, t, h, w, nh, hd), device=device, dtype=v.dtype)
    for rel, (tq, th, tw), tiles in _tile_plan(dims, kernels, causal, _NA_SCORE_BUDGET):
        mask = _group_mask(rel, q.dtype, device)
        nq, nk = mask.shape[2], mask.shape[3]
        g_max = max(1, _NA_KV_STACK_BUDGET // max(1, batch * nh * nk * hd * 2)) if device.type == "cuda" else 1
        for c0 in range(0, len(tiles), g_max):
            chunk = tiles[c0 : c0 + g_max]
            g = len(chunk)
            q_s = torch.stack([q[qi] for qi, _ in chunk])
            k_s = torch.stack([k[ri] for _, ri in chunk])
            v_s = torch.stack([v[ri] for _, ri in chunk])
            q_s = q_s.permute(0, 1, 5, 2, 3, 4, 6).reshape(g * batch, nh, nq, hd)
            k_s = k_s.permute(0, 1, 5, 2, 3, 4, 6).reshape(g * batch, nh, nk, hd)
            v_s = v_s.permute(0, 1, 5, 2, 3, 4, 6).reshape(g * batch, nh, nk, hd)
            o = functional.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=mask, scale=1.0)
            o = o.view(g, batch, nh, tq, th, tw, hd).permute(0, 1, 3, 4, 5, 2, 6)
            for i, (qi, _) in enumerate(chunk):
                out[qi] = o[i]

    return out


class LTX2VideoVaeEagerSdpaAttnProcessor:
    """CUDA/ROCm/CPU-compatible neighborhood attention via tiled PyTorch SDPA.

    Drop-in replacement for ``LTX2VideoVaeNeighborhoodNattenProcessor`` that
    requires no NATTEN or FlexAttention. Compatible with any device that supports
    ``torch.nn.functional.scaled_dot_product_attention``.

    Ported from the LTX-2 reference ``EagerSdpaAttention`` (Apache-2.0,
    comfy-kitchen / ltx-core).
    """

    def __call__(self, attn: object, hidden_states: torch.Tensor, block_mask=None) -> torch.Tensor:
        batch_size, num_frames, height, width, _ = hidden_states.shape
        query, key, value = attn.project_qkv(hidden_states)  # type: ignore[union-attr]

        # Reshape from (B, T*H*W, NH*HD) to (B, T, H, W, NH, HD) for _eager_na3d.
        query = query.reshape(batch_size, num_frames, height, width, attn.heads, attn.head_dim)  # type: ignore[union-attr]
        key = key.reshape(batch_size, num_frames, height, width, attn.heads, attn.head_dim)  # type: ignore[union-attr]
        value = value.reshape(batch_size, num_frames, height, width, attn.heads, attn.head_dim)  # type: ignore[union-attr]

        # Q is already scaled in project_qkv (same convention as the NATTEN and
        # FlexAttention processors), so pass scale=1.0 to avoid double-scaling.
        hidden_states = _eager_na3d(
            query,
            key,
            value,
            kernel_size=list(attn.kernel_size),  # type: ignore[union-attr]
            scale=1.0,
        )

        hidden_states = hidden_states.reshape(
            batch_size,
            num_frames,
            height,
            width,
            attn.heads * attn.head_dim,  # type: ignore[union-attr]
        )
        return attn.to_out[0](hidden_states)  # type: ignore[union-attr]
