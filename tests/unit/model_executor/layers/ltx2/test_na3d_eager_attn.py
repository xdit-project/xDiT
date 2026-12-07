"""CPU tests for the tiled-SDPA NA3D fallback of the LTX-2.5 diffusion decoder."""

import pytest
import torch
from torch.nn import functional

from xfuser.model_executor.layers.ltx2 import na3d_eager_attn


@pytest.fixture(autouse=True)
def _fresh_plan_cache():
    na3d_eager_attn._tile_plan.cache_clear()
    yield
    na3d_eager_attn._tile_plan.cache_clear()


def _dense_reference(q, k, v, kernel_size, is_causal):
    """Neighborhood attention as one SDPA call with a dense boolean mask."""
    batch, t, h, w, nh, hd = q.shape
    causal = is_causal or (False, False, False)
    axis_masks = []
    for length, kernel, axis_causal in zip((t, h, w), kernel_size, causal):
        index = torch.arange(length)
        if axis_causal:
            start = (index - kernel + 1).clamp(min=0)
            end = index + 1
        else:
            kernel = min(kernel, length)
            start = (index - kernel // 2).clamp(min=0, max=length - kernel)
            end = start + kernel
        axis_masks.append((index[None, :] >= start[:, None]) & (index[None, :] < end[:, None]))
    visible = (
        axis_masks[0][:, None, None, :, None, None]
        & axis_masks[1][None, :, None, None, :, None]
        & axis_masks[2][None, None, :, None, None, :]
    ).reshape(t * h * w, t * h * w)

    def flat(x):
        return x.reshape(batch, t * h * w, nh, hd).transpose(1, 2)

    out = functional.scaled_dot_product_attention(flat(q), flat(k), flat(v), attn_mask=visible, scale=1.0)
    return out.transpose(1, 2).reshape(batch, t, h, w, nh, hd)


@pytest.mark.parametrize(
    ("dims", "kernel_size", "is_causal", "score_budget"),
    [
        ((5, 6, 7), (3, 3, 5), None, None),
        ((5, 6, 7), (3, 3, 5), None, 64),
        ((4, 5, 6), (3, 5, 3), (True, False, False), 64),
        ((3, 4, 5), (5, 7, 7), None, 64),
    ],
)
def test_tiled_sdpa_matches_dense_reference(monkeypatch, dims, kernel_size, is_causal, score_budget):
    # A small score budget splits the grid into many tiles and mask groups.
    if score_budget is not None:
        monkeypatch.setattr(na3d_eager_attn, "_NA_SCORE_BUDGET", score_budget)
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, *dims, 3, 8) for _ in range(3))

    out = na3d_eager_attn._eager_na3d(q, k, v, kernel_size=list(kernel_size), is_causal=is_causal, scale=1.0)

    torch.testing.assert_close(out, _dense_reference(q, k, v, kernel_size, is_causal), rtol=1e-5, atol=1e-5)


def test_repeated_calls_reuse_the_tile_plan(monkeypatch):
    # Each decode calls _eager_na3d many times with few geometries. A plan that
    # each call builds again allocates many objects that the GC must track.
    monkeypatch.setattr(na3d_eager_attn, "_NA_SCORE_BUDGET", 64)
    q = torch.randn(1, 4, 6, 8, 2, 4)

    first = na3d_eager_attn._eager_na3d(q, q, q, kernel_size=[3, 3, 3], scale=1.0)
    second = na3d_eager_attn._eager_na3d(q, q, q, kernel_size=(3, 3, 3), scale=1.0)

    info = na3d_eager_attn._tile_plan.cache_info()
    assert (info.misses, info.hits) == (1, 1)
    torch.testing.assert_close(first, second)
