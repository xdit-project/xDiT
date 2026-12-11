"""Tile grid choice for LTX-2.5's tile-parallel diffusion decode."""

import pytest

pytest.importorskip(
    "diffusers.models.autoencoders.ltx2_diffusion_decoder", reason="installed diffusers does not include LTX-2.5"
)

from diffusers.models.autoencoders.ltx2_diffusion_decoder import _tile_intervals  # noqa: E402

from xfuser.model_executor.layers.ltx2.diffusion_decoder import balanced_tile_grid  # noqa: E402

# Feature grid of 1024x1536, 121 frames, with the decoder's default tiles (80 frames / 768 px, overlaps 12 / 8).
_LENGTHS = (61, 128, 192)
_DEFAULT = ((40, 28), (96, 88), (96, 88))
_MIN = (6, 6, 6)


def test_eight_ranks_split_the_height_evenly():
    grid = balanced_tile_grid(_LENGTHS, _DEFAULT, _MIN, 8)

    intervals = [_tile_intervals(n, t, s, m) for n, (t, s), m in zip(_LENGTHS, grid, _MIN)]
    # Height 96 + 40 becomes 70 + 66: the busiest rank's volume drops from 40x96x96 to 40x70x96.
    assert intervals[1] == [(0, 70), (62, 128)]
    assert grid[0] == _DEFAULT[0] and grid[2] == _DEFAULT[2]
    assert [t - s for t, s in grid] == [t - s for t, s in _DEFAULT]


def test_tiles_grow_at_most_a_quarter():
    for (tile, _), (default_tile, _) in zip(balanced_tile_grid(_LENGTHS, _DEFAULT, _MIN, 8), _DEFAULT):
        assert tile <= default_tile * 1.25


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_the_default_grid_stays_without_a_real_gain(world_size):
    assert balanced_tile_grid(_LENGTHS, _DEFAULT, _MIN, world_size) == _DEFAULT
