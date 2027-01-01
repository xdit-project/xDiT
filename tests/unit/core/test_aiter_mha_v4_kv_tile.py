"""The MHA v4 KV tile falls back to the architecture's when AITER needs a recipe to name one."""

import pytest


@pytest.mark.accelerator
@pytest.mark.rocm
@pytest.mark.parametrize(("arch", "tile"), [("gfx950", 128), ("gfx942", 64)])
def test_kv_tile_falls_back_to_the_arch_when_aiter_needs_a_recipe(monkeypatch, arch, tile):
    mha_v4 = pytest.importorskip("aiter.ops.mha_v4")
    from xfuser.core.attention.backends.aiter_mha_v4 import kernel

    def mha_v4_kv_tile():
        raise ValueError("the gfx950 rows disagree; name a recipe")

    monkeypatch.setattr(mha_v4, "mha_v4_kv_tile", mha_v4_kv_tile)
    monkeypatch.setattr(kernel, "device_arch", lambda: arch)

    assert kernel._legacy_kv_tile() == tile
