import sys
import types

import pytest

pytest.importorskip("triton")


@pytest.mark.parametrize("arch,picked", [("gfx950", True), ("gfx942:sramecc+:xnack-", False)])
def test_flydsl_conv_only_on_the_archs_it_supports(monkeypatch, arch, picked):
    import torch

    from xfuser.model_executor.layers.vae_sharded import kernels as K

    flydsl = types.ModuleType("aiter.ops.flydsl")
    flydsl.SUPPORTED_GFX = ("gfx950", "gfx1250")

    def flydsl_conv_implicit(*args, **kwargs):
        raise AssertionError("not called while resolving")

    flydsl_conv_implicit.__module__ = flydsl.__name__
    flydsl.flydsl_conv_implicit = flydsl_conv_implicit
    monkeypatch.setitem(sys.modules, flydsl.__name__, flydsl)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: types.SimpleNamespace(gcnArchName=arch))
    monkeypatch.delenv("XDIT_VAE_SHARDED_CONV", raising=False)
    monkeypatch.setattr(K, "_conv_impl", None)

    fn, hints = K._resolve_conv()
    assert (fn is flydsl_conv_implicit) == picked
    assert not hints
