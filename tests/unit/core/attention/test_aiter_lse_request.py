"""Dense AITER wrappers request LSE for Attention2D and Ring softmax merges."""

import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from xfuser.core.attention import requirements
from xfuser.core.attention.backends.aiter_mha_v4.spec import FORMATS, Fmt, Scale
from xfuser.core.attention.spec import AttnCall


@pytest.fixture
def aiter_wrappers():
    # Import the real wrappers while replacing their optional vendor imports.
    # None of these third-party boundaries allocates an accelerator tensor.
    vendor = {}
    for name in (
        "aiter",
        "aiter.ops",
        "aiter.ops.mha_v4",
        "aiter.ops.triton",
        "aiter.ops.triton.attention",
        "aiter.ops.triton.attention.fav3_sage",
        "aiter.ops.triton.attention.fav3_sage_attention_mxfp4_wrapper",
        "aiter.ops.triton.attention.utils",
    ):
        vendor[name] = ModuleType(name)
        vendor[name].__path__ = []
    vendor["aiter"].dtypes = SimpleNamespace(fp8=object())
    mha = vendor["aiter.ops.mha_v4"]
    mha.AttentionFormat = SimpleNamespace(**{f.name: f.name for f in Fmt})
    mha.AttentionScaleMode = SimpleNamespace(**{s.name: s.name for s in Scale})
    mha.AttentionPack = SimpleNamespace(DEFAULT=0, V_FOR_FP6_P=1)
    mha.native_fp8_format = lambda: "native_fp8"
    mha.mha_v4_kv_tile = lambda: 128
    mha.mha_v4 = mock.Mock()
    mha.mha_v4_packed = mock.Mock()
    vendor["aiter.ops.triton.attention.fav3_sage"].fav3_sage_wrapper_func = mock.Mock()
    vendor["aiter.ops.triton.attention.fav3_sage"].get_sage_fwd_configs = mock.Mock()
    vendor["aiter.ops.triton.attention.fav3_sage_attention_mxfp4_wrapper"].fav3_sage_mxfp4_wrapper = mock.Mock()
    vendor["aiter.ops.triton.attention.fav3_sage_attention_mxfp4_wrapper"].get_sage_fwd_configs_mxfp4 = mock.Mock()
    vendor["aiter.ops.triton.attention.utils"].block_attn_mask_to_ragged_lut = mock.Mock()
    modules = (
        "xfuser.core.attention.backends.aiter_mha_v4.kernel",
        "xfuser.core.attention.backends.aiter_sage.kernel",
    )
    with (
        mock.patch.dict(sys.modules, vendor),
        mock.patch.object(requirements, "_resolve_with_reason", return_value=(None, "stubbed vendor")),
    ):
        for name in modules:
            sys.modules.pop(name, None)
        yield tuple(importlib.import_module(name) for name in modules)


@pytest.mark.parametrize("wrapper", ["mha_v4_dense", "sage", "sage_v2"])
@pytest.mark.parametrize("ring,needs_lse", [(1, False), (1, True), (2, False)])
def test_dense_aiter_wrapper_requests_lse(aiter_wrappers, monkeypatch, wrapper, ring, needs_lse):
    mha, sage = aiter_wrappers
    query = torch.zeros(1, 2, 4, 128)
    expected_lse = torch.ones(1, 2, 4)
    calls = []

    def vendor_kernel(query, key, value, *args, **kwargs):
        calls.append(kwargs)
        if wrapper == "mha_v4_dense":
            return query, expected_lse if kwargs["return_lse"] else None
        return (query, expected_lse) if kwargs.get("return_lse") else query

    call = AttnCall(ring_world_size=ring, needs_lse=needs_lse)
    if wrapper == "mha_v4_dense":
        monkeypatch.setattr(mha, "_launch", vendor_kernel)
        fmt = next(f for f in FORMATS if f.name == "BF16")
        output, lse = mha.mha_v4_dense(query, query, query, call, fmt=fmt)
    else:
        monkeypatch.setattr(sage, "SAGE_V1", vendor_kernel)
        monkeypatch.setattr(sage, "SAGE_V2", vendor_kernel)
        monkeypatch.setattr(sage, "_rotation", lambda query: {})
        output, lse = getattr(sage, wrapper)(query, query, query, call)
    assert len(calls) == 1
    assert calls[0].get("return_lse", False) is (needs_lse or ring > 1)
    assert (lse is expected_lse) is (needs_lse or ring > 1)
    torch.testing.assert_close(output, query)
