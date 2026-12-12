"""Behavioral regression tests for the NPU rejection of the FlexAttention
block backends and the retained Sparge block-mask guard.

The FLEX family (`FLEX_BLOCK_ATTN` = SSTA, `FLEX_BLOCK_SPARGE` = Sparge) is
refused at backend-availability time by the spec's ``NOT_PLATFORM("npu")``,
covering both ``flex_block()`` (which uses ``setup_ssta``/``get_sparse_mask``)
and ``flex_sparge()`` (which uses ``build_block_mask``). The runtime guard on
``compute_sparge_block_mask`` is kept for the AITER Sparge rows, which have
only a symbol gate; it is tested here as the second interception.

The dependency-present NPU scenario is mocked (flex_block_attn importable on an
NPU) so these tests run on the CPU CI host.
"""

import sys
import types

import pytest
import torch

from xfuser.core.attention import registry, requirements
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.core.sparge_attention import sparge as sparge_module

_FLEX_TARGET = "flex_block_attn:flex_block_attn_func"
_FLEX_BACKENDS = (AttentionBackendType.FLEX_BLOCK_ATTN, AttentionBackendType.FLEX_BLOCK_SPARGE)


@pytest.fixture
def flex_symbol_present(monkeypatch):
    """The flex_block_attn symbol resolves -- the package is installed."""
    real = requirements._resolve_with_reason

    def _present(target):
        if target == _FLEX_TARGET:
            return (object(), None)
        return real(target)

    monkeypatch.setattr(requirements, "_resolve_with_reason", _present)


def _platform(monkeypatch, *, npu):
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_npu", lambda: npu)
    if not npu:
        monkeypatch.setattr(envs, "_is_cuda", lambda: True)
        monkeypatch.setattr(envs, "_is_hip", lambda: False)
        monkeypatch.setattr(envs, "_is_musa", lambda: False)
        monkeypatch.setattr(envs, "_is_mps", lambda: False)
    requirements._platform.cache_clear()


@pytest.mark.parametrize("backend", _FLEX_BACKENDS)
def test_flex_backend_is_unavailable_when_present_on_an_effective_npu(monkeypatch, flex_symbol_present, backend):
    """A package that imports on NPU must still not select the FLEX family:
    the SSTA and Sparge masks and the FlexAttention launch are CUDA/ROCm-only."""
    _platform(monkeypatch, npu=True)
    try:
        assert registry.available(backend) == "not supported on npu"
    finally:
        requirements._platform.cache_clear()


@pytest.mark.parametrize("backend", _FLEX_BACKENDS)
def test_flex_backend_remains_available_off_npu(monkeypatch, flex_symbol_present, backend):
    """Non-NPU platforms keep the previous symbol-only gate behaviour."""
    _platform(monkeypatch, npu=False)
    try:
        assert registry.available(backend) is None
    finally:
        requirements._platform.cache_clear()


def test_selecting_a_flex_backend_is_refused_at_runtime_state(monkeypatch, flex_symbol_present):
    """An explicit --attention_backend flex_block_sparge stops the run at the
    backend-availability check, before any kernel launch."""
    from xfuser.core.distributed.runtime_state import RuntimeState

    _platform(monkeypatch, npu=True)
    state = object.__new__(RuntimeState)
    state.runtime_config = types.SimpleNamespace(use_hybrid_attn_schedule=False)
    try:
        with pytest.raises(RuntimeError, match=r"attention is unavailable: not supported on npu"):
            state._check_if_backend_compatible_with_current_configuration(AttentionBackendType.FLEX_BLOCK_SPARGE)
    finally:
        requirements._platform.cache_clear()


def test_sparge_block_mask_is_refused_on_an_effective_npu(monkeypatch):
    """The retained guard on the Sparge block-mask builder fires on NPU (the
    AITER Sage Sparge row has only a symbol gate)."""
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_npu", lambda: True)
    with pytest.raises(RuntimeError, match="Sparge attention is not enabled on NPU"):
        sparge_module.compute_sparge_block_mask(
            torch.zeros(1, 1, 8, 4),
            torch.zeros(1, 1, 8, 4),
            simthreshd1=0.3,
            cdfthreshd=0.92,
        )


def test_sparge_block_mask_reaches_the_builder_off_npu(monkeypatch):
    """Off an NPU the guard must not fire: the call proceeds into the builder."""
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_npu", lambda: False)

    fake = types.ModuleType("xfuser.core.sparge_attention.block_mask")

    def _fake_get_block_map_meansim(*args, **kwargs):
        return torch.zeros(1, 1, 2, 2)

    fake.get_block_map_meansim = _fake_get_block_map_meansim
    monkeypatch.setitem(sys.modules, "xfuser.core.sparge_attention.block_mask", fake)

    out = sparge_module.compute_sparge_block_mask(
        torch.zeros(1, 1, 8, 4),
        torch.zeros(1, 1, 8, 4),
        simthreshd1=0.3,
        cdfthreshd=0.92,
    )
    assert out.shape == (1, 1, 2, 2)
