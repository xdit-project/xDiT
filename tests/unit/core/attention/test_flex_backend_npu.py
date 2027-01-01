"""Behavioral regression tests for the NPU rejection of the FlexAttention
block backends.

The FLEX family (`FLEX_BLOCK_ATTN` = SSTA, `FLEX_BLOCK_SPARGE` = Sparge) is
refused at backend-availability time by the spec requiring a CUDA or ROCm
platform, covering both ``flex_block()`` (which uses
``setup_ssta``/``get_sparse_mask``) and ``flex_sparge()`` (which uses
``build_block_mask``). The Sparge block-mask builder carries no runtime guard of
its own: every Sparge backend is gated at selection (the AITER Sage v1 rows by
their platform requirement, MHA v4 by an arch requirement).

The dependency-present NPU scenario is mocked (flex_block_attn importable on an
NPU) so these tests run on the CPU CI host.
"""

import types

import pytest

from xfuser.core.attention import registry, requirements
from xfuser.core.attention.spec import AttentionBackendType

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
    monkeypatch.setattr(envs, "_is_cuda", lambda: not npu)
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
        reason = registry.available(backend)
        assert reason is not None
        assert "found npu" in reason
    finally:
        requirements._platform.cache_clear()


@pytest.mark.parametrize("backend", _FLEX_BACKENDS)
def test_flex_backend_remains_available_off_npu(monkeypatch, flex_symbol_present, backend):
    """A CUDA or ROCm host that has the package keeps selecting the family."""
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
        with pytest.raises(RuntimeError, match=r"attention is unavailable") as excinfo:
            state._check_if_backend_compatible_with_current_configuration(AttentionBackendType.FLEX_BLOCK_SPARGE)
        assert "found npu" in str(excinfo.value)
    finally:
        requirements._platform.cache_clear()
