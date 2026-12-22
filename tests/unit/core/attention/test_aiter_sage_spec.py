"""What the AITER Sage specs refuse, declared so that it holds without AITER.

AITER_SAGE refuses causal calls: its v1 kernel is never passed `causal`, so a
causal call would silently get full attention. The v2 backends refuse every
device but gfx950, the only one that AITER's MXFP4 wrapper serves. The v1
rows carry a CUDA/ROCm platform requirement, so a machine where aiter imports
but is neither -- an NPU -- is refused at selection instead of at a later call.
"""

from unittest import mock

import pytest
import torch

from xfuser.core.attention import registry, requirements
from xfuser.core.attention.requirements import ARCH, All
from xfuser.core.attention.spec import AttentionBackendType, AttnCall

_SAGE_V1_TARGET = "aiter.ops.triton.attention.fav3_sage:fav3_sage_wrapper_func"
_SAGE_LUT_TARGET = "aiter.ops.triton.attention.utils:block_attn_mask_to_ragged_lut"
_V1_BACKENDS = ("AITER_SAGE", "AITER_SPARSE_SAGE", "AITER_SPARGE")


def _make_sage_symbols_present(monkeypatch):
    """Resolve every symbol the v1 rows depend on, leaving only the platform
    gate to fail the requirement."""
    real = requirements._resolve_with_reason
    present = {_SAGE_V1_TARGET, _SAGE_LUT_TARGET}

    def _resolve(target):
        if target in present:
            return (object(), None)
        return real(target)

    monkeypatch.setattr(requirements, "_resolve_with_reason", _resolve)


def test_aiter_sage_refuses_causal_calls_and_serves_the_rest():
    spec = registry.get(AttentionBackendType.AITER_SAGE)
    query = torch.empty(1, 2, 16, 128)

    reason = spec.rejects(query, query, query, AttnCall(is_causal=True))

    assert reason is not None and "causal" in reason
    assert spec.rejects(query, query, query, AttnCall(is_causal=False)) is None


@pytest.mark.parametrize("name", ["AITER_SAGE_V2", "AITER_SPARSE_SAGE_V2", "AITER_SPARGE_V2"])
@pytest.mark.parametrize(("arch", "served"), [("gfx942:sramecc+:xnack-", False), ("gfx950:sramecc+:xnack-", True)])
def test_sage_v2_backends_are_available_only_on_gfx950(name, arch, served):
    """AITER's MXFP4 Sage wrapper raises "MXFP4 is not supported on gfx942" at the
    first call. The spec must refuse such a device at selection instead."""
    requires = registry.get(AttentionBackendType[name]).requires
    parts = requires._flat() if isinstance(requires, All) else (requires,)
    gates = [part for part in parts if isinstance(part, ARCH)]
    assert len(gates) == 1, f"{name} architecture gates: {gates}"

    class _Props:
        gcnArchName = arch

    requirements._arch_of.cache_clear()
    try:
        with (
            # These gates are about the ROCm device arch, so pin the process to a
            # non-NPU host: device_arch() short-circuits to "" on an effective NPU.
            mock.patch("xfuser.core.attention.requirements._is_npu", return_value=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_properties", lambda index: _Props()),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
        ):
            assert (gates[0].unmet() is None) is served
    finally:
        requirements._arch_of.cache_clear()


@pytest.mark.parametrize("name", _V1_BACKENDS)
def test_sage_v1_backends_are_unavailable_on_npu_even_when_the_symbol_resolves(monkeypatch, name):
    """The v1 Triton kernels are CUDA/ROCm-only, so an NPU with aiter importable
    must be refused at selection, not at a later call."""
    _make_sage_symbols_present(monkeypatch)
    monkeypatch.setattr(requirements, "_platform", lambda: "npu")
    reason = registry.get(AttentionBackendType[name]).unavailable()
    assert reason is not None
    assert "found npu" in reason


@pytest.mark.parametrize("platform", ["cuda", "rocm"])
def test_sage_v1_platform_gate_accepts_cuda_and_rocm(monkeypatch, platform):
    """The V1 requirement stays satisfied on the platforms its kernels serve."""
    from xfuser.core.attention.backends.aiter_sage.spec import V1

    _make_sage_symbols_present(monkeypatch)
    monkeypatch.setattr(requirements, "_platform", lambda: platform)
    assert V1.unmet() is None


def test_sage_v1_platform_gate_refuses_an_npu(monkeypatch):
    """The V1 requirement itself names the refused platform, so every row that
    composes it (AITER_SAGE, AITER_SPARSE_SAGE, AITER_SPARGE) is covered."""
    from xfuser.core.attention.backends.aiter_sage.spec import V1

    _make_sage_symbols_present(monkeypatch)
    monkeypatch.setattr(requirements, "_platform", lambda: "npu")
    reason = V1.unmet()
    assert reason is not None
    assert "found npu" in reason
