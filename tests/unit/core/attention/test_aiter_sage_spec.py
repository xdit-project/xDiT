"""What the AITER Sage specs refuse, declared so that it holds without AITER.

AITER_SAGE refuses causal calls: its v1 kernel is never passed `causal`, so a
causal call would silently get full attention. The v2 backends refuse every
device but gfx950, the only one that AITER's MXFP4 wrapper serves.
"""

from unittest import mock

import pytest
import torch

from xfuser.core.attention import registry, requirements
from xfuser.core.attention.requirements import ARCH, All
from xfuser.core.attention.spec import AttentionBackendType, AttnCall
from xfuser.envs import _npu_is_effective

# These tests assert the AITER gfx950 architecture gates by mocking the ROCm
# device properties. On an Ascend NPU host, torch_npu's transfer_to_npu aliases
# torch.cuda onto the NPU device, so the ROCm arch mock is not reachable; skip.
pytestmark = pytest.mark.skipif(
    _npu_is_effective(), reason="AITER gfx950 arch gates are ROCm-specific; not reachable on an NPU host"
)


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
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_properties", lambda index: _Props()),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
        ):
            assert (gates[0].unmet() is None) is served
    finally:
        requirements._arch_of.cache_clear()
