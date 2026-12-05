"""The dense MHA v4 MX backends are available only on gfx950.

AITER has no gfx942 kernel for an MX format, and on gfx942 a dense MX call aborts
the process inside AITER rather than raising. The architecture requirement that
each registered backend consults must therefore refuse gfx942, so the backend is
refused at selection.
"""

from unittest import mock

import pytest
import torch

from xfuser.core.attention import registry, requirements
from xfuser.core.attention.requirements import ARCH, All
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.envs import _npu_is_effective

# These tests assert the AITER gfx950 architecture gates by mocking the ROCm
# device properties. On an Ascend NPU host, torch_npu's transfer_to_npu aliases
# torch.cuda onto the NPU device, so the ROCm arch mock is not reachable; skip.
pytestmark = pytest.mark.skipif(
    _npu_is_effective(), reason="AITER gfx950 arch gates are ROCm-specific; not reachable on an NPU host"
)

_DENSE_MX_BACKENDS = (
    "AITER_F8F6",
    "AITER_MXFP6",
    "AITER_F6F6",
    "AITER_F6F4",
    "AITER_MXFP4",
    "AITER_F4F4",
    "AITER_MXFP8",
)


def _architecture_gate(name):
    requires = registry.get(AttentionBackendType[name]).requires
    parts = requires._flat() if isinstance(requires, All) else (requires,)
    gates = [part for part in parts if isinstance(part, ARCH)]
    assert len(gates) == 1, f"{name} architecture gates: {gates}"
    return gates[0]


def _served_on(name, arch):
    class _Props:
        gcnArchName = arch

    requirements._arch_of.cache_clear()
    try:
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_properties", lambda index: _Props()),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
        ):
            return _architecture_gate(name).unmet() is None
    finally:
        requirements._arch_of.cache_clear()


@pytest.mark.parametrize("name", _DENSE_MX_BACKENDS)
def test_dense_mx_backends_are_available_only_on_gfx950(name):
    assert not _served_on(name, "gfx942:sramecc+:xnack-")
    assert _served_on(name, "gfx950:sramecc+:xnack-")


def test_dense_i8fp8_stays_available_on_gfx942():
    """AITER has a gfx942 I8FP8 kernel; the MX restriction must not reach it."""
    assert _served_on("AITER_I8FP8", "gfx942:sramecc+:xnack-")
    assert _served_on("AITER_I8FP8", "gfx950:sramecc+:xnack-")
