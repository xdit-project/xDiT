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

_DENSE_MX_BACKENDS = (
    "AITER_F8F6",
    "AITER_F6F8",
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
            # These gates are about the ROCm device arch, so pin the process to a
            # non-NPU host: device_arch() short-circuits to "" on an effective NPU.
            mock.patch("xfuser.core.attention.requirements._is_npu", return_value=False),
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


def _call_tensors(head_dim):
    tensor = torch.zeros(1, 2, 128, head_dim)
    return tensor, tensor, tensor


@pytest.mark.parametrize("name", ["AITER_BF16", "AITER_MXFP8"])
def test_a_dense_row_accepts_the_head_dims_its_kernel_serves_here(monkeypatch, name):
    from xfuser.core.attention.backends.aiter_mha_v4 import spec as mha_v4_spec
    from xfuser.core.attention.spec import AttnCall

    accepts = registry.get(AttentionBackendType[name]).accepts

    monkeypatch.setitem(mha_v4_spec.SERVED_HEAD_DIMS, name, (128, 256))
    assert accepts.unmet(*_call_tensors(256), AttnCall()) is None
    assert accepts.head_dims() == (128, 256)
    assert accepts.unmet(*_call_tensors(64), AttnCall()) is not None

    # Where the installed AITER has no 256 row (gfx942, an older AITER), the width is refused
    # and the call takes the fallback.
    monkeypatch.setitem(mha_v4_spec.SERVED_HEAD_DIMS, name, (128,))
    assert accepts.unmet(*_call_tensors(256), AttnCall()) is not None
    assert accepts.unmet(*_call_tensors(128), AttnCall()) is None
    assert accepts.head_dims() == (128,)


def test_sparge_rows_stay_at_head_dim_128(monkeypatch):
    from xfuser.core.attention.backends.aiter_mha_v4 import spec as mha_v4_spec

    monkeypatch.setitem(mha_v4_spec.SERVED_HEAD_DIMS, "AITER_BF16", (128, 256))

    assert registry.get(AttentionBackendType.AITER_BF16_SPARGE).accepts.head_dims() == (128,)
