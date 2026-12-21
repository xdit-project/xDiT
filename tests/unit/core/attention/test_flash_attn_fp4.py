"""FLASH_4_FP4 needs the FP4 fork of FAv4, and TVM-FFI in cutlass-dsl.

Upstream FAv4 has the same flash_attn_func, but the function does not accept
the FP4 scale factors. Thus the spec must find the fork's kernel. The kernel
must enable TVM-FFI itself, because no package check sets it at import.
"""

import importlib
import os
import sys
from unittest import mock

import pytest
import torch

from xfuser.core.attention import registry, requirements
from xfuser.core.attention.spec import AttentionBackendType, AttnCall

FP4_FORK_KERNEL = "flash_attn.cute.flash_fwd_sm100_fp4:FlashAttentionForwardSm100"


def _unmet_on_blackwell(missing=()):
    def probe(target):
        return (None, "not installed") if target in missing else (object(), None)

    with (
        mock.patch.object(requirements, "_platform", return_value="cuda"),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)),
        mock.patch.object(requirements, "_resolve_with_reason", side_effect=probe),
    ):
        return registry.get(AttentionBackendType.FLASH_4_FP4).requires.unmet()


def test_fp4_needs_the_fork_kernel_in_addition_to_upstream_fav4():
    reason = _unmet_on_blackwell(missing={FP4_FORK_KERNEL})

    assert reason is not None and "flash_fwd_sm100_fp4" in reason
    assert _unmet_on_blackwell() is None


@pytest.fixture
def fa_kernel():
    """The kernel module, imported with each vendor import stubbed as absent."""
    name = "xfuser.core.attention.backends.flash_attn.kernel"
    with (
        mock.patch.dict(sys.modules),
        mock.patch.object(requirements, "_resolve_with_reason", return_value=(None, "stubbed")),
    ):
        sys.modules.pop(name, None)
        yield importlib.import_module(name)


def test_fp4_kernel_runs_with_tvm_ffi_enabled(fa_kernel):
    seen = []

    def fa4(q, k, v, **kwargs):
        seen.append(os.environ.get("CUTE_DSL_ENABLE_TVM_FFI"))
        return q, None

    query = torch.zeros(1, 2, 4, 8)
    with (
        mock.patch.dict(os.environ),
        mock.patch.object(fa_kernel, "FA4", fa4),
        mock.patch.object(fa_kernel, "QUANTIZE_QK_TO_FP4", lambda t: (t, None)),
    ):
        os.environ.pop("CUTE_DSL_ENABLE_TVM_FFI", None)
        fa_kernel.flash_4_fp4(query, query, query, AttnCall())

    assert seen == ["1"]
