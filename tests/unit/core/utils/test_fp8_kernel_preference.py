"""FP8 kernel preference: torchao's ``_scaled_mm`` path from Hopper up, AUTO elsewhere."""

import pytest
import torch

pytest.importorskip("torchao", reason="torchao provides KernelPreference")
from torchao.quantization.quantize_.common import KernelPreference

from xfuser.core.utils import runner_utils


def _select(monkeypatch, *, capability, cuda_available=True, is_cuda=True):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: capability)
    monkeypatch.setattr(runner_utils, "_is_cuda", lambda: is_cuda)
    return runner_utils._get_fp8_kernel_preference()


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (8, 9)])
def test_pre_hopper_cuda_keeps_auto(monkeypatch, capability):
    assert _select(monkeypatch, capability=capability) == KernelPreference.AUTO


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (10, 3), (12, 0)])
def test_hopper_and_newer_cuda_forces_torch(monkeypatch, capability):
    assert _select(monkeypatch, capability=capability) == KernelPreference.TORCH


@pytest.mark.parametrize("capability", [(9, 4), (9, 5), (10, 0)])
def test_non_cuda_runtime_keeps_auto(monkeypatch, capability):
    """ROCm reports ``torch.cuda`` capabilities too; they must not select the NVIDIA kernel."""
    assert _select(monkeypatch, capability=capability, is_cuda=False) == KernelPreference.AUTO


def test_no_device_keeps_auto(monkeypatch):
    assert _select(monkeypatch, capability=(9, 0), cuda_available=False) == KernelPreference.AUTO
