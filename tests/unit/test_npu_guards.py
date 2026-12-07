"""Behavioral regression tests for the NPU guards (PR #1098, review R5).

Each test pins the device predicate at its module boundary and asserts the real
observable behavior a guard produces, so a refactor that drops any of these
guards fails here on the CPU CI host -- no Ascend NPU hardware is needed. The
probe is mocked; the value-domain rejections, arch fallbacks and step-marker
opt-outs are the externally observable behavior the PR adds.
"""

from unittest import mock

import pytest
import torch

from xfuser.config.args import xFuserArgs
from xfuser.core.attention import requirements


@pytest.fixture
def npu_effective(monkeypatch):
    """Simulate an Ascend NPU as the effective device (single predicate)."""
    import xfuser.envs as envs

    monkeypatch.setattr(envs, "_is_npu", lambda: True)


def test_use_onediff_is_rejected_on_npu(npu_effective):
    with pytest.raises(ValueError, match=r"--use_onediff .* not supported on NPU"):
        xFuserArgs(model="test", use_onediff=True)


def test_attention_a2a_is_rejected_on_npu(npu_effective):
    with pytest.raises(ValueError, match=r"--attention_a2a is not enabled on NPU"):
        xFuserArgs(model="test", attention_a2a="auto")


def test_pipefusion_cache_method_is_rejected_on_npu(npu_effective):
    with pytest.raises(ValueError, match=r"--cache_method pipefusion is not available on NPU"):
        xFuserArgs(model="test", cache_method="pipefusion")


def test_device_arch_reports_no_arch_on_npu(npu_effective):
    requirements._arch_of.cache_clear()
    try:
        assert requirements.device_arch() == ""
    finally:
        requirements._arch_of.cache_clear()


def test_gcn_arch_name_is_none_on_npu(npu_effective):
    from xfuser.model_executor.models.runner_models.loading import format_backends

    assert format_backends._gcn_arch_name() is None


def test_cuda_capability_treats_none_capability_as_unmet():
    # The transfer_to_npu alias hands back torch.npu's capability, which is
    # None; the gate must report unmet so capability-gated backends fall back.
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=None),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
    ):
        reason = requirements.CUDA_CAPABILITY((8, 9)).unmet()
    assert reason is not None
    assert "unavailable on this device" in reason


def test_vae_memory_layout_falls_back_to_contiguous_on_npu(monkeypatch):
    from xfuser.model_executor.models.runner_models import vae_manager

    # vae_manager imports _is_npu at module scope, so pin that binding.
    monkeypatch.setattr(vae_manager, "_is_npu", lambda: True)

    class _TinyVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(2, 4, 3)
            self.decode = lambda *args, **kwargs: None

    vae = _TinyVAE()
    manager = object.__new__(vae_manager.VAEManager)
    manager._convert_one_vae_to_channels_last(vae)

    assert vae.conv.weight.is_contiguous(memory_format=torch.contiguous_format)
    assert not getattr(vae, "_xfuser_decode_channels_last", False)


def test_cudagraph_step_marker_is_not_registered_on_npu(monkeypatch):
    from xfuser.model_executor.models.runner_models import base_model

    # base_model imports _is_npu at module scope, so pin that binding.
    monkeypatch.setattr(base_model, "_is_npu", lambda: True)

    class _Runner(base_model.xFuserModel):
        def _load_model(self):
            return None

        def _run_pipe(self, *args, **kwargs):
            return None

    component = torch.nn.Linear(2, 2)

    # The NPU branch returns before it touches self, so an unbound call with a
    # placeholder receiver exercises the marker decision without building a
    # full runner.
    _Runner._mark_cudagraph_steps(None, component)

    assert not getattr(component, "_xfuser_marks_cudagraph_steps", False)
    assert not component._forward_pre_hooks


def test_mixed_device_cuda_effective_does_not_trigger_npu_limits(monkeypatch):
    """A dual CUDA+NPU host running CUDA keeps the GPU value domain: NPU runtime
    presence alone must not reject onediff / pipefusion cache / attention_a2a."""
    import xfuser.envs as envs

    with (
        mock.patch.object(envs, "_npu_runtime_available", return_value=True),
        mock.patch.object(envs, "_is_cuda", return_value=True),
        mock.patch.object(envs, "_is_hip", return_value=False),
        mock.patch.object(envs, "_is_musa", return_value=False),
        mock.patch.object(envs, "_is_mps", return_value=False),
    ):
        assert not envs._is_npu()
        assert xFuserArgs(model="test", use_onediff=True).use_onediff is True
        assert (
            xFuserArgs(
                model="test",
                cache_method="pipefusion",
                pipefusion_parallel_degree=2,
            ).cache_method
            == "pipefusion"
        )
        assert (
            xFuserArgs(
                model="test",
                attention_a2a="e4m3-e4m3",
                attention_backend="aiter_fp8",
                ulysses_degree=2,
            ).attention_a2a
            == "e4m3-e4m3"
        )


def test_platform_and_device_agree_on_an_effective_npu(npu_effective):
    requirements._platform.cache_clear()
    try:
        assert requirements._platform() == "npu"
        assert "found npu" in requirements.PLATFORM("cuda").unmet()
    finally:
        requirements._platform.cache_clear()
