"""Behavioral regression tests for the NPU guards.

Each test pins the device predicate at its module boundary and asserts the real
observable behavior a guard produces, so a refactor that drops any of these
guards fails here on the CPU CI host -- no Ascend NPU hardware is needed. The
probe is mocked; the value-domain rejections, arch fallbacks and step-marker
opt-outs are the externally observable behavior under test.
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


def test_ulysses_a2a_sdma_is_rejected_on_npu(npu_effective):
    # SDMA copy engines are ROCm-only; the NPU default stays on the hccl A2A collective.
    with pytest.raises(ValueError, match=r"--ulysses_a2a sdma .* not supported on NPU"):
        xFuserArgs(model="test", ulysses_a2a="sdma")


def test_device_arch_reports_no_arch_on_npu(monkeypatch):
    monkeypatch.setattr(requirements, "_is_npu", lambda: True)
    requirements._arch_of.cache_clear()
    try:
        assert requirements.device_arch() == ""
    finally:
        requirements._arch_of.cache_clear()


def test_gcn_arch_name_is_none_on_npu(npu_effective):
    from xfuser.model_executor.models.runner_models.loading import backend_capabilities

    assert backend_capabilities.gcn_arch_name() is None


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


# ---------------------------------------------------------------------------
# device routing (hadamard.prepare / broadcast_load / _timed)
#
# The default-off NPU path must actually enter the device work, and MUSA/MPS
# must keep the behaviour the base code had (a torch.cuda.is_available() gate is
# False on those hosts, so preparation is skipped and nothing is synchronised).
# These tests pin the module-boundary predicates so they run on a CPU CI host.
# ---------------------------------------------------------------------------


@pytest.fixture
def _fake_matrix_builder(monkeypatch):
    """Stub the vendor symbol so prepare() never needs AITER to be installed."""
    from xfuser.core.attention.numerics import hadamard

    monkeypatch.setattr(hadamard, "_create", lambda block_r, dtype: torch.eye(block_r, dtype=dtype))
    return hadamard


def _pin_device_name(monkeypatch, hadamard_or_meta, name):
    monkeypatch.setattr(hadamard_or_meta, "get_device_name", lambda: name)


def test_hadamard_prepare_builds_on_the_effective_npu_default_off(monkeypatch, _fake_matrix_builder):
    """With migration off, prepare() must still warm the matrix on the real npu
    device -- the E2E run only proves this indirectly, so assert the device here."""
    hadamard = _fake_matrix_builder
    built = []
    monkeypatch.setattr(hadamard, "get_device_name", lambda: "npu")
    monkeypatch.setattr(hadamard, "get_timing_module", lambda: mock.Mock(current_device=lambda: 2))
    monkeypatch.setattr(hadamard, "get_device", lambda idx: torch.device("cpu", idx))
    monkeypatch.setattr(hadamard, "matrix", lambda block_r, device_key: built.append((block_r, device_key)))

    hadamard.prepare(block_sizes=(128,))

    assert built == [(128, "cpu:2")]


@pytest.mark.parametrize("name", ["musa", "mps", "cpu"])
def test_hadamard_prepare_skips_non_cuda_npu_hosts(monkeypatch, _fake_matrix_builder, name):
    """MUSA/MPS/CPU previously returned before the device build (torch.cuda was
    not available there); they must not now enter a torch.cuda device call."""
    hadamard = _fake_matrix_builder
    monkeypatch.setattr(hadamard, "get_device_name", lambda: name)
    # The device-routing call would be torch.cuda.current_device() on these
    # hosts (get_timing_module() returns torch.cuda); fail loudly if reached.
    boom = mock.Mock(side_effect=AssertionError("entered a CUDA runtime path"))
    monkeypatch.setattr(hadamard, "get_timing_module", boom)
    monkeypatch.setattr(hadamard, "get_device", boom)
    monkeypatch.setattr(hadamard, "matrix", mock.Mock())

    hadamard.prepare(block_sizes=(128,))

    boom.assert_not_called()


def test_broadcast_load_offloads_buffers_on_the_effective_npu(monkeypatch):
    """The offload branch moves CPU buffers onto the device; on a default-off NPU
    host that branch used to be gated out by torch.cuda.is_available()."""
    from xfuser.model_executor.models.runner_models.loading import meta_load

    loader = object.__new__(meta_load.ModelLoader)
    loader._broadcast_load_component = lambda *args, **kwargs: None
    component = torch.nn.Module()
    component.register_buffer("scale", torch.ones(2))

    monkeypatch.setattr(meta_load, "get_device_name", lambda: "npu")
    monkeypatch.setattr(meta_load, "get_world_group", lambda: mock.Mock(local_rank=0))
    targets = []

    def _record_device(local_rank):
        targets.append(local_rank)
        return torch.device("cpu", local_rank)

    monkeypatch.setattr(meta_load, "get_device", _record_device)

    loader.broadcast_load(component, "text_encoder", offload=True)

    assert targets == [0]


@pytest.mark.parametrize("name", ["musa", "mps", "cpu"])
def test_broadcast_load_keeps_buffers_put_on_non_cuda_npu_hosts(monkeypatch, name):
    """MUSA/MPS/CPU kept buffers on CPU before (torch.cuda was unavailable); the
    effective-device gate must preserve that instead of moving them."""
    from xfuser.model_executor.models.runner_models.loading import meta_load

    loader = object.__new__(meta_load.ModelLoader)
    loader._broadcast_load_component = lambda *args, **kwargs: None
    component = torch.nn.Module()
    component.register_buffer("scale", torch.ones(2))

    monkeypatch.setattr(meta_load, "get_device_name", lambda: name)
    boom = mock.Mock(side_effect=AssertionError("offloaded on a non-CUDA/NPU host"))
    monkeypatch.setattr(meta_load, "get_world_group", boom)
    monkeypatch.setattr(meta_load, "get_device", boom)

    loader.broadcast_load(component, "text_encoder", offload=True)

    boom.assert_not_called()


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_timed_synchronises_the_effective_timing_module(monkeypatch, device_type):
    """_timed syncs via get_timing_module(), which matches the device type: cuda
    for a cuda device and torch.npu for an npu device."""
    import types

    from xfuser.model_executor.models.runner_models.loading import meta_load

    filler = object.__new__(meta_load._BlockwiseDiskFiller)
    # _timed wraps self.device in torch.device(); make that an identity call and
    # hand it a fake device whose .type drives the gate, so no real MUSA/MPS
    # device has to exist on the test host.
    monkeypatch.setattr(meta_load.torch, "device", lambda d=None, *a, **k: d)
    filler.device = types.SimpleNamespace(type=device_type)
    sync = mock.Mock()
    timing = mock.Mock(synchronize=sync)
    monkeypatch.setattr(meta_load, "get_timing_module", lambda: timing)
    monkeypatch.setattr(meta_load, "_fill_phase_timing_enabled", lambda: True)

    with filler._timed("read"):
        pass

    assert sync.call_count == 1
    assert sync.call_args.args[0].type == device_type


@pytest.mark.parametrize("device_type", ["musa", "mps"])
def test_timed_does_not_synchronise_musa_or_mps(monkeypatch, device_type):
    """MUSA/MPS were never synchronised in _timed; the new routing must not start
    syncing them (get_timing_module() would hand back torch.cuda for them)."""
    import types

    from xfuser.model_executor.models.runner_models.loading import meta_load

    filler = object.__new__(meta_load._BlockwiseDiskFiller)
    monkeypatch.setattr(meta_load.torch, "device", lambda d=None, *a, **k: d)
    filler.device = types.SimpleNamespace(type=device_type)
    sync = mock.Mock()
    monkeypatch.setattr(meta_load, "get_timing_module", lambda: mock.Mock(synchronize=sync))
    monkeypatch.setattr(meta_load, "_fill_phase_timing_enabled", lambda: True)

    with filler._timed("read"):
        pass

    sync.assert_not_called()
