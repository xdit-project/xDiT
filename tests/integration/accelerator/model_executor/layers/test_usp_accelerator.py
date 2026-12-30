import tempfile
import torch
import unittest
import pytest

from xfuser.core.attention import registry
from xfuser.core.attention.spec import AttentionBackendType
from xfuser.envs import PACKAGES_CHECKER, _is_hip
from xfuser.model_executor.layers import usp

from xfuser.core.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
    get_runtime_state,
    initialize_runtime_state,
)
from xfuser.core.distributed import runtime_state
from xfuser.core.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment

pytestmark = pytest.mark.accelerator


def _init_environment(test):
    # The rendezvous file is the group's store, so it stays until the group is destroyed. PyTorch's heartbeat
    # thread reads it about once a second, waits for a missing file until the store's timeout, and is joined when
    # the group is destroyed.
    rendezvous = tempfile.TemporaryDirectory(prefix="xdit-usp-")
    test.addCleanup(rendezvous.cleanup)
    # Runs before the directory's. A failure in setUp skips tearDown, and initialize_model_parallel refuses a second call.
    test.addCleanup(_shutdown_distributed)
    init_distributed_environment(
        rank=0,
        world_size=1,
        local_rank=0,
        distributed_init_method=f"file://{rendezvous.name}/init",
    )
    initialize_runtime_state()
    initialize_model_parallel(ring_degree=1, ulysses_degree=1)


def _shutdown_distributed():
    if torch.distributed.is_initialized():
        destroy_model_parallel()
        destroy_distributed_environment()
    runtime_state._RUNTIME = None


def _backend_unavailable(backend_name):
    """The registered backend's own arch and symbol requirements."""
    return registry.get(AttentionBackendType[backend_name]).unavailable()


class TestUSP(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("requires an accelerator")
        _init_environment(self)
        self.env_info = PACKAGES_CHECKER.get_packages_info()
        self.runtime_state = get_runtime_state()
        self.default_comparison_backend = "sdpa_flash"
        # Not a multiple of 128, so the comparison still hits the unaligned path.
        # A full-frame length makes this a ten-minute kernel launch on one rank.
        length = 257
        self.query = torch.randn(1, 24, length, 128, device="cuda", dtype=torch.bfloat16)
        self.key = torch.randn(1, 24, length, 128, device="cuda", dtype=torch.bfloat16)
        self.value = torch.randn(1, 24, length, 128, device="cuda", dtype=torch.bfloat16)

    def _run_usp_comparison(self, attention_backend):
        self.runtime_state.set_attention_backend(self.default_comparison_backend)
        fsdpa_results = usp.USP(self.query, self.key, self.value, dropout_p=0.0, is_causal=False)

        self.runtime_state.set_attention_backend(attention_backend)
        comparison_results = usp.USP(self.query, self.key, self.value, dropout_p=0.0, is_causal=False)

        result_diff = (fsdpa_results - comparison_results).abs().max()
        return result_diff

    def _run_ring_comparison(self, attention_backend):
        self.runtime_state.set_attention_backend(self.default_comparison_backend)
        attention_function = usp._get_attention_function()
        fsdpa_results = usp.ring_attn(
            attention_function, self.query, self.key, self.value, dropout_p=0.0, is_causal=False
        )

        self.runtime_state.set_attention_backend(attention_backend)
        attention_function = usp._get_attention_function()
        comparison_results = usp.ring_attn(
            attention_function, self.query, self.key, self.value, dropout_p=0.0, is_causal=False
        )

        result_diff = (fsdpa_results - comparison_results).abs().max()
        return result_diff

    @pytest.mark.nvidia
    def test_usp_flash_attn(self):
        """
        Verifies USP results with flash_attn are close to F.SDPA results
        """
        if not self.env_info["has_flash_attn"]:
            self.skipTest("flash_attn library is not available in the environment.")

        result_diff = self._run_usp_comparison("flash")

        self.assertLess(result_diff.item(), 0.2)

    @pytest.mark.nvidia
    def test_ring_attn_flash_attn(self):
        """
        Verifies ring_attn results with flash_attn are close to F.SDPA results

        Ring_attn function is called through the USP function when using ring attention, but that requires
        multi-GPU parallelization, which this test is not using. Therefore the function is called
        directly to test its output.
        """
        if not self.env_info["has_flash_attn"]:
            self.skipTest("flash_attn library is not available in the environment.")

        result_diff = self._run_ring_comparison("flash")

        self.assertLess(result_diff.item(), 0.2)

    @pytest.mark.rocm
    def test_usp_aiter(self):
        """
        Verifies USP results with aiter are close to F.SDPA results
        """
        reason = _backend_unavailable("AITER")
        if reason is not None:
            self.skipTest(reason)

        result_diff = self._run_usp_comparison("aiter")

        self.assertLess(result_diff.item(), 0.2)

    @pytest.mark.rocm
    def test_ring_attn_aiter(self):
        """
        Verifies ring_attn results with aiter are close to F.SDPA results
        """
        reason = _backend_unavailable("AITER")
        if reason is not None:
            self.skipTest(reason)

        result_diff = self._run_ring_comparison("aiter")

        self.assertLess(result_diff.item(), 0.2)

    @pytest.mark.nvidia
    def test_usp_cudnn(self):
        """
        Verifies USP results with cuDNN are close to F.SDPA results
        """
        if not torch.backends.cudnn.is_available() or _is_hip():
            self.skipTest("cuDNN is not available in the environment.")

        result_diff = self._run_usp_comparison("cudnn")

        self.assertLess(result_diff.item(), 0.2)

    @pytest.mark.nvidia
    def test_ring_cudnn(self):
        """
        Verifies ring_attn results with cuDNN are close to F.SDPA results
        """
        if not torch.backends.cudnn.is_available() or _is_hip():
            self.skipTest("cuDNN is not available in the environment.")

        result_diff = self._run_ring_comparison("cudnn")

        self.assertLess(result_diff.item(), 0.2)

    @pytest.mark.nvidia
    def test_usp_flash3(self):
        """
        Verifies USP results with FAv3 are close to F.SDPA results
        """
        if not self.env_info["has_flash_attn_3"]:
            self.skipTest("FAv3 library is not available in the environment.")

        result_diff = self._run_usp_comparison("flash_3")

        self.assertLess(result_diff.item(), 0.2)

    @pytest.mark.nvidia
    def test_ring_flash3(self):
        """
        Verifies ring_attn results with FAv3 are close to F.SDPA results
        """
        if not self.env_info["has_flash_attn_3"]:
            self.skipTest("FAv3 library is not available in the environment.")

        result_diff = self._run_ring_comparison("flash_3")

        self.assertLess(result_diff.item(), 0.2)

    @pytest.mark.nvidia
    def test_usp_flash4(self):
        """
        Verifies USP results with FAv4 are close to F.SDPA results
        """
        if not self.env_info["has_flash_attn_4"]:
            self.skipTest("FAv4 library is not available in the environment.")

        result_diff = self._run_usp_comparison("flash_4")

        self.assertLess(result_diff.item(), 0.2)
