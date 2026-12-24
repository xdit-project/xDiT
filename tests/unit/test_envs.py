import os
import sys
import tomllib
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from xfuser import envs
from xfuser.compat import declared_floor

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _metadata_of_this_tree():
    """The requirements installing this source tree would give xfuser's metadata."""
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    requirements = list(project["dependencies"])
    for extra, entries in project["optional-dependencies"].items():
        requirements += [f'{entry}; extra == "{extra}"' for entry in entries]
    return requirements


# get_device checks torch.version.cuda and torch.version.hip. Patch those checks directly so each
# test is independent of the PyTorch build used to run it.


class TestEnvs(unittest.TestCase):
    @patch("xfuser.envs._is_hip", return_value=False)
    @patch("xfuser.envs._is_cuda", return_value=True)
    def test_get_device_cuda(self, mock_is_cuda, mock_is_hip):
        device = envs.get_device(0)
        self.assertEqual(device.type, "cuda")
        self.assertEqual(device.index, 0)
        device_name = envs.get_device_name()
        self.assertEqual(device_name, "cuda")

    @patch("xfuser.envs._is_npu", return_value=False)
    @patch("xfuser.envs._is_musa", return_value=False)
    @patch("xfuser.envs._is_mps", return_value=False)
    @patch("torch.cuda.is_available", return_value=False)
    def test_gpu_build_without_visible_gpu_uses_cpu(self, mock_is_available, mock_is_mps, mock_is_musa, mock_is_npu):
        for cuda_version, hip_version in [("13.0", None), (None, "7.0")]:
            with (
                self.subTest(cuda=cuda_version, hip=hip_version),
                patch("torch.version.cuda", cuda_version),
                patch("torch.version.hip", hip_version),
            ):
                self.assertFalse(envs._is_cuda())
                self.assertFalse(envs._is_hip())
                self.assertEqual(envs.get_device(0).type, "cpu")
                self.assertEqual(envs.get_device_name(), "cpu")

    @patch("xfuser.envs._is_hip", return_value=False)
    @patch("xfuser.envs._is_cuda", return_value=False)
    @patch("xfuser.envs._is_mps", return_value=True)
    def test_get_device_mps(self, mock_is_mps, mock_is_cuda, mock_is_hip):
        device = envs.get_device(0)
        self.assertEqual(device.type, "mps")
        device_name = envs.get_device_name()
        self.assertEqual(device_name, "mps")
        # test that getting CUDA_VERSION does not raise an error
        cuda_version = envs.CUDA_VERSION
        self.assertIsNotNone(cuda_version)

    @patch("xfuser.envs._is_hip", return_value=False)
    @patch("xfuser.envs._is_cuda", return_value=False)
    @patch("xfuser.envs._is_mps", return_value=False)
    @patch("xfuser.envs._is_musa", return_value=False)
    @patch("xfuser.envs._is_npu", return_value=False)
    def test_get_device_cpu(self, mock_is_npu, mock_is_musa, mock_is_mps, mock_is_cuda, mock_is_hip):
        device = envs.get_device(0)
        self.assertEqual(device.type, "cpu")
        device_name = envs.get_device_name()
        self.assertEqual(device_name, "cpu")

    def test_automigration_defaults_to_off(self):
        # The torch.cuda.* -> torch.npu.* auto-migration is opt-in: without
        # XDIT_NPU_AUTOMIGRATION set, a dual CUDA+NPU host keeps CUDA semantics.
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(envs.XDIT_NPU_AUTOMIGRATION, "0")
            self.assertFalse(envs._automigration_opt_in())

    def test_automigration_requires_the_exact_value_one(self):
        # Only the literal "1" opts in; a falsy or ambiguous value ("0", "false",
        # "on", "TRUE") must not enable the process-wide alias.
        for value in ("", "0", "false", "no", "off", "on", "TRUE", "2"):
            with patch.dict(os.environ, {"XDIT_NPU_AUTOMIGRATION": value}, clear=True):
                self.assertFalse(
                    envs._automigration_opt_in(),
                    f"value {value!r} must not opt in",
                )
        with patch.dict(os.environ, {"XDIT_NPU_AUTOMIGRATION": "1"}, clear=True):
            self.assertTrue(envs._automigration_opt_in())

    def test_install_npu_automigration_default_off_never_probes_npu(self):
        # A default-off import must not touch the NPU runtime: the probe below
        # would raise if called, and a clean opt-out returns False without it.
        def boom():
            raise AssertionError("NPU runtime probed while migration is off")

        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(envs, "_automigration_opt_in", return_value=False),
            # create=True so the test also runs on a CPU torch without torch_npu,
            # where torch has no ``npu`` attribute to patch.
            patch.object(envs.torch, "npu", types.SimpleNamespace(is_available=boom), create=True),
        ):
            self.assertFalse(envs._install_npu_automigration())

    def test_install_npu_automigration_import_failure_raises_clear_error(self):
        # Explicit opt-in on an NPU-capable host whose transfer_to_npu cannot be
        # imported must fail loudly rather than silently leave _cuda_aliased stale.
        # Patch sys.modules with a torch_npu.contrib that lacks transfer_to_npu, so
        # the import raises without ever loading (or aliasing via) the real module.
        fake_torch_npu = types.ModuleType("torch_npu")
        fake_torch_npu.contrib = types.ModuleType("torch_npu.contrib")
        fake_torch_npu.contrib.transfer_to_npu = None  # attribute must be absent
        del fake_torch_npu.contrib.transfer_to_npu
        fake_torch_npu.contrib.__path__ = []
        fake_torch_npu.__path__ = []

        with (
            patch.dict(os.environ, {"XDIT_NPU_AUTOMIGRATION": "1"}, clear=True),
            patch.object(envs, "_automigration_opt_in", return_value=True),
            patch.object(
                envs.torch,
                "npu",
                types.SimpleNamespace(is_available=lambda: True),
                create=True,
            ),
            patch.dict(
                sys.modules,
                {"torch_npu": fake_torch_npu, "torch_npu.contrib": fake_torch_npu.contrib},
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "transfer_to_npu"):
                envs._install_npu_automigration()

    def test_is_npu_false_on_a_dual_host_running_cuda(self):
        # A host with both CUDA and NPU visible, migration off, runs on CUDA:
        # NPU is not the effective device, so GPU-only guards must not fire.
        with (
            patch("xfuser.envs._npu_runtime_available", return_value=True),
            patch("xfuser.envs._is_cuda", return_value=True),
            patch("xfuser.envs._is_hip", return_value=False),
            patch("xfuser.envs._is_musa", return_value=False),
            patch("xfuser.envs._is_mps", return_value=False),
        ):
            self.assertFalse(envs._is_npu())
            self.assertEqual(envs.get_device(2).type, "cuda")
            self.assertEqual(envs.get_platform(), "cuda")

    def test_is_npu_true_on_a_pure_npu_host(self):
        # No CUDA/ROCm/MUSA/MPS visible: NPU is the effective device even when
        # the alias is off (device selection independent of automigration).
        with (
            patch("xfuser.envs._npu_runtime_available", return_value=True),
            patch("xfuser.envs._is_cuda", return_value=False),
            patch("xfuser.envs._is_hip", return_value=False),
            patch("xfuser.envs._is_musa", return_value=False),
            patch("xfuser.envs._is_mps", return_value=False),
        ):
            self.assertTrue(envs._is_npu())
            # get_device_name() reports the effective device without building a
            # torch.device("npu", ...), which raises on a CPU torch with no npu.
            self.assertEqual(envs.get_device_name(), "npu")
            self.assertEqual(envs.get_platform(), "npu")

    def test_get_device_musa(self):
        # This torch build has no musa device type, so get_device on musa must
        # not raise on the device-name path and get_device_name must report musa.
        with (
            patch("xfuser.envs._is_npu", return_value=False),
            patch("xfuser.envs._is_musa", return_value=True),
            patch("xfuser.envs._is_cuda", return_value=False),
            patch("xfuser.envs._is_hip", return_value=False),
            patch("xfuser.envs._is_mps", return_value=False),
        ):
            self.assertEqual(envs.get_device_name(), "musa")
            self.assertEqual(envs.get_platform(), "musa")

    def test_get_device_npu_nonzero_local_rank(self):
        with (
            patch("xfuser.envs._is_npu", return_value=True),
            patch("xfuser.envs._is_cuda", return_value=False),
            patch("xfuser.envs._is_hip", return_value=False),
            patch("xfuser.envs._is_musa", return_value=False),
            patch("xfuser.envs._is_mps", return_value=False),
        ):
            # Avoid torch.device("npu", N) on a CPU torch with no npu type: the
            # name check proves the npu branch is taken. Guard the index check
            # on a host that can actually build the device.
            self.assertEqual(envs.get_device_name(), "npu")
            if hasattr(envs.torch, "npu"):
                self.assertEqual(envs.get_device(4).index, 4)

    def test_get_timing_module_follows_the_effective_device(self):
        # On a CPU torch with no torch_npu there is no torch.npu to assert
        # against, and _npu_is_effective() would be False in production; guard
        # the npu identity check on the attribute, keep the cuda branch always.
        if hasattr(envs.torch, "npu"):
            with (
                patch("xfuser.envs._is_npu", return_value=True),
                patch("xfuser.envs._is_cuda", return_value=False),
                patch("xfuser.envs._is_hip", return_value=False),
                patch("xfuser.envs._is_musa", return_value=False),
                patch("xfuser.envs._is_mps", return_value=False),
            ):
                self.assertIs(envs.get_timing_module(), envs.torch.npu)
        with (
            patch("xfuser.envs._is_npu", return_value=False),
            patch("xfuser.envs._is_cuda", return_value=True),
            patch("xfuser.envs._is_hip", return_value=False),
            patch("xfuser.envs._is_musa", return_value=False),
            patch("xfuser.envs._is_mps", return_value=False),
        ):
            self.assertIs(envs.get_timing_module(), envs.torch.cuda)


class TestFlashAttnFloor(unittest.TestCase):
    """flash_attn before 2.7.0 takes ``window_size`` where yunchang passes
    ``window_size_left``/``window_size_right``, so ring attention raises a TypeError (#547)."""

    def _flash_attn_usable(self, version):
        flash_attn = types.ModuleType("flash_attn")
        flash_attn.__version__ = version
        flash_attn.flash_attn_func = lambda *args, **kwargs: None
        checker = object.__new__(envs.PackagesEnvChecker)
        # declared_floor caches what it read; read it again under the patch and after.
        declared_floor.cache_clear()
        self.addCleanup(declared_floor.cache_clear)
        with (
            patch.dict(sys.modules, {"flash_attn": flash_attn}),
            # Read the floor this tree declares, whether or not xfuser is installed.
            patch("importlib.metadata.requires", return_value=_metadata_of_this_tree()),
            patch("xfuser.envs._is_npu", return_value=False),
            patch("xfuser.envs._is_musa", return_value=False),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_name", return_value="NVIDIA H100"),
        ):
            return checker.check_flash_attn()

    def test_release_with_split_window_size_is_used(self):
        self.assertTrue(self._flash_attn_usable("2.7.0"))

    def test_release_with_tuple_window_size_is_not_used(self):
        self.assertFalse(self._flash_attn_usable("2.6.3"))


class TestPackagesInfoIsLazy(unittest.TestCase):
    """Some package checks query the device, which initializes the GPU runtime.

    Modules keep the package info from import, so a check must run only when a
    caller reads its key (#1036).
    """

    def _packages_info(self):
        checker = object.__new__(envs.PackagesEnvChecker)
        checker.initialize()
        return checker.get_packages_info()

    def test_a_check_runs_once_when_a_caller_first_reads_its_key(self):
        with patch.object(envs.PackagesEnvChecker, "check_aiter", autospec=True, return_value=True) as check:
            info = self._packages_info()
            self.assertIn("has_aiter", info)
            check.assert_not_called()

            self.assertTrue(info["has_aiter"])
            self.assertTrue(info.get("has_aiter"))
        check.assert_called_once()

    def test_a_set_value_replaces_the_check(self):
        with patch.object(envs.PackagesEnvChecker, "check_flash_attn", autospec=True) as check:
            info = self._packages_info()
            info.update(has_flash_attn=False)

            self.assertFalse(info["has_flash_attn"])
        check.assert_not_called()

    def test_an_unknown_key_is_missing(self):
        info = self._packages_info()
        self.assertNotIn("has_unknown", info)
        self.assertIsNone(info.get("has_unknown"))


class TestIsNpuHardening(unittest.TestCase):
    """The NPU probes never raise, whatever torch_npu/CANN reports."""

    def _npu_host(self, is_available):
        return types.SimpleNamespace(npu=types.SimpleNamespace(is_available=is_available))

    def test_npu_available_returns_true(self):
        with patch("xfuser.envs.torch", self._npu_host(lambda: True)):
            self.assertTrue(envs._npu_runtime_available())

    def test_npu_unavailable_returns_false(self):
        with patch("xfuser.envs.torch", self._npu_host(lambda: False)):
            self.assertFalse(envs._npu_runtime_available())

    def test_no_npu_attribute_returns_false(self):
        with patch("xfuser.envs.torch", types.SimpleNamespace()):
            self.assertFalse(envs._npu_runtime_available())

    def test_is_available_raising_is_hardened_to_false(self):
        def boom():
            raise RuntimeError("CANN/ACL init failed")

        with patch("xfuser.envs.torch", self._npu_host(boom)):
            self.assertFalse(envs._npu_runtime_available())

    def test_is_npu_is_effective_narrowing(self):
        # _is_npu() is the composite "NPU is the effective device" predicate:
        # runtime availability minus hosts on which a preferred GPU is effective.
        with (
            patch("xfuser.envs._npu_runtime_available", return_value=True),
            patch("xfuser.envs._is_cuda", return_value=False),
            patch("xfuser.envs._is_hip", return_value=False),
            patch("xfuser.envs._is_musa", return_value=False),
            patch("xfuser.envs._is_mps", return_value=False),
        ):
            self.assertTrue(envs._is_npu())
        with (
            patch("xfuser.envs._npu_runtime_available", return_value=True),
            patch("xfuser.envs._is_cuda", return_value=True),
            patch("xfuser.envs._is_hip", return_value=False),
            patch("xfuser.envs._is_musa", return_value=False),
            patch("xfuser.envs._is_mps", return_value=False),
        ):
            self.assertFalse(envs._is_npu())

    def test_cuda_not_preempted_when_alias_inactive(self):
        # With the transfer_to_npu alias inactive, a CUDA build keeps its CUDA
        # semantics: NPU runtime presence alone must not preempt CUDA (a dual
        # CUDA+NPU host that opted out of automigration keeps CUDA).
        with patch("xfuser.envs._cuda_aliased", False):
            with patch("xfuser.envs._npu_runtime_available", return_value=True):
                with (
                    patch("torch.version.cuda", "13.0"),
                    patch("torch.cuda.is_available", return_value=True),
                ):
                    self.assertTrue(envs._is_cuda())

    def test_cuda_preempted_only_while_alias_active(self):
        # While the transfer_to_npu alias is active, torch.cuda.is_available()
        # reports the NPU backend, so the CUDA probe must not treat it as a GPU.
        with patch("xfuser.envs._cuda_aliased", True):
            with (
                patch("torch.version.cuda", "13.0"),
                patch("torch.cuda.is_available", return_value=True),
            ):
                self.assertFalse(envs._is_cuda())

    def test_hip_not_preempted_when_alias_inactive(self):
        # A ROCm build with the alias inactive keeps its ROCm semantics: NPU
        # runtime presence alone must not preempt ROCm (a dual ROCm+NPU host that
        # opted out of automigration keeps ROCm).
        with patch("xfuser.envs._cuda_aliased", False):
            with patch("xfuser.envs._npu_runtime_available", return_value=True):
                with (
                    patch("torch.version.hip", "7.0"),
                    patch("torch.cuda.is_available", return_value=True),
                ):
                    self.assertTrue(envs._is_hip())

    def test_hip_preempted_only_while_alias_active(self):
        # While the transfer_to_npu alias is active, torch.cuda.is_available()
        # reports the NPU backend, so the HIP probe must not treat it as a GPU.
        with patch("xfuser.envs._cuda_aliased", True):
            with (
                patch("torch.version.hip", "7.0"),
                patch("torch.cuda.is_available", return_value=True),
            ):
                self.assertFalse(envs._is_hip())


if __name__ == "__main__":
    unittest.main()
