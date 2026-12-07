import os
import torch

# NPU auto-migration: when torch_npu is installed, globally map torch.cuda.* ->
# torch.npu.* (synchronize / empty_cache / Stream / Event / memory_* /
# current_device / device_count / pin_memory / device-generating torch functions ...),
# so the whole library's mechanical torch.cuda.* call sites run on NPU untouched.
# This is a guarded conditional import: on CUDA/CPU hosts without torch_npu it is a
# no-op, and the GPU code path runs byte-for-byte unchanged (CUDA-protection rule).
# It must be imported before any other module touches torch device APIs, hence the
# position at the very top of envs (the first device-probing module the library
# imports).
#
# Dual gate: activate the auto-migration only when it is opted in with the exact
# value "1" (XDIT_NPU_AUTOMIGRATION=1) AND torch_npu is importable AND an NPU
# device is actually present. A host that sets the variable to anything other
# than "1" (e.g. "false", "0", or unset), that has torch_npu installed but no
# NPU hardware (torch.npu.is_available() is False), or that did not opt in keeps
# its original device semantics untouched instead of being mis-mapped to a
# non-existent npu backend.
#
# Opt-in and default-off: the migration is on only for the exact value "1". A
# host that has both CUDA cards and torch_npu therefore keeps its original CUDA
# semantics by default instead of silently preferring NPU. A default-off host
# never probes the NPU runtime at import time (torch.npu.is_available() runs
# only after an explicit opt-in), so importing xfuser on a CUDA/CPU host does not
# initialise a CANN/ACL runtime it is not going to use.
#
# Device *selection* (get_device / get_torch_distributed_backend / get_platform)
# is independent of the alias: it reflects NPU runtime availability whether or
# not auto-migration is opted in, so an NPU-only host is still selected as NPU
# (npu / hccl) even though the process-wide alias is off by default. `_is_npu()`
# is the single "NPU is the effective device" predicate: it is
# `_npu_runtime_available()` minus hosts on which a GPU get_device prefers is
# effective, so a dual CUDA+NPU host running CUDA keeps its GPU path.


def _automigration_opt_in() -> bool:
    """Whether the cuda->npu auto-migration is explicitly requested.

    Only the exact value ``"1"`` opts in; ``"false"``/``"0"``/unset keep the
    process on its original device semantics. A default-off host never probes
    the NPU runtime at import time (see ``_install_npu_automigration``).
    """
    return os.environ.get("XDIT_NPU_AUTOMIGRATION", "0") == "1"


def _npu_runtime_available() -> bool:
    """Whether an Ascend NPU runtime is importable, present and usable.

    Runtime availability, independent of the opt-in migration alias: with
    ``XDIT_NPU_AUTOMIGRATION=0`` an NPU host is still an NPU host and must
    select ``npu`` / ``hccl``; it simply does not globally alias
    ``torch.cuda.*`` -> ``torch.npu.*``. This is the probe ``_is_npu()``
    consults; it never raises whatever torch_npu/CANN reports.
    """
    try:
        return bool(hasattr(torch, "npu") and torch.npu.is_available())
    except Exception:
        # torch_npu importable but CANN/ACL init raised (version mismatch,
        # missing runtime): behave as no NPU rather than crashing callers.
        return False


def _install_npu_automigration() -> bool:
    """Install the process-wide cuda->npu alias when opted in and possible.

    Returns True only when the alias was actually installed, so ``_cuda_aliased``
    can never disagree with the real migration state. Probes the NPU runtime only
    after an explicit opt-in (a default-off host keeps CUDA semantics untouched
    and never initialises CANN/ACL at import). An opt-in whose transfer_to_npu
    cannot be imported raises a clear error instead of silently proceeding with a
    stale ``_cuda_aliased``.
    """
    if not _automigration_opt_in():
        return False
    if not _npu_runtime_available():
        return False
    try:
        from torch_npu.contrib import transfer_to_npu  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "XDIT_NPU_AUTOMIGRATION=1 was set but torch_npu.contrib.transfer_to_npu "
            "could not be imported; install a torch_npu build that provides it, or "
            "unset XDIT_NPU_AUTOMIGRATION."
        ) from exc
    return True


_cuda_aliased = _install_npu_automigration()

import diffusers  # noqa: E402
from collections.abc import MutableMapping  # noqa: E402
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional  # noqa: E402
from packaging import version  # noqa: E402

try:
    import torch_musa
except ModuleNotFoundError:
    pass

from xfuser.compat import declared_floor, version_at_least  # noqa: E402
from xfuser.logger import init_logger  # noqa: E402

logger = init_logger(__name__)

if TYPE_CHECKING:
    MASTER_ADDR: str = ""
    MASTER_PORT: Optional[int] = None
    CUDA_HOME: Optional[str] = None
    LOCAL_RANK: int = 0
    CUDA_VISIBLE_DEVICES: Optional[str] = None
    XDIT_LOGGING_LEVEL: str = "INFO"
    CUDA_VERSION: version.Version
    TORCH_VERSION: version.Version


environment_variables: Dict[str, Callable[[], Any]] = {
    # ================== Runtime Env Vars ==================
    # used in distributed environment to determine the master address
    "MASTER_ADDR": lambda: os.getenv("MASTER_ADDR", ""),
    # used in distributed environment to manually set the communication port
    "MASTER_PORT": lambda: int(os.getenv("MASTER_PORT", "0")) if "MASTER_PORT" in os.environ else None,
    # path to cudatoolkit home directory, under which should be bin, include,
    # and lib directories.
    "CUDA_HOME": lambda: os.environ.get("CUDA_HOME", None),
    # local rank of the process in the distributed setting, used to determine
    # the GPU device id
    "LOCAL_RANK": lambda: int(os.environ.get("LOCAL_RANK", "0")),
    # used to control the visible devices in the distributed setting
    "CUDA_VISIBLE_DEVICES": lambda: os.environ.get("CUDA_VISIBLE_DEVICES", None),
    # this is used for configuring the default logging level
    "XDIT_LOGGING_LEVEL": lambda: os.getenv("XDIT_LOGGING_LEVEL", "INFO"),
    # opt in to the torch.cuda.* -> torch.npu.* auto-migration (off by default;
    # set to 1 to migrate torch.cuda.* call sites to an available NPU device)
    "XDIT_NPU_AUTOMIGRATION": lambda: os.environ.get("XDIT_NPU_AUTOMIGRATION", "0"),
    # this is used to set the static scale for AITER FP8 attention when descale vectors are used
    "AITER_FP8_STATIC_SCALE_WITH_DESCALE": lambda: os.environ.get("XFUSER_AITER_FP8_STATIC_SCALE_WITH_DESCALE", None),
    "AITER_SAGE_V2_BLOCK_R": lambda: os.environ.get("XFUSER_AITER_SAGE_V2_BLOCK_R", "128"),
    "XDIT_FBCACHE_THRESH": lambda: os.environ.get("XDIT_FBCACHE_THRESH", None),
    # opt-in breakdown of where a memory-efficient fill spends its time. Off by default because an
    # honest breakdown has to synchronise at each phase boundary, and that serialises a fill which
    # otherwise overlaps its reads, broadcasts and sharding: measured 2.3x slower with it on.
    "XDIT_FILL_PHASE_TIMING": lambda: os.environ.get("XDIT_FILL_PHASE_TIMING", "0"),
    # How many checkpoint shards a memory-efficient fill may hold in page cache, which is the read
    # speed against host cache trade. Streaming a shard in before mmap-reading it makes the read
    # bandwidth-bound rather than fault-bound (measured 0.62 -> 3.21 GB/s on local NVMe).
    #   0 - never stream; the read faults its way through mmap.
    #   1 - stream the shard about to be read, then consume it.
    #   2 - also stream the next shard while consuming this one, hiding that stream under the
    #       quantise and broadcast work, at the cost of a second shard resident.
    # These are reclaimable file-backed pages that the fill drops as it finishes each shard.
    "XDIT_WARM_SHARDS": lambda: os.environ.get("XDIT_WARM_SHARDS", "2"),
    # SDMA transport (xfuser/core/distributed/sdma): a prebuilt library to load instead of building
    # transport.hip on first use; how long a flag wait may take before the process aborts with a log
    # of what was missing; and whether to run on GPU architectures the transport is not validated on.
    "XDIT_SDMA_LIB": lambda: os.environ.get("XDIT_SDMA_LIB", ""),
    "XDIT_SDMA_WAIT_S": lambda: os.environ.get("XDIT_SDMA_WAIT_S", "30"),
    "XDIT_SDMA_ALLOW_UNTESTED": lambda: os.environ.get("XDIT_SDMA_ALLOW_UNTESTED", "0"),
}


def _is_hip():
    # A ROCm or CUDA build of torch can run with no visible GPU.
    # Gate on the migration alias rather than on _is_npu(): only while the
    # transfer_to_npu alias is active does torch.cuda.is_available() lie (report
    # True for NPU). Without the alias the ROCm probe is truthful, so a ROCm
    # build that also has torch_npu keeps its ROCm semantics when the user opted
    # out of automigration (no NPU preemption).
    return torch.version.hip is not None and torch.cuda.is_available() and not _cuda_aliased


def _is_cuda():
    # Gate on the migration alias rather than on _is_npu(): only while the
    # transfer_to_npu alias is active does torch.cuda.is_available() lie (report
    # True for NPU). Without the alias the CUDA probe is truthful, so a CUDA
    # build that also has torch_npu keeps its CUDA semantics when the user opted
    # out of automigration (no NPU preemption).
    return torch.version.cuda is not None and torch.cuda.is_available() and not _cuda_aliased


def _is_musa():
    try:
        if hasattr(torch, "musa") and torch.musa.is_available():
            return True
    except ModuleNotFoundError:
        return False


def _is_mps():
    return torch.backends.mps.is_available()


def _is_npu() -> bool:
    """Whether NPU is the device this process will actually run on.

    One predicate for the whole library. ``_npu_runtime_available()`` answers
    "an NPU runtime is reachable"; ``_is_npu()`` narrows it to "NPU is the
    device this process runs on" by excluding hosts on which a GPU that
    ``get_device`` prefers is effective (CUDA/ROCm/MUSA/MPS). Guards that
    narrow GPU-only behaviour (arch probes, value-domain rejections,
    torch.compile/CUDA-graph opt-outs) key on this single predicate, so a dual
    CUDA+NPU host running CUDA keeps its GPU path. It matches
    ``get_device()``'s ordering: an accelerator that ``get_device`` prefers
    over NPU makes NPU non-effective.
    """
    return _npu_runtime_available() and not (_is_cuda() or _is_hip() or _is_musa() or _is_mps())


def get_timing_module():
    """The torch submodule whose Event/synchronize time the effective device.

    On an effective NPU host, ``torch.cuda.Event`` is a dummy on a CPU-only
    build and ``torch.npu.Event`` is the real one; a default-off run (no
    process-wide cuda->npu alias) routes its timing through here so single-card
    inference needs no alias. The CUDA/ROCm path is the original module.
    """
    if _is_npu():
        return torch.npu
    return torch.cuda


def get_device(local_rank: int) -> torch.device:
    if _is_cuda() or _is_hip():
        return torch.device("cuda", local_rank)
    elif _is_musa():
        return torch.device("musa", local_rank)
    elif _is_mps():
        return torch.device("mps")
    elif _is_npu():
        return torch.device("npu", local_rank)
    else:
        return torch.device("cpu")


def get_device_name() -> str:
    if _is_cuda() or _is_hip():
        return "cuda"
    elif _is_musa():
        return "musa"
    elif _is_mps():
        return "mps"
    elif _is_npu():
        return "npu"
    else:
        return "cpu"


def get_device_version():
    if _is_hip():
        hip_version = torch.version.hip
        hip_version = hip_version.split("-")[0]
        return hip_version
    elif _is_cuda():
        return torch.version.cuda
    elif _is_musa():
        return torch.version.musa
    elif _is_mps():
        return None
    elif _is_npu():
        return None
    else:
        return None


def get_torch_distributed_backend() -> str:
    if _is_cuda() or _is_hip():
        return "nccl"
    elif _is_musa():
        return "mccl"
    elif _is_mps():
        return "gloo"
    elif _is_npu():
        return "hccl"
    else:
        raise NotImplementedError("No Accelerators(AMD/NV/MTT GPU, AMD MI instinct accelerators) available")


def get_platform() -> str:
    if _is_cuda():
        return "cuda"
    elif _is_hip():
        return "rocm"
    elif _is_musa():
        return "musa"
    elif _is_mps():
        return "mps"
    elif _is_npu():
        return "npu"
    else:
        return "cpu"


variables: Dict[str, Callable[[], Any]] = {
    # ================== Other Vars ==================
    # used in version checking
    "CUDA_VERSION": lambda: version.parse(get_device_version() or "0.0"),
    "TORCH_VERSION": lambda: version.parse(version.parse(torch.__version__).base_version),
}


def _setup_musa(environment_variables, variables):
    musa = getattr(torch, "musa", None)
    if musa is None:
        return
    try:
        if musa.is_available():
            environment_variables["MUSA_HOME"] = lambda: os.environ.get("MUSA_HOME", None)
            environment_variables["MUSA_VISIBLE_DEVICES"] = lambda: os.environ.get("MUSA_VISIBLE_DEVICES", None)
            musa_ver = getattr(getattr(torch, "version", None), "musa", None)
            if musa_ver:
                variables["MUSA_VERSION"] = lambda: version.parse(musa_ver)
    except Exception:
        pass


try:
    _setup_musa(environment_variables, variables)
except (AttributeError, ModuleNotFoundError):
    pass


class _LazyPackagesInfo(MutableMapping):
    """Map each package key to the result of its check.

    A check runs when a caller first reads its key, and the mapping keeps the
    result. Thus importing a module that holds this mapping does not run the
    checks. Some checks query the device, which initializes the GPU runtime,
    and they must run after the process selects its device.
    """

    def __init__(self, checks: Dict[str, Callable[[], Any]]):
        self._checks = dict(checks)
        self._results: Dict[str, Any] = {}

    def __getitem__(self, key):
        if key not in self._results:
            # An unknown key raises KeyError, as in a dict.
            self._results[key] = self._checks[key]()
        return self._results[key]

    def __setitem__(self, key, value):
        self._results[key] = value

    def __delitem__(self, key):
        if key not in self:
            raise KeyError(key)
        self._checks.pop(key, None)
        self._results.pop(key, None)

    def __contains__(self, key):
        # Do not run the check: a membership test only asks for the key.
        return key in self._checks or key in self._results

    def __iter__(self):
        return iter(dict.fromkeys([*self._checks, *self._results]))

    def __len__(self):
        return len(self._checks.keys() | self._results.keys())

    def __repr__(self):
        pending = [key for key in self._checks if key not in self._results]
        return f"{type(self).__name__}({self._results!r}, pending={pending!r})"


class PackagesEnvChecker:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(PackagesEnvChecker, cls).__new__(cls)
            cls._instance.initialize()
        return cls._instance

    def initialize(self):
        # Do not run the checks here. Modules import this checker, and some
        # checks query the device (see _LazyPackagesInfo).
        self.packages_info = _LazyPackagesInfo(
            {
                "has_aiter": self.check_aiter,
                "has_flash_attn": self.check_flash_attn,
                "has_flash_attn_3": self._check_flash_attn_3,
                "has_flash_attn_4": self._check_flash_attn_4,
                "has_long_ctx_attn": self.check_long_ctx_attn,
                "has_npu_flash_attn": self.check_npu_flash_attn,
            }
        )

    def check_aiter(self):
        """Return True if the device has an AITER architecture and AITER loads."""
        if _is_npu():
            # AITER is a ROCm/CUDA library. On NPU the ROCm arch probes below would
            # hit torch.cuda.get_device_properties(...).gcnArchName == None (the
            # transfer_to_npu alias), so never enter them on NPU.
            return False
        if not torch.cuda.is_available():
            return False
        if not self._on_mi3xx() and not self._on_rdna4() and not self._on_gfx1250():
            return False
        # Import here: xfuser.core imports this module when it loads.
        from xfuser.core.utils.aiter_imports import import_failure_reason, load_aiter

        if load_aiter() is not None:
            return True
        if _is_hip():
            logger.warning(
                "Using AMD GPUs, but AITER is not available (%s), defaulting to other attention mechanisms",
                import_failure_reason("aiter"),
            )
        return False

    def check_flash_attn(self):
        if not torch.cuda.is_available():
            return False

        # Check if torch_npu is available
        if _is_npu():
            logger.info("flash_attn is not ready on torch_npu for now")
            return False

        if _is_musa():
            logger.info("Flash Attention library is not supported on MUSA for the moment.")
            return False
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            gpu_name = torch.cuda.get_device_name(device)
            if "Turing" in gpu_name or "Tesla" in gpu_name or "T4" in gpu_name:
                return False
            else:
                from flash_attn import flash_attn_func
                from flash_attn import __version__

                floor = declared_floor("flash-attn")
                if floor is not None and not version_at_least(__version__, floor):
                    raise ImportError(f"install flash_attn >= {floor}")
                return True
        except ImportError:
            return False

    def _check_flash_attn_3(self):
        try:
            from flash_attn_interface import flash_attn_func as flash3_attn_func

            return True
        except:
            return False

    def _check_flash_attn_4(self):
        try:
            from flash_attn.cute import interface as flash_cute

            return True
        except:
            return False

    def check_long_ctx_attn(self):
        if not (torch.cuda.is_available() or _is_npu()):
            return False
        try:
            from yunchang import LongContextAttention

            return True
        except ImportError:
            # Each caller raises an error that names the feature that needs yunchang.
            return False

    def check_diffusers_version(self):
        if version.parse(version.parse(diffusers.__version__).base_version) < version.parse("0.30.0"):
            raise RuntimeError(
                f"Diffusers version: {version.parse(version.parse(diffusers.__version__).base_version)} is not supported,"
                f"please upgrade to version > 0.30.0"
            )
        return version.parse(version.parse(diffusers.__version__).base_version)

    def check_npu_flash_attn(self):
        if not _is_npu():
            return False
        try:
            import torch_npu

            return hasattr(torch_npu, "npu_fused_infer_attention_score")
        except ImportError:
            return False

    def get_packages_info(self):
        return self.packages_info

    def _on_mi3xx(self):
        if _is_npu():
            # NPU has no gcnArchName (transfer_to_npu aliases
            # torch.cuda.get_device_properties(device).gcnArchName to None), and
            # no ROCm generation. The ROCm arch probes below would raise
            # TypeError (None is not iterable), so short-circuit on NPU.
            return False
        device = torch.cuda.current_device()
        gcn_arch_name = torch.cuda.get_device_properties(device).gcnArchName
        return any(arch in gcn_arch_name for arch in ["gfx950", "gfx942"])

    def _on_rdna4(self):
        if _is_npu():
            # NPU has no gcnArchName / no ROCm generation: never report RDNA4.
            return False
        device = torch.cuda.current_device()
        gcn_arch_name = torch.cuda.get_device_properties(device).gcnArchName
        return any(arch in gcn_arch_name for arch in ["gfx1200", "gfx1201"])

    def _on_gfx1250(self):
        if _is_npu():
            # NPU has no gcnArchName / no ROCm generation: never report gfx1250.
            return False
        device = torch.cuda.current_device()
        gcn_arch_name = torch.cuda.get_device_properties(device).gcnArchName
        return "gfx1250" in gcn_arch_name


PACKAGES_CHECKER = PackagesEnvChecker()
_TORCH_GROUPNORM = torch.nn.GroupNorm


def bind_group_norm(use_aiter: bool) -> None:
    """Bind the GroupNorm class that the modules built after this one use.

    AITER's kernel is the faster of the two run eagerly, so a run takes it
    unless it needs the torch class: DistVAE identifies the layers to shard by
    that type, and AITER's is an opaque custom op that Inductor cannot fuse
    across.  A caller settles this before it builds its model, because rebinding
    the class leaves the modules that exist already on the implementation they
    were built with.

    Asking for AITER off ROCm, or without AITER installed, keeps torch's.
    """
    if not use_aiter:
        torch.nn.GroupNorm = _TORCH_GROUPNORM
        return
    if not _is_hip() or not PACKAGES_CHECKER.packages_info.get("has_aiter", False):
        return
    from xfuser.core.utils.aiter_imports import load_aiter

    GroupNorm = getattr(load_aiter("aiter.ops.groupnorm"), "GroupNorm", None)
    if GroupNorm is None:
        logger.warning(
            "Using AITER but AITER GroupNorm is not available, please update AITER. "
            "Defaulting to torch GroupNorm implementation"
        )
        return
    torch.nn.GroupNorm = GroupNorm
    logger.info("Using AITER GroupNorm as torch.nn.GroupNorm")


def __getattr__(name):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    if name in variables:
        return variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())
