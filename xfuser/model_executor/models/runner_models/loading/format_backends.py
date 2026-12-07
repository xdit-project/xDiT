"""FP4/INT8 backend adapters and dependency-light materialization planning."""

import os
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from packaging.version import InvalidVersion, Version
from typing import Callable

_ProbeResult = bool | tuple[bool, str | None]
_MIN_TORCHAO_VERSION = Version("0.15.0")
MXFP4_STREAMING_FALLBACK = (
    "AITER MXFP4 conversion requires each full-precision weight before creating "
    "xFuserMXFP4Linear packed state; no safe Diffusers per-weight loader exists"
)
MXFP6_STREAMING_FALLBACK = (
    "AITER MXFP6 conversion requires each full-precision weight before creating "
    "xFuserMXFP6Linear packed state; no native Diffusers per-weight loader exists"
)
AITER_INT8_STREAMING_FALLBACK = (
    "AITER INT8 conversion requires each full-precision weight before creating "
    "preshuffled signed-INT8 state; no native Diffusers per-weight loader exists"
)
# The architectures AITER has FP4 kernels for, per its own arch_info.is_fp4_avail. Its build gate
# is wider than that (aiter/jit/core.py compiles -D__Float4_e2m1fn_x2 for anything but gfx942 when
# AITER_FP4x2 is enabled), but the kernels behind the define are narrower: the hand-written A4W4
# assembly covers gfx942 and gfx950, gemm_a4w4 then raises on gfx942, and only gfx950 carries tuned
# configs. RDNA4 has FP8 kernels and no FP4 ones. An arch off this list reaches an AITER_CHECK(false)
# that aborts the process, so it has to be refused here rather than caught at the call site.
_AITER_FP4_ARCHS = ("gfx950", "gfx1250")


def _result(value: _ProbeResult) -> tuple[bool, str | None]:
    if isinstance(value, tuple):
        return bool(value[0]), value[1]
    return bool(value), None


@dataclass(frozen=True)
class FormatBackendCapabilities:
    torchao_nvfp4: bool = False
    aiter_mxfp4: bool = False
    aiter_mxfp6: bool = False
    aiter_a6w4: bool = False
    aiter_int8: bool = False
    torchao_int8: bool = False
    torchao_nvfp4_streaming: bool = False
    torchao_int8_streaming: bool = False
    torchao_nvfp4_fsdp: bool = False
    torchao_int8_fsdp: bool = False
    aiter_mxfp4_fsdp: bool = False
    aiter_mxfp6_fsdp: bool = False
    aiter_int8_fsdp: bool = False
    torchao_nvfp4_reason: str | None = None
    aiter_mxfp4_reason: str | None = None
    aiter_mxfp6_reason: str | None = None
    aiter_a6w4_reason: str | None = None
    aiter_int8_reason: str | None = None
    torchao_int8_reason: str | None = None
    torchao_nvfp4_streaming_reason: str | None = None
    torchao_int8_streaming_reason: str | None = None
    torchao_nvfp4_fsdp_reason: str | None = None
    torchao_int8_fsdp_reason: str | None = None
    aiter_mxfp4_fsdp_reason: str | None = None
    aiter_mxfp6_fsdp_reason: str | None = None
    aiter_int8_fsdp_reason: str | None = None


_NPU_QUANT_NOT_ENABLED = (
    "quantized GEMM backend is not enabled on NPU for this format; an explicit "
    "--gemm_quantization request for it is rejected on NPU (UnsupportedLoadContract)"
)
_NPU_INT8_FSDP_NOT_VALIDATED = (
    "INT8 FSDP placement on NPU is not validated yet (PoC is single-NPU); "
    "keep fully_shard_degree at 1 for --gemm_quantization int8 on NPU"
)
_NPU_INT8_NOT_VALIDATED = (
    "INT8 GEMM (npu_quant_matmul) is not validated on NPU for this model; "
    "--gemm_quantization int8 is rejected on NPU for it (there is no unquantized "
    "fallback). Only the MiniMax-H3 family (settings.int8_npu_validated) is enabled."
)


def _probe_torchao_config(kind: str) -> tuple[bool, str | None]:
    try:
        installed = Version(version("torchao"))
    except PackageNotFoundError:
        return False, "torchao is not installed"
    except InvalidVersion as exc:
        return False, f"cannot parse installed torchao version: {exc}"
    if installed < _MIN_TORCHAO_VERSION:
        return (
            False,
            f"torchao {installed} is older than required {_MIN_TORCHAO_VERSION}",
        )
    try:
        if kind == "nvfp4":
            module = import_module("torchao.prototype.mx_formats.inference_workflow")
            config = module.NVFP4DynamicActivationNVFP4WeightConfig(
                use_dynamic_per_tensor_scale=True,
                use_triton_kernel=True,
            )
        else:
            quant = import_module("torchao.quantization.quant_api")
            granularity = import_module("torchao.quantization.granularity")
            primitives = import_module("torchao.quantization.quant_primitives")
            config = quant.Int8DynamicActivationInt8WeightConfig(
                granularity=granularity.PerRow(),
                act_mapping_type=primitives.MappingType.SYMMETRIC,
                set_inductor_config=False,
            )
        if config is None:
            return False, f"TorchAO {kind.upper()} config is unavailable"
    except Exception as exc:
        return (
            False,
            f"TorchAO {kind.upper()} API probe failed: {type(exc).__name__}: {exc}",
        )
    return True, None


def _probe_diffusers_config(kind: str) -> tuple[bool, str | None]:
    available, reason = _probe_torchao_config(kind)
    if not available:
        return False, reason
    try:
        diffusers = import_module("diffusers")
        quantizer = import_module("diffusers.quantizers.torchao.torchao_quantizer")
        config = _torchao_stream_config(kind, [])
        quantizer_cls = quantizer.TorchAoHfQuantizer
        valid = bool(
            config is not None
            and callable(getattr(quantizer_cls, "check_if_quantized_param", None))
            and callable(getattr(quantizer_cls, "create_quantized_param", None))
            and getattr(diffusers, "TorchAoConfig", None)
        )
        if not valid:
            return False, "Diffusers TorchAoConfig per-weight API is unavailable"
    except Exception as exc:
        return (
            False,
            f"Diffusers TorchAoConfig probe failed: {type(exc).__name__}: {exc}",
        )
    return True, None


def _gcn_arch_name() -> str | None:
    # Lazy import keeps this dependency-light module from pulling xfuser.envs at
    # module scope; envs is the first module imported anyway, so no cycle.
    from xfuser.envs import _npu_is_effective

    if _npu_is_effective():
        # NPU has no gcnArchName field (transfer_to_npu aliases get_device_properties
        # to _NPUDeviceProperties, whose gcnArchName is None): the AITER/ROCm arch
        # probes must not read it on NPU — report "no arch" so the probes fall back.
        # Keyed on the effective device: a dual CUDA+NPU host running CUDA keeps its
        # real gcnArchName.
        return None
    try:
        torch = import_module("torch")
        device = torch.cuda.current_device()
        return torch.cuda.get_device_properties(device).gcnArchName
    except Exception:
        return None


def _probe_aiter_fp4_kernels(
    gcn_arch_probe: Callable[[], str | None] | None = None,
) -> tuple[bool, str | None]:
    """Accept only architectures AITER has FP4 kernels for."""

    if int(os.getenv("AITER_FP4x2", "1")) <= 0:
        return False, "AITER FP4 kernels are disabled by AITER_FP4x2=0"
    arch = (gcn_arch_probe or _gcn_arch_name)()
    if arch is None:
        return False, "cannot determine the ROCm architecture for AITER FP4 support"
    if not any(name in arch for name in _AITER_FP4_ARCHS):
        return (
            False,
            f"AITER builds no FP4 (Float4_e2m1fn_x2) kernels for {arch}; "
            f"FP4 on ROCm requires {' or '.join(_AITER_FP4_ARCHS)}",
        )
    return True, None


def _probe_aiter_mxfp4_apis() -> tuple[bool, str | None]:
    """Probe only the AITER symbols used by xFuserMXFP4Linear."""

    try:
        aiter = import_module("aiter")
        shuffle = import_module("aiter.ops.shuffle")
    except Exception as exc:
        return (
            False,
            f"AITER MXFP4 import probe failed: {type(exc).__name__}: {exc}",
        )

    required_callables = (
        ("aiter.get_hip_quant", getattr(aiter, "get_hip_quant", None)),
        ("aiter.gemm_a4w4", getattr(aiter, "gemm_a4w4", None)),
        (
            "aiter.ops.shuffle.shuffle_weight",
            getattr(shuffle, "shuffle_weight", None),
        ),
    )
    for name, value in required_callables:
        if not callable(value):
            return False, f"missing required AITER MXFP4 API: {name}"
    quant_type = getattr(aiter, "QuantType", None)
    if quant_type is None or not hasattr(quant_type, "per_1x32"):
        return (
            False,
            "missing required AITER MXFP4 API: aiter.QuantType.per_1x32",
        )
    # The symbols above exist on every ROCm arch; only the kernels behind them
    # are arch-gated, so the device check has to happen too.
    return _probe_aiter_fp4_kernels()


def _probe_aiter_mxfp6_apis(
    gcn_arch_probe: Callable[[], str | None] | None = None,
) -> tuple[bool, str | None]:
    """Probe the exact gfx950 AITER A6W6 surface used by xFuserMXFP6Linear."""

    try:
        module = import_module("aiter")
    except Exception as exc:  # noqa: BLE001 - report every capability probe failure
        return (
            False,
            f"AITER MXFP6 import probe failed: {type(exc).__name__}: {exc}",
        )

    required = (
        "quant_mxfp6_gemm",
        "gemm_a6w6",
        "mxfp6_gemm_pack_size",
    )
    for name in required:
        if not callable(getattr(module, name, None)):
            return (
                False,
                f"missing required AITER MXFP6 API: aiter.{name}",
            )

    arch = (gcn_arch_probe or _gcn_arch_name)()
    if arch is None:
        return False, "cannot determine the ROCm architecture for AITER MXFP6 support"
    if "gfx950" not in arch:
        return (
            False,
            f"AITER MXFP6 ASM kernels require gfx950, detected {arch}",
        )
    return True, None


def _probe_aiter_a6w4_apis(
    gcn_arch_probe: Callable[[], str | None] | None = None,
) -> tuple[bool, str | None]:
    """Probe the exact gfx950 AITER A6W4 surface."""
    if os.getenv("AITER_TRITON_ONLY", "0") == "1":
        return False, "A6W4 requires AITER ASM, not AITER_TRITON_ONLY"
    try:
        a6w4 = import_module("aiter.ops.gemm_op_a6w4")
        a6w6 = import_module("aiter.ops.gemm_op_a6w6")
    except Exception as exc:  # noqa: BLE001
        return False, (f"AITER A6W4 import probe failed: {type(exc).__name__}: {exc}")
    required = (
        ("gemm_a6w4", getattr(a6w4, "gemm_a6w4", None)),
        ("mxfp4_gemm_pack_size", getattr(a6w4, "mxfp4_gemm_pack_size", None)),
        ("quant_mxfp4_gemm_hip_out", getattr(a6w4, "quant_mxfp4_gemm_hip_out", None)),
        ("mxfp6_gemm_pack_size", getattr(a6w6, "mxfp6_gemm_pack_size", None)),
        ("quant_mxfp6_gemm", getattr(a6w6, "quant_mxfp6_gemm", None)),
    )
    missing = [name for name, value in required if not callable(value)]
    if missing:
        return False, "missing required AITER mixed-MXFP APIs: " + ", ".join(missing)
    expected_fp4 = (3 * 16384, 3 * 1024)
    expected_fp6 = (3 * 24576, 3 * 1024)
    try:
        actual_fp4 = tuple(int(value) for value in a6w4.mxfp4_gemm_pack_size(256, 128))
        actual_fp6 = tuple(int(value) for value in a6w6.mxfp6_gemm_pack_size(256, 128))
    except Exception as exc:  # noqa: BLE001
        return False, f"AITER mixed-MXFP pack-size probe failed: {exc}"
    if actual_fp4 != expected_fp4 or actual_fp6 != expected_fp6:
        return False, (f"AITER mixed-MXFP packed-layout ABI mismatch: fp4={actual_fp4}, fp6={actual_fp6}")
    arch = (gcn_arch_probe or _gcn_arch_name)()
    if arch is None:
        return False, "cannot determine ROCm architecture for mixed-MXFP support"
    if "gfx950" not in arch:
        return False, f"AITER A6W4 ASM requires gfx950, detected {arch}"
    return True, None


def _probe_aiter_int8_apis(
    gcn_arch_probe: Callable[[], str | None] | None = None,
) -> tuple[bool, str | None]:
    """Probe AITER's signed-INT8 path of gemm_a8w8_bpreshuffle."""
    try:
        aiter = import_module("aiter")
        four_wave = import_module("aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave")
        shuffle = import_module("aiter.ops.shuffle")
    except Exception as exc:
        return False, f"AITER INT8 import probe failed: {type(exc).__name__}: {exc}"
    required = (
        ("gemm_a8w8_bpreshuffle", getattr(aiter, "gemm_a8w8_bpreshuffle", None)),
        ("supports_4wave_int8_shape", getattr(four_wave, "supports_4wave_int8_shape", None)),
        ("shuffle_weight", getattr(shuffle, "shuffle_weight", None)),
    )
    missing = [name for name, value in required if not callable(value)]
    if missing:
        return False, "missing required AITER INT8 API: " + ", ".join(missing)
    arch = (gcn_arch_probe or _gcn_arch_name)()
    if arch is None:
        return False, "cannot determine ROCm architecture for AITER INT8 support"
    if "gfx950" not in arch:
        return False, f"AITER true-INT8 FlyDSL requires gfx950, detected {arch}"
    return True, None


def _probe_npu_int8_gemm() -> tuple[bool, str | None]:
    """Probe the NPU INT8 w8a8 capability (``torch_npu.npu_quant_matmul``).

    The NPU INT8 GEMM calls ``torch_npu.npu_quant_matmul``, which is a per
    NPU-generation/CANN capability rather than a property of every NPU host.
    Probe it instead of assuming it: a non-910B3 generation with an older CANN
    then falls back to unquantized weights at load time instead of failing at
    the first forward pass.
    """
    try:
        import torch_npu
    except Exception as exc:
        return False, f"torch_npu is not importable: {type(exc).__name__}: {exc}"
    if not hasattr(torch_npu, "npu_quant_matmul"):
        return False, "torch_npu.npu_quant_matmul is unavailable on this NPU generation/CANN"
    return True, None


def _probe_fsdp_non_float_parameters() -> tuple[bool, str | None]:
    """Require an FSDP2 that can wrap uint8 packed MXFP4/MXFP6 weights.

    Before pytorch/pytorch#177948 (torch 2.12) FSDP2 built the sharded parameter
    as ``nn.Parameter(dtensor)``, which defaults to ``requires_grad=True`` and
    therefore raises for any integer dtype, before setting the real flag on the
    next line. Detect the fix at its call site so a backport is honoured.
    """

    unsupported = (
        "this PyTorch cannot shard non-floating-point parameters under FSDP2 "
        "(needs the pytorch/pytorch#177948 fix, released in 2.12.0)"
    )
    try:
        inspect = import_module("inspect")
        param_module = import_module("torch.distributed.fsdp._fully_shard._fsdp_param")
        source = inspect.getsource(param_module.FSDPParam._init_sharded_param)
    except Exception:
        try:
            torch = import_module("torch")
            fixed = Version(torch.__version__.split("+")[0]) >= Version("2.12.0")
        except Exception as exc:
            return False, f"FSDP2 non-float parameter probe failed: {exc}"
        return (True, None) if fixed else (False, unsupported)
    if "requires_grad=" not in source:
        return False, unsupported
    return True, None


def _probe_fsdp_support(kind: str) -> tuple[bool, str | None]:
    """Require the exact tensor subclass to expose composable-FSDP gather hooks."""

    if kind == "nvfp4":
        return (
            False,
            "NVFP4 tensor-subclass FSDP gather/scatter support is not validated",
        )
    if kind in {"mxfp4", "mxfp6", "aiter_int8"}:
        return _probe_fsdp_non_float_parameters()
    try:
        torch = import_module("torch")
        quant = import_module("torchao.quantization.quant_api")
        granularity = import_module("torchao.quantization.granularity")
        primitives = import_module("torchao.quantization.quant_primitives")
        module = torch.nn.Linear(512, 512)
        quant.quantize_(
            module,
            quant.Int8DynamicActivationInt8WeightConfig(
                granularity=granularity.PerRow(),
                act_mapping_type=primitives.MappingType.SYMMETRIC,
                set_inductor_config=False,
            ),
        )
        weight = module.weight
        methods = ("fsdp_pre_all_gather", "fsdp_post_all_gather")
        missing = [name for name in methods if not callable(getattr(weight, name, None))]
        if missing:
            return False, "INT8 tensor subclass is missing " + ", ".join(missing)
    except Exception as exc:
        return False, f"INT8 FSDP probe failed: {type(exc).__name__}: {exc}"
    return True, None


def probe_format_backend_capabilities(
    *,
    cuda_probe: Callable[[], bool] | None = None,
    hip_probe: Callable[[], bool] | None = None,
    cuda_capability_probe: Callable[[], tuple[int, int] | None] | None = None,
    aiter_probe: Callable[[], bool] | None = None,
    mxfp4_probe: Callable[[], _ProbeResult] | None = None,
    mxfp6_probe: Callable[[], _ProbeResult] | None = None,
    require_mxfp6: bool = False,
    require_a6w4: bool = False,
    require_aiter_int8: bool = False,
    a6w4_probe: Callable[[], _ProbeResult] | None = None,
    aiter_int8_probe: Callable[[], _ProbeResult] | None = None,
    npu_int8_probe: Callable[[], _ProbeResult] | None = None,
    nvfp4_probe: Callable[[], _ProbeResult] | None = None,
    int8_probe: Callable[[], _ProbeResult] | None = None,
    diffusers_probe: Callable[[str], _ProbeResult] | None = None,
    fsdp_probe: Callable[[str], _ProbeResult] | None = None,
) -> FormatBackendCapabilities:
    """Probe packages/hardware with injectable seams for routing tests."""

    from xfuser.envs import _is_npu

    if _is_npu():
        # NPU probe branch: INT8 w8a8 uses torch_npu.npu_quant_matmul, a per
        # NPU-generation/CANN capability, so it is probed rather than assumed
        # (the AITER/ROCm 4-wave shape gate is skipped on NPU). Which models may
        # use it is a model-policy decision enforced in
        # QuantizationBackends.format_capabilities (settings.int8_npu_validated),
        # so models that declare AITER INT8 for ROCm (e.g. Wan2.2) are not
        # silently routed through an untested NPU path.
        # FP4/FP6/A6W4 and the TorchAO INT8 tensor-subclass backends stay off on NPU
        # with an explicit reason so the loader falls back to unquantized weights
        # instead of selecting a CUDA/HIP backend. INT8 FSDP placement is not
        # validated on NPU yet (PoC is single-NPU). CUDA/ROCm probing below untouched.
        aiter_int8_available, aiter_int8_reason = _result((npu_int8_probe or _probe_npu_int8_gemm)())
        return FormatBackendCapabilities(
            torchao_nvfp4=False,
            aiter_mxfp4=False,
            aiter_mxfp6=False,
            aiter_a6w4=False,
            aiter_int8=aiter_int8_available,
            torchao_int8=False,
            torchao_nvfp4_streaming=False,
            torchao_int8_streaming=False,
            torchao_nvfp4_fsdp=False,
            torchao_int8_fsdp=False,
            aiter_mxfp4_fsdp=False,
            aiter_mxfp6_fsdp=False,
            aiter_int8_fsdp=False,
            torchao_nvfp4_reason=_NPU_QUANT_NOT_ENABLED,
            aiter_mxfp4_reason=_NPU_QUANT_NOT_ENABLED,
            aiter_mxfp6_reason=_NPU_QUANT_NOT_ENABLED,
            aiter_a6w4_reason=_NPU_QUANT_NOT_ENABLED,
            aiter_int8_reason=aiter_int8_reason,
            torchao_int8_reason=_NPU_QUANT_NOT_ENABLED,
            torchao_nvfp4_streaming_reason=_NPU_QUANT_NOT_ENABLED,
            torchao_int8_streaming_reason=_NPU_QUANT_NOT_ENABLED,
            torchao_nvfp4_fsdp_reason=_NPU_QUANT_NOT_ENABLED,
            torchao_int8_fsdp_reason=_NPU_QUANT_NOT_ENABLED,
            aiter_mxfp4_fsdp_reason=_NPU_QUANT_NOT_ENABLED,
            aiter_mxfp6_fsdp_reason=_NPU_QUANT_NOT_ENABLED,
            aiter_int8_fsdp_reason=_NPU_INT8_FSDP_NOT_VALIDATED,
        )
    if cuda_probe is None or hip_probe is None:
        from xfuser.envs import _is_cuda, _is_hip

        cuda_probe = cuda_probe or _is_cuda
        hip_probe = hip_probe or _is_hip
    cuda = bool(cuda_probe())
    hip = bool(hip_probe())
    if cuda_capability_probe is None:
        if cuda:
            torch = import_module("torch")
            cuda_capability_probe = torch.cuda.get_device_capability
        else:

            def cuda_capability_probe():
                return None

    capability = cuda_capability_probe()
    blackwell = bool(cuda and capability is not None and capability >= (10, 0))
    if mxfp4_probe is None:
        if aiter_probe is None:
            mxfp4_probe = _probe_aiter_mxfp4_apis
        else:

            def mxfp4_probe():
                available = bool(aiter_probe())
                return (
                    available,
                    None if available else "AITER MXFP4 APIs are unavailable",
                )

    probe_mxfp6 = require_mxfp6 or mxfp6_probe is not None
    if probe_mxfp6 and mxfp6_probe is None:
        if aiter_probe is None:
            mxfp6_probe = _probe_aiter_mxfp6_apis
        else:

            def mxfp6_probe():
                available = bool(aiter_probe())
                return (
                    available,
                    None if available else "AITER MXFP6 APIs are unavailable",
                )

    if aiter_int8_probe is None:
        if aiter_probe is None:
            aiter_int8_probe = _probe_aiter_int8_apis
        else:

            def aiter_int8_probe():
                available = bool(aiter_probe())
                return (
                    available,
                    None if available else "AITER INT8 APIs are unavailable",
                )

    nvfp4_probe = nvfp4_probe or (lambda: _probe_torchao_config("nvfp4"))
    int8_probe = int8_probe or (lambda: _probe_torchao_config("int8"))
    diffusers_probe = diffusers_probe or _probe_diffusers_config
    fsdp_probe = fsdp_probe or _probe_fsdp_support

    if blackwell:
        nvfp4, nvfp4_reason = _result(nvfp4_probe())
    else:
        nvfp4 = False
        nvfp4_reason = "NVFP4 requires CUDA capability >= 10.0"
    if hip:
        mxfp4, mxfp4_reason = _result(mxfp4_probe())
        if probe_mxfp6:
            mxfp6, mxfp6_reason = _result(mxfp6_probe())
        else:
            mxfp6 = False
            mxfp6_reason = "AITER MXFP6 was not requested"
        if require_a6w4:
            a6w4_available, a6w4_reason = _result((a6w4_probe or _probe_aiter_a6w4_apis)())
        else:
            a6w4_available = False
            a6w4_reason = "AITER A6W4 was not requested"
        if require_aiter_int8:
            aiter_int8, aiter_int8_reason = _result(aiter_int8_probe())
        else:
            aiter_int8 = False
            aiter_int8_reason = "AITER INT8 was not requested"
    else:
        mxfp4 = False
        mxfp4_reason = "AITER MXFP4 requires ROCm"
        mxfp6 = False
        mxfp6_reason = "AITER MXFP6 requires ROCm"
        a6w4_available = False
        a6w4_reason = "AITER A6W4 requires ROCm"
        aiter_int8 = False
        aiter_int8_reason = "AITER INT8 requires ROCm gfx950"
    if cuda:
        int8, int8_reason = _result(int8_probe())
    else:
        int8 = False
        int8_reason = "TorchAO INT8 is supported only on CUDA"

    nv_stream, nv_stream_reason = _result(diffusers_probe("nvfp4")) if nvfp4 else (False, nvfp4_reason)
    int8_stream, int8_stream_reason = _result(diffusers_probe("int8")) if int8 else (False, int8_reason)
    nv_fsdp, nv_fsdp_reason = _result(fsdp_probe("nvfp4")) if nvfp4 else (False, nvfp4_reason)
    int8_fsdp, int8_fsdp_reason = _result(fsdp_probe("int8")) if int8 else (False, int8_reason)
    mx_fsdp, mx_fsdp_reason = _result(fsdp_probe("mxfp4")) if mxfp4 else (False, mxfp4_reason)
    mx6_fsdp, mx6_fsdp_reason = _result(fsdp_probe("mxfp6")) if mxfp6 else (False, mxfp6_reason)
    aiter_int8_fsdp, aiter_int8_fsdp_reason = (
        _result(fsdp_probe("aiter_int8")) if aiter_int8 else (False, aiter_int8_reason)
    )
    return FormatBackendCapabilities(
        torchao_nvfp4=nvfp4,
        aiter_mxfp4=mxfp4,
        aiter_mxfp6=mxfp6,
        aiter_a6w4=a6w4_available,
        aiter_int8=aiter_int8,
        torchao_int8=int8,
        torchao_nvfp4_streaming=nv_stream,
        torchao_int8_streaming=int8_stream,
        torchao_nvfp4_fsdp=nv_fsdp,
        torchao_int8_fsdp=int8_fsdp,
        aiter_mxfp4_fsdp=mx_fsdp,
        aiter_mxfp6_fsdp=mx6_fsdp,
        aiter_int8_fsdp=aiter_int8_fsdp,
        torchao_nvfp4_reason=nvfp4_reason,
        aiter_mxfp4_reason=mxfp4_reason,
        aiter_mxfp6_reason=mxfp6_reason,
        aiter_a6w4_reason=a6w4_reason,
        aiter_int8_reason=aiter_int8_reason,
        torchao_int8_reason=int8_reason,
        torchao_nvfp4_streaming_reason=nv_stream_reason,
        torchao_int8_streaming_reason=int8_stream_reason,
        torchao_nvfp4_fsdp_reason=nv_fsdp_reason,
        torchao_int8_fsdp_reason=int8_fsdp_reason,
        aiter_mxfp4_fsdp_reason=mx_fsdp_reason,
        aiter_mxfp6_fsdp_reason=mx6_fsdp_reason,
        aiter_int8_fsdp_reason=aiter_int8_fsdp_reason,
    )


@dataclass(frozen=True)
class FormatLoadDescriptor:
    requested_format: str
    selected_backend: str
    storage_semantics: str
    materialization_mode: str
    parameter_semantics: str
    auxiliary_state_semantics: str
    trainability: str
    serialization: str
    fallback_reason: str | None = None
    component_name: str = "transformer"

    def log_message(self) -> str:
        message = (
            f"{self.component_name} quantization: "
            f"requested={self.requested_format}, "
            f"backend={self.selected_backend}, "
            f"storage={self.storage_semantics}, "
            f"materialization={self.materialization_mode}, "
            f"parameters={self.parameter_semantics}, "
            f"auxiliary={self.auxiliary_state_semantics}, "
            f"trainability={self.trainability}, "
            f"serialization={self.serialization}"
        )
        if self.fallback_reason:
            message += f"; fallback={self.fallback_reason}"
        return message


@dataclass(frozen=True)
class PreparedFormatLoad:
    descriptor: FormatLoadDescriptor
    quantization_config: object | None = None
    streamed_targets: tuple[str, ...] = ()
    residual_targets: tuple[str, ...] = ()


@dataclass(frozen=True)
class LinearOwnership:
    exclusions: tuple[str, ...]
    streamed: tuple[str, ...]
    residual: tuple[str, ...] = ()


@dataclass(frozen=True)
class EagerBlockwisePlan:
    enabled: bool
    reason: str | None = None


class FormatBackendAdapter:
    storage_semantics = ""
    parameter_semantics = "tensor_subclass_parameter"
    auxiliary_state_semantics = "backend_managed"
    trainability = "inference_only"
    serialization = "torchao_version_dependent"
    min_layer_size = 0
    supports_precision_overrides = False

    def __init__(
        self,
        *,
        backend,
        format_,
        native_transformer_streaming: bool = False,
        native_unavailable_reason: str | None = None,
    ):
        self.backend = backend
        self.format = format_
        self.uses_native_transformer_streaming = native_transformer_streaming
        self.native_unavailable_reason = native_unavailable_reason

    def transformer_stream_plan(
        self,
        targets,
        *,
        model_factory=None,
        residual_match: Callable[[str], bool] | None = None,
    ):
        if not self.uses_native_transformer_streaming:
            raise RuntimeError(self.native_unavailable_reason or "native Diffusers per-weight streaming is unavailable")
        if model_factory is None:
            raise RuntimeError("target mapping unavailable: no model structure factory")
        model = model_factory()
        ownership = derive_linear_ownership(
            model,
            targets,
            min_layer_size=self.min_layer_size,
            residual_match=residual_match,
        )
        return self._stream_config_factory(ownership.exclusions), ownership

    def transformer_stream_config(self, targets, *, model_factory=None):
        config, _ = self.transformer_stream_plan(targets, model_factory=model_factory)
        return config

    def convert_module(
        self,
        module,
        *,
        device,
        fp8_layers=None,
        fp8_suffix_layers=None,
        hybrid=False,
        filter_fn=None,
        offload_to_cpu=False,
    ):
        raise NotImplementedError

    def convert_block(self, block, *, device, **kwargs):
        return self.convert_module(block, device=device, **kwargs)


class TorchaoNvfp4BackendAdapter(FormatBackendAdapter):
    storage_semantics = "torchao_nvfp4_dynamic_per_tensor"
    parameter_semantics = "torchao_nvfp4_tensor_subclass"
    supports_precision_overrides = True

    def _stream_config_factory(self, exclusions):
        return _torchao_stream_config("nvfp4", exclusions)

    def convert_module(
        self,
        module,
        *,
        device,
        fp8_layers=None,
        fp8_suffix_layers=None,
        hybrid=False,
        filter_fn=None,
    ):
        if hybrid:
            raise RuntimeError("CUDA NVFP4 does not implement the runtime hybrid FP8/FP4 schedule")
        from xfuser.core.utils.runner_utils import quantize_linear_layers_to_nvfp4

        return quantize_linear_layers_to_nvfp4(
            module,
            fp8_layers=fp8_layers,
            fp8_suffix_layers=fp8_suffix_layers,
            device=device,
            filter_fn=filter_fn,
        )


class AiterMxfp4BackendAdapter(FormatBackendAdapter):
    storage_semantics = "aiter_mxfp4_per_1x32"
    parameter_semantics = "packed_weight_parameter"
    auxiliary_state_semantics = "replicated_scale_buffer"
    serialization = "packed_state_supported_not_portable"
    supports_precision_overrides = True

    def __init__(
        self,
        *,
        use_fp6_for_overrides: bool = False,
        use_a6w4_for_overrides: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if use_fp6_for_overrides and use_a6w4_for_overrides:
            raise ValueError("FP4 overrides can select only one high format")
        self.use_fp6_for_overrides = use_fp6_for_overrides
        self.use_a6w4_for_overrides = use_a6w4_for_overrides
        if use_fp6_for_overrides:
            self.storage_semantics = "aiter_mxfp4_per_1x32_with_mxfp6_overrides"
            self.auxiliary_state_semantics = "replicated_scale_buffers"
        elif use_a6w4_for_overrides:
            self.storage_semantics = "aiter_mxfp4_per_1x32_with_a6w4_overrides"
            self.auxiliary_state_semantics = "replicated_scale_buffers"

    def convert_module(
        self,
        module,
        *,
        device,
        fp8_layers=None,
        fp8_suffix_layers=None,
        hybrid=False,
        filter_fn=None,
        offload_to_cpu=False,
    ):
        from xfuser.core.utils.runner_utils import quantize_linear_layers_to_fp4

        return quantize_linear_layers_to_fp4(
            module,
            fp8_layers=fp8_layers,
            fp8_suffix_layers=fp8_suffix_layers,
            use_hybrid_schedule=hybrid,
            device=device,
            filter_fn=filter_fn,
            use_fp6_for_overrides=self.use_fp6_for_overrides,
            use_a6w4_for_overrides=self.use_a6w4_for_overrides,
        )


class AiterMxfp6BackendAdapter(FormatBackendAdapter):
    storage_semantics = "aiter_mxfp6_e2m3_per_1x32"
    parameter_semantics = "packed_weight_parameter"
    auxiliary_state_semantics = "persistent_scale_buffer"
    serialization = "packed_state_supported_not_portable"

    def convert_module(
        self,
        module,
        *,
        device,
        hybrid=False,
        filter_fn=None,
        offload_to_cpu=False,
        **kwargs,
    ):
        if hybrid:
            raise RuntimeError("AITER MXFP6 does not implement the hybrid FP8/FP4 GEMM schedule")
        from xfuser.core.utils.runner_utils import quantize_linear_layers_to_fp6

        return quantize_linear_layers_to_fp6(
            module,
            device=device,
            offload_to_cpu=offload_to_cpu,
            filter_fn=filter_fn,
        )


class AiterMixedMxfpBackendAdapter(FormatBackendAdapter):
    storage_semantics = "aiter_a6w4_per_1x32"
    parameter_semantics = "packed_weight_parameter"
    auxiliary_state_semantics = "persistent_scale_buffer"
    serialization = "packed_state_supported_not_portable"

    def convert_module(
        self,
        module,
        *,
        device,
        hybrid=False,
        filter_fn=None,
        **kwargs,
    ):
        if hybrid:
            raise RuntimeError("AITER A6W4 does not implement temporal hybrid GEMMs")
        from xfuser.core.utils.runner_utils import quantize_linear_layers_to_mixed_mxfp

        return quantize_linear_layers_to_mixed_mxfp(
            module,
            device=device,
            filter_fn=filter_fn,
        )


class TorchaoInt8BackendAdapter(FormatBackendAdapter):
    storage_semantics = "torchao_w8a8_dynamic_per_row_symmetric"
    parameter_semantics = "torchao_int8_tensor_subclass"
    min_layer_size = 512

    def _stream_config_factory(self, exclusions):
        return _torchao_stream_config("int8", exclusions)

    def convert_module(self, module, *, device, filter_fn=None, **kwargs):
        from xfuser.core.utils.runner_utils import quantize_linear_layers_to_int8

        return quantize_linear_layers_to_int8(
            module,
            device=device,
            min_layer_size=self.min_layer_size,
            filter_fn=filter_fn,
        )


class AiterInt8BackendAdapter(FormatBackendAdapter):
    storage_semantics = "aiter_int8_per_row_preshuffled"
    parameter_semantics = "packed_weight_parameter"
    auxiliary_state_semantics = "replicated_scale_buffer"
    serialization = "runtime_conversion_only"

    def convert_module(
        self,
        module,
        *,
        device,
        filter_fn=None,
        **kwargs,
    ):
        from xfuser.core.utils.runner_utils import (
            quantize_linear_layers_to_aiter_int8,
        )

        return quantize_linear_layers_to_aiter_int8(
            module,
            device=device,
            filter_fn=filter_fn,
        )


def module_paths_overlap(left: str, right: str) -> bool:
    """Whether two module paths are equal or one is a dotted ancestor."""

    if not left or not right:
        return True
    return left == right or left.startswith(f"{right}.") or right.startswith(f"{left}.")


def module_path_is_covered(path: str, owner: str) -> bool:
    """Whether ``owner`` is the same dotted path as, or an ancestor of, ``path``."""

    return not owner or path == owner or path.startswith(f"{owner}.")


def _torchao_stream_config(kind: str, exclusions):
    from diffusers import TorchAoConfig
    from xfuser.model_executor.quant.torchao_quantizer import (
        register_torchao_fp32_policy,
    )

    register_torchao_fp32_policy()
    if kind == "nvfp4":
        from torchao.prototype.mx_formats.inference_workflow import (
            NVFP4DynamicActivationNVFP4WeightConfig,
        )

        config = NVFP4DynamicActivationNVFP4WeightConfig(
            use_dynamic_per_tensor_scale=True,
            use_triton_kernel=True,
        )
    else:
        from torchao.quantization.granularity import PerRow
        from torchao.quantization.quant_primitives import MappingType
        from torchao.quantization.quant_api import (
            Int8DynamicActivationInt8WeightConfig,
        )

        config = Int8DynamicActivationInt8WeightConfig(
            granularity=PerRow(),
            act_mapping_type=MappingType.SYMMETRIC,
            set_inductor_config=False,
        )
    return TorchAoConfig(config, modules_to_not_convert=list(exclusions))


def derive_linear_ownership(
    model,
    targets,
    *,
    min_layer_size: int = 0,
    residual_match: Callable[[str], bool] | None = None,
    is_linear=None,
) -> LinearOwnership:
    """Classify linear leaves for native streaming and post-load ownership."""

    if is_linear is None:
        from torch import nn

        def is_linear(module):
            return isinstance(module, nn.Linear)

    targets = tuple(dict.fromkeys(targets))
    for target in targets:
        try:
            model.get_submodule(target)
        except (AttributeError, KeyError) as exc:
            raise RuntimeError(f"target mapping unavailable: model structure is missing '{target}'") from exc

    def targeted(name):
        return any(not target or name == target or name.startswith(f"{target}.") for target in targets)

    exclusions = []
    streamed = []
    residual = []
    for name, module in model.named_modules():
        if not name or not is_linear(module):
            continue
        too_small = min_layer_size > 0 and min(module.in_features, module.out_features) < min_layer_size
        if not targeted(name) or too_small:
            exclusions.append(name)
        elif residual_match is not None and residual_match(name):
            exclusions.append(name)
            residual.append(name)
        else:
            streamed.append(name)
    return LinearOwnership(
        exclusions=tuple(exclusions),
        streamed=tuple(streamed),
        residual=tuple(residual),
    )


def derive_linear_exclusions(
    model,
    targets,
    *,
    min_layer_size: int = 0,
    is_linear=None,
) -> list[str]:
    """Translate positive target prefixes and size gates to Diffusers exclusions."""

    ownership = derive_linear_ownership(
        model,
        targets,
        min_layer_size=min_layer_size,
        is_linear=is_linear,
    )
    return list(ownership.exclusions)


def _precision_override_matcher(targets, prefixes, suffixes):
    targets = tuple(targets)
    prefixes = tuple(prefixes)
    suffixes = tuple(suffixes)

    def matches(name):
        for target in targets:
            if not module_path_is_covered(name, target):
                continue
            local_name = name if not target else name[len(target) :].lstrip(".")
            if prefixes and local_name.startswith(prefixes):
                return True
            if suffixes and local_name.endswith(suffixes):
                return True
        return False

    return matches


def _unsupported_error(contract):
    module = import_module(contract.requested_format.__class__.__module__)
    return getattr(module, "UnsupportedLoadContract", ValueError)


def select_format_backend(
    contract,
    *,
    capabilities: FormatBackendCapabilities,
    hybrid: bool = False,
):
    format_value = contract.requested_format.value
    backend_value = contract.selected_backend.value
    error = _unsupported_error(contract)
    if format_value not in {
        "fp4",
        "fp8_fp4",
        "fp6",
        "fp4_fp6",
        "a6w4",
        "fp4_a6w4",
        "int8",
    }:
        return None
    if format_value in {"a6w4", "fp4_a6w4"}:
        if backend_value != "aiter":
            raise error(f"{format_value} is available only through AITER")
        if not capabilities.aiter_a6w4:
            reason = capabilities.aiter_a6w4_reason or "backend unavailable"
            raise error(f"AITER A6W4 backend is unavailable: {reason}")
        if hybrid and format_value == "a6w4":
            raise error("Pure A6W4 cannot use a low/high GEMM schedule")
        if format_value == "a6w4":
            return AiterMixedMxfpBackendAdapter(
                backend=contract.selected_backend,
                format_=contract.requested_format,
            )
        if not capabilities.aiter_mxfp4:
            raise error(
                "AITER MXFP4 backend for the low tier is unavailable: "
                f"{capabilities.aiter_mxfp4_reason or 'backend unavailable'}"
            )
        return AiterMxfp4BackendAdapter(
            backend=contract.selected_backend,
            format_=contract.requested_format,
            native_unavailable_reason=MXFP4_STREAMING_FALLBACK,
            use_a6w4_for_overrides=True,
        )
    if format_value in {"fp6", "fp4_fp6"}:
        if backend_value != "aiter":
            raise error(f"{backend_value} cannot store {format_value}; MXFP6 is AITER-only")
        if not capabilities.aiter_mxfp6:
            reason = capabilities.aiter_mxfp6_reason or "backend unavailable"
            raise error(f"AITER MXFP6 backend is unavailable: {reason}")
        if hybrid and format_value == "fp6":
            raise error("Pure MXFP6 cannot use a low/high GEMM schedule")
        if format_value == "fp6":
            return AiterMxfp6BackendAdapter(
                backend=contract.selected_backend,
                format_=contract.requested_format,
                native_unavailable_reason=MXFP6_STREAMING_FALLBACK,
            )
        if not capabilities.aiter_mxfp4:
            reason = capabilities.aiter_mxfp4_reason or "backend unavailable"
            raise error(f"AITER MXFP4 backend for mixed FP4+FP6 is unavailable: {reason}")
        return AiterMxfp4BackendAdapter(
            backend=contract.selected_backend,
            format_=contract.requested_format,
            native_unavailable_reason=MXFP4_STREAMING_FALLBACK,
            use_fp6_for_overrides=True,
        )
    if format_value == "int8":
        if backend_value == "aiter":
            if not capabilities.aiter_int8:
                reason = capabilities.aiter_int8_reason or "backend unavailable"
                raise error(f"AITER INT8 backend is unavailable: {reason}")
            return AiterInt8BackendAdapter(
                backend=contract.selected_backend,
                format_=contract.requested_format,
                native_unavailable_reason=AITER_INT8_STREAMING_FALLBACK,
            )
        if backend_value != "torchao" or not capabilities.torchao_int8:
            reason = capabilities.torchao_int8_reason or "backend unavailable"
            raise error(f"TorchAO INT8 backend is unavailable: {reason}")
        return TorchaoInt8BackendAdapter(
            backend=contract.selected_backend,
            format_=contract.requested_format,
            native_transformer_streaming=capabilities.torchao_int8_streaming,
            native_unavailable_reason=capabilities.torchao_int8_streaming_reason,
        )
    if backend_value == "torchao":
        if not capabilities.torchao_nvfp4:
            reason = capabilities.torchao_nvfp4_reason or "backend unavailable"
            raise error(f"NVFP4 backend is unavailable: {reason}")
        if hybrid:
            raise error(
                "CUDA NVFP4 does not implement the runtime hybrid FP8/FP4 "
                "schedule; disable --use_hybrid_gemm_schedule or use "
                "ROCm with AITER MXFP4"
            )
        return TorchaoNvfp4BackendAdapter(
            backend=contract.selected_backend,
            format_=contract.requested_format,
            native_transformer_streaming=capabilities.torchao_nvfp4_streaming,
            native_unavailable_reason=capabilities.torchao_nvfp4_streaming_reason,
        )
    if backend_value == "aiter":
        if not capabilities.aiter_mxfp4:
            reason = capabilities.aiter_mxfp4_reason or "backend unavailable"
            raise error(f"AITER MXFP4 backend is unavailable: {reason}")
        return AiterMxfp4BackendAdapter(
            backend=contract.selected_backend,
            format_=contract.requested_format,
            native_unavailable_reason=MXFP4_STREAMING_FALLBACK,
        )
    raise error(f"{backend_value} cannot store {format_value}")


def select_mxfp6_backend(
    contract,
    *,
    capabilities: FormatBackendCapabilities,
):
    """Select the MXFP6 owner used for mixed-mode FP8 remainders."""

    error = _unsupported_error(contract)
    if contract.selected_backend.value != "aiter":
        raise error("MXFP6 storage is AITER-only")
    if not capabilities.aiter_mxfp6:
        reason = capabilities.aiter_mxfp6_reason or "backend unavailable"
        raise error(f"AITER MXFP6 backend is unavailable: {reason}")
    format_enum = contract.requested_format.__class__
    return AiterMxfp6BackendAdapter(
        backend=contract.selected_backend,
        format_=format_enum.FP6,
        native_unavailable_reason=MXFP6_STREAMING_FALLBACK,
    )


def select_mixed_mxfp_backend(
    contract,
    *,
    capabilities: FormatBackendCapabilities,
):
    """Select the A6W4 owner used for a tiered profile's high targets."""
    error = _unsupported_error(contract)
    if contract.selected_backend.value != "aiter":
        raise error("A6W4 storage is AITER-only")
    if not capabilities.aiter_a6w4:
        reason = capabilities.aiter_a6w4_reason or "backend unavailable"
        raise error(f"AITER A6W4 backend is unavailable: {reason}")
    format_enum = contract.requested_format.__class__
    return AiterMixedMxfpBackendAdapter(
        backend=contract.selected_backend,
        format_=format_enum.A6W4,
    )


def _descriptor(adapter, component_name, mode, fallback=None):
    return FormatLoadDescriptor(
        requested_format=adapter.format.value,
        selected_backend=adapter.backend.value,
        storage_semantics=adapter.storage_semantics,
        materialization_mode=mode,
        parameter_semantics=adapter.parameter_semantics,
        auxiliary_state_semantics=adapter.auxiliary_state_semantics,
        trainability=adapter.trainability,
        serialization=adapter.serialization,
        fallback_reason=fallback,
        component_name=component_name,
    )


def prepare_native_transformer_format_load(
    adapter,
    *,
    component_name,
    targets,
    stream_quant,
    model_factory=None,
    precision_prefixes=(),
    precision_suffixes=(),
    hybrid=False,
) -> PreparedFormatLoad:
    targets = tuple(targets)
    if not stream_quant:
        fallback = "streaming disabled by the runner"
    elif not targets:
        fallback = f"{component_name} has no {adapter.format.value.upper()} targets"
    elif isinstance(adapter, AiterMxfp4BackendAdapter):
        fallback = adapter.native_unavailable_reason or MXFP4_STREAMING_FALLBACK
    elif isinstance(adapter, AiterMxfp6BackendAdapter):
        fallback = adapter.native_unavailable_reason or MXFP6_STREAMING_FALLBACK
    elif isinstance(adapter, TorchaoNvfp4BackendAdapter) and hybrid:
        fallback = "native NVFP4 streaming cannot preserve hybrid FP8/FP4 ownership"
    else:
        residual_match = (
            _precision_override_matcher(targets, precision_prefixes, precision_suffixes)
            if isinstance(adapter, TorchaoNvfp4BackendAdapter) and (precision_prefixes or precision_suffixes)
            else None
        )
        try:
            config, ownership = adapter.transformer_stream_plan(
                targets,
                model_factory=model_factory,
                residual_match=residual_match,
            )
        except Exception as exc:
            fallback = str(exc)
        else:
            return PreparedFormatLoad(
                descriptor=_descriptor(adapter, component_name, "streaming"),
                quantization_config=config,
                streamed_targets=(ownership.streamed if ownership.residual else targets),
                residual_targets=ownership.residual,
            )
    return PreparedFormatLoad(descriptor=_descriptor(adapter, component_name, "post_load", fallback))


def describe_blockwise_format_load(
    adapter,
    *,
    component_name,
    targets,
    wrap_attrs,
) -> FormatLoadDescriptor:
    targets = tuple(targets)
    wrap_attrs = tuple(wrap_attrs)
    if not targets:
        return _descriptor(
            adapter,
            component_name,
            "post_load",
            f"{component_name} has no {adapter.format.value.upper()} targets",
        )
    if not wrap_attrs or not any(module_paths_overlap(target, attr) for target in targets for attr in wrap_attrs):
        return _descriptor(
            adapter,
            component_name,
            "post_load",
            "quantization targets do not align with streamed transformer blocks",
        )
    return _descriptor(adapter, component_name, "blockwise")


def plan_eager_blockwise_fallback(
    *,
    prepared,
    targets,
    wrap_attrs,
    world_size: int,
    standard_loader: bool,
    offload_requested: bool,
) -> EagerBlockwisePlan:
    """Decide whether an eager post-load fallback can use local block filling."""

    if getattr(prepared.descriptor, "requested_format", None) in {
        "a6w4",
        "fp4_a6w4",
    }:
        return EagerBlockwisePlan(False, "A6W4 requires ordinary eager post-load conversion")
    if prepared.descriptor.materialization_mode != "post_load":
        return EagerBlockwisePlan(False, "native loading already owns materialization")
    if world_size != 1:
        return EagerBlockwisePlan(False, "local blockwise loading requires one rank")
    if not standard_loader:
        return EagerBlockwisePlan(False, "loader does not expose the standard checkpoint seam")
    if offload_requested:
        return EagerBlockwisePlan(False, "local blockwise loading does not support offload")
    targets = tuple(targets)
    wrap_attrs = tuple(wrap_attrs)
    if not targets or not wrap_attrs:
        return EagerBlockwisePlan(False, "quantization targets or wrap attributes are empty")
    if not all(any(module_path_is_covered(target, attr) for attr in wrap_attrs) for target in targets):
        return EagerBlockwisePlan(
            False,
            "quantization targets are not fully owned by streamed transformer blocks",
        )
    return EagerBlockwisePlan(True)


def validate_format_fsdp_placement(
    contract,
    adapter,
    *,
    capabilities: FormatBackendCapabilities,
    required: bool,
) -> None:
    if not required or adapter is None:
        return
    if isinstance(adapter, TorchaoNvfp4BackendAdapter):
        available = capabilities.torchao_nvfp4_fsdp
        reason = capabilities.torchao_nvfp4_fsdp_reason
        label = "TorchAO NVFP4 tensor subclass"
    elif isinstance(adapter, TorchaoInt8BackendAdapter):
        available = capabilities.torchao_int8_fsdp
        reason = capabilities.torchao_int8_fsdp_reason
        label = "TorchAO INT8 tensor subclass"
    elif isinstance(adapter, AiterMxfp4BackendAdapter):
        available = capabilities.aiter_mxfp4_fsdp
        reason = capabilities.aiter_mxfp4_fsdp_reason
        label = "AITER MXFP4 packed weight"
    elif isinstance(adapter, AiterMxfp6BackendAdapter):
        available = capabilities.aiter_mxfp6_fsdp
        reason = capabilities.aiter_mxfp6_fsdp_reason
        label = "AITER MXFP6 packed weight"
    elif isinstance(adapter, AiterInt8BackendAdapter):
        available = capabilities.aiter_int8_fsdp
        reason = capabilities.aiter_int8_fsdp_reason
        label = "AITER INT8 packed weight"
    elif isinstance(adapter, AiterMixedMxfpBackendAdapter):
        available = False
        reason = "A6W4 currently requires eager materialization"
        label = "AITER A6W4 packed weight"
    else:
        return
    if not available:
        suffix = f": {reason}" if reason else ""
        raise _unsupported_error(contract)(f"{label} cannot be placed under FSDP2{suffix}")
