"""The probes that say what this machine can store, for the GEMM quantization backends.

Each adapter class in ``backend_adapters`` builds its capability record from these probes. A
probe returns ``(available, reason)``. The reason says what the probe found missing, so that a
refusal can name it.

Nothing here imports torch at module level. A probe imports the packages that it checks.
"""

import os
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Callable

from packaging.version import InvalidVersion, Version

_MIN_TORCHAO_VERSION = Version("0.15.0")

# The architectures AITER has FP4 kernels for, per its own arch_info.is_fp4_avail. Its build gate
# is wider than that (aiter/jit/core.py compiles -D__Float4_e2m1fn_x2 for anything but gfx942 when
# AITER_FP4x2 is enabled), but the kernels behind the define are narrower: the hand-written A4W4
# assembly covers gfx942 and gfx950, gemm_a4w4 then raises on gfx942, and only gfx950 carries tuned
# configs. RDNA4 has FP8 kernels and no FP4 ones. An arch off this list reaches an AITER_CHECK(false)
# that aborts the process, so it has to be refused here rather than caught at the call site.
_AITER_FP4_ARCHS = ("gfx950", "gfx1250")


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------


def on_cuda() -> bool:
    from xfuser.envs import _is_cuda

    return bool(_is_cuda())


def on_hip() -> bool:
    from xfuser.envs import _is_hip

    return bool(_is_hip())


def cuda_capability() -> tuple[int, int] | None:
    """The CUDA compute capability of the current device, or None when the device is not CUDA."""
    if not on_cuda():
        return None
    return import_module("torch").cuda.get_device_capability()


def gcn_arch_name() -> str | None:
    """The ROCm architecture of the current device, such as gfx950, or None when it is unknown."""
    from xfuser.envs import _is_npu

    if _is_npu():
        # An NPU has no gcnArchName, so the architecture probes report an unknown architecture.
        return None
    try:
        torch = import_module("torch")
        device = torch.cuda.current_device()
        return torch.cuda.get_device_properties(device).gcnArchName
    except Exception:
        return None


def _on_gfx950(
    backend: str, kernels: str, gcn_arch_probe: Callable[[], str | None] | None
) -> tuple[bool, str | None]:
    arch = (gcn_arch_probe or gcn_arch_name)()
    if arch is None:
        return False, f"cannot determine the ROCm architecture for {backend} support"
    if "gfx950" not in arch:
        return False, f"{kernels} requires gfx950, detected {arch}"
    return True, None


# ---------------------------------------------------------------------------
# TorchAO
# ---------------------------------------------------------------------------


def _torchao_version_gate() -> tuple[bool, str | None]:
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
    return True, None


def probe_torchao_config(label: str, build_config: Callable[[], object]) -> tuple[bool, str | None]:
    """Whether the installed TorchAO can build the quantization config of a backend."""
    available, reason = _torchao_version_gate()
    if not available:
        return False, reason
    try:
        quant = import_module("torchao.quantization.quant_api")
        if not callable(getattr(quant, "quantize_", None)):
            return False, f"TorchAO {label} conversion APIs are not callable"
        if build_config() is None:
            return False, f"TorchAO {label} config is unavailable"
    except Exception as exc:
        return (
            False,
            f"TorchAO {label} API probe failed: {type(exc).__name__}: {exc}",
        )
    return True, None


def probe_diffusers_config(build_stream_config: Callable[[list], object]) -> tuple[bool, str | None]:
    """Whether Diffusers can quantize each weight during a load with the config of a backend."""
    try:
        diffusers = import_module("diffusers")
        quantizer = import_module("diffusers.quantizers.torchao.torchao_quantizer")
        config = build_stream_config([])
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


def probe_torchao_fp8_accelerator(
    *,
    cuda_probe: Callable[[], bool] | None = None,
    hip_probe: Callable[[], bool] | None = None,
    cuda_capability_probe: Callable[[], tuple[int, int] | None] | None = None,
) -> tuple[bool, str | None]:
    """Validate the accelerator required by TorchAO's FP8 kernels."""
    if (hip_probe or on_hip)():
        return True, None
    if not (cuda_probe or on_cuda)():
        return False, "TorchAO FP8 requires CUDA or HIP/ROCm"
    try:
        capability = (cuda_capability_probe or cuda_capability)()
    except Exception as exc:
        return (
            False,
            f"cannot query CUDA capability for TorchAO FP8: {type(exc).__name__}: {exc}",
        )
    if capability is None or capability < (8, 9):
        observed = "unknown" if capability is None else f"{capability[0]}.{capability[1]}"
        return (
            False,
            f"TorchAO FP8 requires CUDA capability >= 8.9; observed {observed}",
        )
    return True, None


def _quantizes_parameter_by_parameter(quantizer_cls) -> bool:
    """Whether this quantizer can convert one parameter at a time during a load.

    Two surfaces express that, and which one a library exposes is not something to
    infer from its version. Transformers 5 replaced the pair Transformers 4 had
    (create_quantized_param with check_if_quantized_param) with an op-based pair
    (get_quantize_ops with param_needs_quantization), while Diffusers still carries
    the older one.
    """

    def has(*names: str) -> bool:
        return all(callable(getattr(quantizer_cls, name, None)) for name in names)

    return has("get_quantize_ops", "param_needs_quantization") or has(
        "create_quantized_param", "check_if_quantized_param"
    )


def probe_torchao_text_encoder_streaming() -> tuple[bool, str | None]:
    """Probe granular Diffusers routing to Transformers TorchAO loading."""
    try:
        diffusers_quantizers = import_module("diffusers.quantizers")
        transformers = import_module("transformers")
        quantizer_module = import_module("transformers.quantizers.quantizer_torchao")
        from .text_encoder_adapter import TextEncoderFrameworkAdapter

        quantizer_cls = getattr(quantizer_module, "TorchAoHfQuantizer")
        pipeline_cls = getattr(diffusers_quantizers, "PipelineQuantizationConfig")
        config = TextEncoderFrameworkAdapter().component_quantization_config(
            backend="torchao",
            targets=("probe",),
            exclusions=("probe",),
        )
        pipeline_config = pipeline_cls(quant_mapping={"text_encoder": config})
        available = bool(
            getattr(transformers, "TorchAoConfig", None)
            and config is not None
            and pipeline_config is not None
            and _quantizes_parameter_by_parameter(quantizer_cls)
        )
        return (
            available,
            (None if available else "Transformers TorchAO quantize-on-load methods are unavailable"),
        )
    except Exception as exc:
        return (
            False,
            f"TorchAO text-encoder framework API probe failed: {type(exc).__name__}: {exc}",
        )


def probe_torchao_float8_fsdp() -> tuple[bool, str | None]:
    """Validate xDiT's required TorchAO Float8Tensor FSDP2 patches."""
    try:
        from xfuser.core.utils.runner_utils import (
            torchao_float8_fsdp2_patches_available,
        )

        return torchao_float8_fsdp2_patches_available()
    except Exception as exc:
        return (
            False,
            f"TorchAO FSDP patch validation failed: {type(exc).__name__}: {exc}",
        )


def probe_torchao_int8_fsdp(build_config: Callable[[], object]) -> tuple[bool, str | None]:
    """Require the INT8 tensor subclass to have the gather hooks of composable FSDP."""
    try:
        torch = import_module("torch")
        quant = import_module("torchao.quantization.quant_api")
        module = torch.nn.Linear(512, 512)
        quant.quantize_(module, build_config())
        methods = ("fsdp_pre_all_gather", "fsdp_post_all_gather")
        missing = [name for name in methods if not callable(getattr(module.weight, name, None))]
        if missing:
            return False, "INT8 tensor subclass is missing " + ", ".join(missing)
    except Exception as exc:
        return False, f"INT8 FSDP probe failed: {type(exc).__name__}: {exc}"
    return True, None


# ---------------------------------------------------------------------------
# AITER
# ---------------------------------------------------------------------------


def probe_aiter_fp8() -> tuple[bool, str | None]:
    """AITER block-scale FP8 runs on RDNA4."""
    from xfuser.core.utils.runner_utils import _use_aiter_fp8_rdna4

    if _use_aiter_fp8_rdna4():
        return True, None
    return False, "AITER FP8 requires RDNA4"


def probe_aiter_transformers_streaming() -> tuple[bool, str | None]:
    from .text_encoder_adapter import probe_transformers_streaming_loader

    support = probe_transformers_streaming_loader()
    return support.available, support.reason


def probe_aiter_fp4_kernels(
    gcn_arch_probe: Callable[[], str | None] | None = None,
) -> tuple[bool, str | None]:
    """Accept only architectures AITER has FP4 kernels for."""
    if int(os.getenv("AITER_FP4x2", "1")) <= 0:
        return False, "AITER FP4 kernels are disabled by AITER_FP4x2=0"
    arch = (gcn_arch_probe or gcn_arch_name)()
    if arch is None:
        return False, "cannot determine the ROCm architecture for AITER FP4 support"
    if not any(name in arch for name in _AITER_FP4_ARCHS):
        return (
            False,
            f"AITER builds no FP4 (Float4_e2m1fn_x2) kernels for {arch}; "
            f"FP4 on ROCm requires {' or '.join(_AITER_FP4_ARCHS)}",
        )
    return True, None


def probe_aiter_mxfp4_apis(
    gcn_arch_probe: Callable[[], str | None] | None = None,
) -> tuple[bool, str | None]:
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
    return probe_aiter_fp4_kernels(gcn_arch_probe)


def probe_aiter_mxfp6_apis(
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
    return _on_gfx950("AITER MXFP6", "AITER MXFP6 ASM", gcn_arch_probe)


def probe_aiter_a6w4_apis(
    gcn_arch_probe: Callable[[], str | None] | None = None,
) -> tuple[bool, str | None]:
    """Probe the exact gfx950 AITER A6W4 surface used by xFuserA6W4Linear.

    A6W4 reads an FP4 weight through one AITER module and an FP6 activation
    through another, so both submodules and both packed layouts are checked.
    """
    if os.getenv("AITER_TRITON_ONLY", "0") == "1":
        return False, "AITER A6W4 requires AITER ASM, not AITER_TRITON_ONLY"
    try:
        a6w4 = import_module("aiter.ops.gemm_op_a6w4")
        a6w6 = import_module("aiter.ops.gemm_op_a6w6")
    except Exception as exc:  # noqa: BLE001 - report every capability probe failure
        return (
            False,
            f"AITER A6W4 import probe failed: {type(exc).__name__}: {exc}",
        )

    required = (
        ("gemm_a6w4", getattr(a6w4, "gemm_a6w4", None)),
        ("mxfp4_gemm_pack_size", getattr(a6w4, "mxfp4_gemm_pack_size", None)),
        ("quant_mxfp4_gemm_hip_out", getattr(a6w4, "quant_mxfp4_gemm_hip_out", None)),
        ("mxfp6_gemm_pack_size", getattr(a6w6, "mxfp6_gemm_pack_size", None)),
        ("quant_mxfp6_gemm", getattr(a6w6, "quant_mxfp6_gemm", None)),
    )
    missing = [name for name, value in required if not callable(value)]
    if missing:
        return (
            False,
            "missing required AITER mixed-MXFP APIs: " + ", ".join(missing),
        )

    expected_fp4 = (3 * 16384, 3 * 1024)
    expected_fp6 = (3 * 24576, 3 * 1024)
    try:
        actual_fp4 = tuple(int(value) for value in a6w4.mxfp4_gemm_pack_size(256, 128))
        actual_fp6 = tuple(int(value) for value in a6w6.mxfp6_gemm_pack_size(256, 128))
    except Exception as exc:  # noqa: BLE001
        return False, f"AITER mixed-MXFP pack-size probe failed: {exc}"
    if actual_fp4 != expected_fp4 or actual_fp6 != expected_fp6:
        return (
            False,
            f"AITER mixed-MXFP packed-layout ABI mismatch: fp4={actual_fp4}, fp6={actual_fp6}",
        )
    return _on_gfx950("AITER A6W4", "AITER A6W4 ASM", gcn_arch_probe)


def probe_aiter_int8_apis(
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
    return _on_gfx950("AITER INT8", "AITER true-INT8 FlyDSL", gcn_arch_probe)


# ---------------------------------------------------------------------------
# FSDP2
# ---------------------------------------------------------------------------


def probe_fsdp_non_float_parameters() -> tuple[bool, str | None]:
    """Require an FSDP2 that can wrap the uint8 or int8 packed weights of the AITER backends.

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
