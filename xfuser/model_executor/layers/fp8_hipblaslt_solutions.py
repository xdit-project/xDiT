"""A fixed hipBLASLt solution for listed per-token FP8 GEMMs, behind XFUSER_FP8_FF_DOWN_SOLUTION=1.

The per-token FP8 linear (``fp8_per_token_linear``) runs its GEMM through AITER's hipb_mm at hipBLASLt's
heuristic choice, ``solution_index=-1``. For an (M, N, K) in ``SOLUTIONS``, the gate runs the listed
solution instead, once a check on this GPU has shown that it is the recorded kernel and, on a probe, gives
the default's output bit for bit.

The check, once per process, (M, N, K), GPU and FP8 dtype:

1. ``aiter.hipb_findallsols`` lists the index for the GEMM. hipBLASLt errors in hipb_mm end the process
   rather than raise (``CHECK_HIPBLAS_ERROR`` in AITER's ``gradlib/csrc/hipbsolgemm.cu``), so no index runs
   before it is listed.
2. ``aiter.getHipblasltKernelName`` names the recorded kernel. The indices number the kernels of one
   hipBLASLt build; another build may give the index to another kernel, or to none.
3. On a probe of the GEMM's shape (the weight of the first such linear, random FP8 codes and row scales from
   a private generator), the solution's output equals the default's bit for bit.

A key that fails keeps -1, with a warning. The check runs when a linear with the key's (N, K) loads, and
otherwise at the GEMM's first call outside a CUDA graph capture; a call captured before that takes -1.
"""

import os
from typing import Optional

import torch

from xfuser.logger import init_logger

logger = init_logger(__name__)

GATE = "XFUSER_FP8_FF_DOWN_SOLUTION"
ENABLED = os.environ.get(GATE, "0") != "0"

# hipBLASLt kernel 39527 of libhipblaslt.so.1.5 in amdsiloai/pytorch-xdit:v26.12.1, as
# getHipblasltKernelName names it (sha256 of the library 36cef852...).
_KERNEL_39527 = (
    "Cijk_Alik_Bljk_F8BS_BH_Bias_HA_S_SABV_SAV_UserArgs_MT256x256x128_MI16x16x1_CMS_SN_LDSB0_AFC0_AG0"
    "_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA1_DTLB1_DTLM0_DTVA0_DTVB0_D"
    "TVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSU0_GSUAMB_GLS0_HP"
    "LR0_ISA950_ICIW0_IU1_IA0_K1_LDSSI0_LDSTI0_LBSPPA1024_LBSPPB1024_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LP"
    "A32_LPB32_LPMXSA0_LPMXSB0_LPM0_LRVW16_LWPMn1_MIAV0_MIWT8_8_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA0_"
    "NTB0_NTC4_NTD0_NTE0_NTG0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVG0_NVMXSA0_N"
    "VMXSB0_NVM0_NVWS0_NEPBS16_NLCA1_NLCB1_ONLL0_PXCCM4_PAP0_PGL0_PGR2_PLR0_PKA1_RAP0_SGROB0_SIA3_SS1"
    "_SPO0_SRVW0_SSO1_SVW8_SKFTR0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMLWS0_TDMPLB0_TDMS0_TIN0_THn1_THA0_"
    "THB0_THC0_THD0_THE0_THG0_THMXSA0_THMXSB0_THM0_THWS0_TPSSK_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UDFMA"
    "C0_UIOFGRO0_UPLRP0_USFGRO0_USI0_VSn1_VWA8_VWB8_WSGRA0_WSGRB0_WS64_WAH_WG32_8_1_WGMXCC2_WQS0"
)

# (M, N, K) of hipb_mm's GEMM -> (solution index, kernel name). FLUX.3 klein base's feed-forward down GEMM
# (N 3,072, K 9,216) at 4,116 rows per GPU: 2048x2048 under Ulysses 4 with an 80-token text window. At
# 4,096 rows, on an MI350X, the default was faster (100.5 against 107.3 us).
SOLUTIONS = {(4116, 3072, 9216): (39527, _KERNEL_39527)}

# (key, device, FP8 dtype) -> the index the check passed, or -1.
_checked: dict = {}
# The keys whose first call on a listed solution this process has logged.
_announced: set = set()


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _bare(name) -> str:
    """A kernel name without its code object's ``.kd`` suffix."""
    name = str(name)
    return name[:-3] if name.endswith(".kd") else name


def _refusal(
    aiter, key: tuple, index: int, kernel: str, weight: torch.Tensor, weight_scale: torch.Tensor
) -> Optional[str]:
    """None where solution ``index`` passes the check (the module docstring) for ``key``, else why not."""
    m, _, k = key
    device = weight.device
    codes = torch.zeros((m, k), dtype=torch.uint8, device=device).view(weight.dtype)
    rows = torch.ones((m, 1), dtype=torch.float32, device=device)
    listed = aiter.hipb_findallsols(
        codes, weight.t(), out_dtype=torch.bfloat16, scaleA=rows, scaleB=weight_scale, bpreshuffle=False
    )
    if index not in {int(solution) for solution in listed}:
        return f"hipb_findallsols does not list solution {index} among its {len(listed)} for it"
    name = _bare(aiter.getHipblasltKernelName(index))
    if name != _bare(kernel):
        return f"solution {index} is {name[:80]}..., not the recorded kernel"
    generator = torch.Generator(device=device).manual_seed(0)
    fp8_max = torch.finfo(weight.dtype).max
    codes = (torch.randn((m, k), device=device, generator=generator) * fp8_max / 4).clamp_(-fp8_max, fp8_max)
    rows = torch.rand((m, 1), device=device, generator=generator) * 2**-6 + 2**-12
    operands = dict(out_dtype=torch.bfloat16, scaleA=rows, scaleB=weight_scale)
    default = aiter.hipb_mm(codes.to(weight.dtype), weight.t(), solution_index=-1, **operands)
    fixed = aiter.hipb_mm(codes.to(weight.dtype), weight.t(), solution_index=index, **operands)
    # Bits, not values: torch.equal would take -0.0 for 0.0.
    differing = int((default.view(torch.int16) != fixed.view(torch.int16)).sum())
    if differing:
        return f"solution {index} differs from the default in {differing} of {default.numel()} outputs on a probe"
    return None


def _check(aiter, key: tuple, weight: torch.Tensor, weight_scale: torch.Tensor) -> int:
    index, kernel = SOLUTIONS[key]
    try:
        reason = _refusal(aiter, key, index, kernel, weight, weight_scale)
    except Exception as error:  # noqa: BLE001 - a raised error keeps the default solution
        reason = f"the check raised {type(error).__name__}: {str(error)[:200]}"
    _checked[(key, weight.device, weight.dtype)] = -1 if reason else index
    if reason is None:
        logger.info(
            f"rank {_rank()}: the (M, N, K) = {key} FP8 GEMM runs hipBLASLt solution {index}: listed, the "
            "recorded kernel, and bitwise the default solution on a probe."
        )
    else:
        logger.warning(f"rank {_rank()}: the (M, N, K) = {key} FP8 GEMM keeps hipBLASLt's default solution: {reason}.")
    return _checked[(key, weight.device, weight.dtype)]


def solution_index(aiter, m: int, weight: torch.Tensor, weight_scale: torch.Tensor) -> int:
    """hipb_mm's ``solution_index`` for ``m`` rows times ``weight`` [N, K]: the listed solution once its check
    passed, else -1. A key not checked yet is checked here, unless the call is being captured."""
    key = (m, *weight.shape)
    if key not in SOLUTIONS:
        return -1
    checked = _checked.get((key, weight.device, weight.dtype))
    if checked is None:
        if weight.is_cuda and torch.cuda.is_current_stream_capturing():
            return -1
        checked = _check(aiter, key, weight, weight_scale)
    if checked >= 0 and key not in _announced:
        _announced.add(key)
        logger.info(f"rank {_rank()}: the (M, N, K) = {key} FP8 GEMM ran hipBLASLt solution {checked}.")
    return checked


def prepare(aiter, weight: torch.Tensor, weight_scale: torch.Tensor) -> None:
    """Check now, at load, each listed GEMM of ``weight``'s (N, K) not checked yet on its GPU: a GEMM whose
    first call is captured in a CUDA graph would otherwise keep -1 in that graph."""
    for key in SOLUTIONS:
        if key[1:] == tuple(weight.shape) and (key, weight.device, weight.dtype) not in _checked:
            _check(aiter, key, weight, weight_scale)
