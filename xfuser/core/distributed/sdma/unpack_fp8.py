"""The output unpack of an SDMA Ulysses call, quantized for the per-token FP8 linear that reads it
(unpack_fp8.hip, gfx950).

`ulysses.finish` assembles this rank's output rows from each head group's rows, and a per-token FP8
output projection (`fp8_per_token_linear`) quantizes every row with AITER's `per_token_quant_hip`.
`quantize` returns the codes and scales that quantization gives for the assembled rows, bit for bit,
reading each row where the head groups hold it: the assembled rows are never written.

The library is loaded with ctypes, built as the transport's is (build.py): into this package's
directory by an image build, else with hipcc on first use and cached.
"""

import ctypes
import subprocess
from typing import Optional, Sequence, Tuple

import torch

from xfuser.core.distributed.sdma.build import (
    UNPACK_FP8_ARCHS,
    UNPACK_FP8_LIB_NAME,
    UNPACK_FP8_OPTIONS,
    UNPACK_FP8_SOURCE,
    build_unpack_fp8,
    library,
)

# AITER's per-token launcher takes its one-vector-per-thread kernel, with 256 threads, for rows of
# up to 256 vectors of these widths; it sends rows of 32, 64 and 128 elements to its per-group kernel.
_VECTOR_WIDTHS = (8, 16, 32)
_GROUP_KERNEL_COLS = (32, 64, 128)
_THREADS = 256

_lib = None
# Why the library did not build or load: raised again rather than built again.
_failure: Optional[Exception] = None


def vector_width(cols: int) -> Optional[int]:
    """The elements per thread AITER's per-token FP8 kernel takes for rows of `cols`, or None where its
    launcher takes another kernel."""
    if cols in _GROUP_KERNEL_COLS:
        return None
    return next((width for width in _VECTOR_WIDTHS if cols <= width * _THREADS), None)


def unsupported(world: int, group_heads: Sequence[int], head_dim: int) -> Optional[str]:
    """Why `quantize` cannot take the rows of an exchange over `world` ranks whose head groups hold
    `group_heads` heads of `head_dim` each per rank, or None."""
    cols = world * sum(group_heads) * head_dim
    width = vector_width(cols)
    if width is None:
        return f"AITER quantizes rows of {cols} elements with another kernel"
    if head_dim % width:
        return f"a vector of {width} elements would span two heads of {head_dim}"
    return None


def load() -> ctypes.CDLL:
    """The library, built for this GPU if need be; raises (OSError, RuntimeError or
    subprocess.SubprocessError) where it cannot be built or loaded, again on every later call."""
    global _lib, _failure
    if _lib is None and _failure is None:
        try:
            _lib = _load()
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            _failure = error
    if _failure is not None:
        raise _failure
    return _lib


def _load() -> ctypes.CDLL:
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch not in UNPACK_FP8_ARCHS:
        raise RuntimeError(f"{UNPACK_FP8_SOURCE.name} runs on {', '.join(UNPACK_FP8_ARCHS)}, not {arch}")
    path = library(
        UNPACK_FP8_SOURCE, UNPACK_FP8_LIB_NAME, UNPACK_FP8_OPTIONS, build_unpack_fp8, arch, torch.version.hip
    )
    lib = ctypes.CDLL(str(path))
    i, vp = ctypes.c_int, ctypes.c_void_p
    # Codes, scales, the groups' rows and first heads; the groups, P, b, s, d and vector width; the stream.
    lib.xdit_unpack_fp8.argtypes = [vp, vp, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(i), *[i] * 6, vp]
    lib.xdit_unpack_fp8.restype = i
    return lib


def quantize(groups: Sequence[torch.Tensor], dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """The FP8 codes [b * s, P * H * d] (`dtype`, gfx950's float8_e4m3fn) and fp32 scales [b * s, 1]
    that AITER's per_token_quant_hip gives for the rows `ulysses.finish` assembles from `groups`, each
    head group's contiguous bf16 [P][b][s][h_g][d] in head order; written on the current stream."""
    world, batch, rows, _, head_dim = groups[0].shape
    first_head = [0]
    for x in groups:
        first_head.append(first_head[-1] + x.shape[3])
    cols = world * first_head[-1] * head_dim
    device = groups[0].device
    codes = torch.empty(batch * rows, cols, dtype=dtype, device=device)
    scales = torch.empty(batch * rows, 1, dtype=torch.float32, device=device)
    rc = load().xdit_unpack_fp8(
        codes.data_ptr(),
        scales.data_ptr(),
        (ctypes.c_uint64 * len(groups))(*(x.data_ptr() for x in groups)),
        (ctypes.c_int * len(first_head))(*first_head),
        len(groups),
        world,
        batch,
        rows,
        head_dim,
        vector_width(cols),
        torch.cuda.current_stream(device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"xdit_unpack_fp8 failed with {rc}")
    return codes, scales
