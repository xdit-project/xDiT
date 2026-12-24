"""Activation codecs of the Attention A2A output hop.

Each codec names the AITER attention-output A2A layout that an output-projection
GEMM consumes. The transport, the startup validation, and the quantized linears
share these names.

Do not import torch or the runtime at module level. The argument parser
imports this module and must load without them, for example to show
``--help``. tests/integration/cpu/test_startup_imports.py checks this.
Thus torch loads only in the function that uses it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

E4M3_EXTERNAL_SCALE = "e4m3_external_scale"
MXFP4 = "mxfp4"
MXFP6 = "mxfp6"

# The codec that the output projection of each --gemm_quantization format consumes.
GEMM_FORMAT_OUTPUT_CODECS = {
    "fp8": E4M3_EXTERNAL_SCALE,
    "fp4": MXFP4,
    "fp6": MXFP6,
    "a6w4": MXFP6,
}
OUTPUT_CODECS = tuple(dict.fromkeys(GEMM_FORMAT_OUTPUT_CODECS.values()))
# The architectures whose output-projection GEMMs consume each codec: TorchAO FP8 runs on
# both, the MX GEMMs only on gfx950.
OUTPUT_CODEC_ARCHS = {
    E4M3_EXTERNAL_SCALE: ("gfx942", "gfx950"),
    MXFP4: ("gfx950",),
    MXFP6: ("gfx950",),
}


def e4m3_external_scale_from_amax(amax: torch.Tensor, float8_dtype: torch.dtype) -> torch.Tensor:
    """FP32 descales that TorchAO's dynamic per-tensor quantization to ``float8_dtype`` derives from ``amax``.

    ``amax`` must keep the activation dtype: TorchAO clamps and divides in that dtype
    before converting the scale to FP32.
    """
    import torch

    from xfuser.core.utils.runner_utils import FP8_ACTIVATION_SCALE_FLOOR

    scale = torch.clamp(amax, min=FP8_ACTIVATION_SCALE_FLOOR) / torch.finfo(float8_dtype).max
    return scale.to(torch.float32)
