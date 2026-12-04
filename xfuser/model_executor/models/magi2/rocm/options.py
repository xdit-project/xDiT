"""The MAGI-2 runtime options, filled once by the xDiT runner (runner_models/magi2.py) from xDiT's own
configuration, and read by the model and the ROCm kernels. No environment variables: every choice comes from
an xDiT CLI / config flag or is the best available kernel.

    xDiT flag                                        MAGI-2 option
    --ulysses_a2a sdma                               attention all-to-alls and the expert-parallel MoE
                                                     dispatch/return on the SDMA engines (shared experts
                                                     overlapping the MoE round trip)
    --ulysses_sdma_overlap_qkv                       K/V sent before Q is projected (early K/V)
    --use_fp8_comms                                  attention output returned as FP8 (+ per token/head scale)
    --attention_backend AITER | AITER_BF16 | AITER_BF16FP8 | AITER_I8FP8 | AITER_MXFP8 | AITER_MXFP6 |
                        AITER_F8F6 | AITER_F6F6 | AITER_F6F4 | AITER_MXFP4
                                                     attention kernel and format (AITER = MHA v3, the
                                                     others MHA v4; default AITER_BF16, the quantized
                                                     formats are opt-in)
    --gemm_quantization none | fp6                   fp6: A6W6 (MXFP6) linear_qkv and linear_proj, MXFP6
                                                     (W6A6) MoE experts; none: bf16 everywhere
                                                     (QUANT_TARGETS; MAGI-2's split keeps split/merge
                                                     and the shared experts bf16)
    --use_parallel_vae                               turbo VAE windows decoded across the ranks
    --height / --width above the preview size        the 1080p-class refiner stage, to that size

Always on when the kernels are available (ROCm gfx950): the fused QK-norm/RoPE prologue and gate epilogue,
AITER mHC, the fused FlyDSL router and MoE, the refiner's fused kernels. Elsewhere the vendored reference paths
run.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import FrozenSet, Optional, Tuple

import torch

QUANT_TARGETS = ("linear_proj", "linear_qkv", "split_linear", "merge_linear", "shared_expert", "moe_experts")
# The targets --gemm_quantization fp6 keeps in bf16: the split/merge linears and shared experts overlap the
# expert-parallel SDMA round trip, so A6W6 there is hidden (all three with linear_qkv: -1.8% e2e; linear_qkv
# alone: -1.5%, 4-step PSNR unchanged).
DEFAULT_HIGH_PRECISION = frozenset({"split_linear", "merge_linear", "shared_expert"})
ATTENTION_FORMATS = {
    "AITER": ("v3", "BF16"),
    "AITER_BF16": ("v4", "BF16"),
    "AITER_BF16FP8": ("v4", "BF16FP8"),
    "AITER_I8FP8": ("v4", "I8FP8"),
    "AITER_MXFP8": ("v4", "MXFP8"),
    "AITER_MXFP6": ("v4", "MXFP6"),
    "AITER_F8F6": ("v4", "F8F6"),
    "AITER_F6F6": ("v4", "F6F6"),
    "AITER_F6F4": ("v4", "F6F4"),
    "AITER_MXFP4": ("v4", "MXFP4"),
}


def rocm() -> bool:
    return torch.version.hip is not None and torch.cuda.is_available()


@dataclass(frozen=True)
class Magi2Options:
    # transport (--ulysses_a2a, --ulysses_sdma_overlap_qkv, --use_fp8_comms)
    sdma: bool = False
    early_kv: bool = False
    fp8_return: bool = False
    # attention (--attention_backend)
    attn_backend: str = "v4"
    attn_format: str = "BF16"
    # GEMM / MoE precision (--gemm_quantization, --gemm_config)
    quantized: FrozenSet[str] = field(default_factory=frozenset)  # QUANT_TARGETS in low precision
    # decode (--use_parallel_vae)
    parallel_vae: bool = False
    # refiner (--height / --width above the preview size)
    refiner_size: Optional[Tuple[int, int]] = None  # (width, height)
    # expert-parallel size for the multi-head MoE (picked from the world size, see runner)
    ep_size: int = 1
    # the ROCm kernels (on when available)
    fused_kernels: bool = False
    # MoE expert format under --gemm_quantization fp6 (AITER's one-stage fused MoE): "mxfp6" (W6A6 E2M3) or "mxfp8"
    # (kept for comparison: same quality, 1.36 vs 1.03 ms per MoE call)
    moe_format: str = "mxfp6"

    def quant(self, target: str) -> bool:
        assert target in QUANT_TARGETS, target
        return target in self.quantized


_OPTIONS = Magi2Options()


def get() -> Magi2Options:
    return _OPTIONS


def set_options(options: Magi2Options) -> None:
    global _OPTIONS
    _OPTIONS = options


def update(**changes) -> None:
    set_options(replace(_OPTIONS, **changes))
