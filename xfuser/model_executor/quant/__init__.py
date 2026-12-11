"""GEMM quantization: the targets of a model, the plan of a run, and the quantize-on-load adapters.

The exports load on first access. The quantize-on-load adapters import the Diffusers and
Transformers quantizer bases, and a run that does not use them must not load them.
"""

from xfuser.compat import lazy_exports

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        ".aiter_fp8_quantizer": (
            "AiterFp8BlockScaleConfig",
            "AiterFp8BlockScaleQuantizer",
            "AiterFp8BlockScaleTEConfig",
            "AiterFp8BlockScaleTEQuantizer",
            "AITER_FP8_BLOCKSCALE_QUANT_METHOD",
            "AITER_FP8_BLOCKSCALE_TE_QUANT_METHOD",
            "register_diffusers_fp8_quantizer",
            "register_transformers_fp8_quantizer",
        ),
    },
)
