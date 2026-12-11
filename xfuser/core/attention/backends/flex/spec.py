"""flex_block_attn: SSTA and Sparge block masks through FlexAttention."""

from xfuser.core.attention.constraints import NO_VARLEN, SELF_ATTENTION
from xfuser.core.attention.requirements import NEVER, NOT_PLATFORM, SYMBOL
from xfuser.core.attention.spec import AttentionBackendType, Impl, Sparsity, Spec

_FLEX_BLOCK_ATTN = "flex_block_attn:flex_block_attn_func"

# flex_block_attn is a Triton package that imports under the CANN backend on
# Ascend, so a SYMBOL-only gate would admit it on an NPU that has the package;
# the SSTA and Sparge masks and the FlexAttention launch are CUDA/ROCm-only.
# NOT_PLATFORM("npu") refuses the whole family at backend selection, covering
# both flex_block (SSTA) and flex_sparge (Sparge).
_FLEX_REQUIRES = SYMBOL(_FLEX_BLOCK_ATTN) & NOT_PLATFORM("npu")

SPECS = [
    Spec(
        AttentionBackendType.FLEX_BLOCK_ATTN,
        impl=Impl("kernel:flex_block"),
        ring=NEVER,
        sparsity=Sparsity.SSTA,
        accepts=SELF_ATTENTION & NO_VARLEN,
        requires=_FLEX_REQUIRES,
    ),
    Spec(
        AttentionBackendType.FLEX_BLOCK_SPARGE,
        impl=Impl("kernel:flex_sparge"),
        ring=NEVER,
        sparsity=Sparsity.SPARGE,
        head_balanced=True,
        accepts=SELF_ATTENTION & NO_VARLEN,
        requires=_FLEX_REQUIRES,
    ),
]
