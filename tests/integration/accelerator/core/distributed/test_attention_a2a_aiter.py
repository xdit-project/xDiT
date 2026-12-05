"""Accelerator checks for xfuser.core.distributed.attention_a2a that need AITER.

AITER cannot load without a GPU, so these checks are not unit tests.
"""

import pytest
import torch

from xfuser.core.distributed import attention_a2a

pytestmark = pytest.mark.rocm


def test_mxfp6_output_fake_uses_the_a6w6_pack_sizes():
    if not torch.cuda.is_available():
        pytest.skip("requires a ROCm device")
    gemm_op_a6w6 = pytest.importorskip("aiter.ops.gemm_op_a6w6")
    output = torch.empty(1, 9472, 5, 128, dtype=torch.bfloat16, device="meta")

    payload, scale = attention_a2a._fused_a2a_output_fake(output, "mxfp6", 0, 8, "ulysses")

    assert (payload.numel(), scale.numel()) == tuple(gemm_op_a6w6.mxfp6_gemm_pack_size(1184, 5120))
