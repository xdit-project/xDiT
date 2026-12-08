"""Accelerator checks that compile the Attention A2A Tier-2 ops with Inductor.

The Tier-2 ops are registered for CUDA only, so these checks are not unit tests.
"""

from unittest import mock

import pytest
import torch
from torch._inductor import config as inductor_config

from xfuser.core.distributed import attention_a2a


def test_compiled_tier2_wait_passes_the_custom_op_aliasing_check():
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    if not attention_a2a._tier2_support_status()[0]:
        pytest.skip("Inductor collective lowering is unavailable")
    waited = []
    x = torch.randn(4, 8, device="cuda")

    def consume(tensor):
        waited.append(tensor)
        return tensor

    def f(x):
        return torch.ops.xfuser.fused_a2a_input_wait.default(x * 2) + 1

    torch._dynamo.reset()
    with (
        # The FX graph cache key does not cover the custom lowering, so a cached graph could hide it.
        inductor_config.patch(reorder_for_compute_comm_overlap=False, fx_graph_cache=False),
        mock.patch.object(attention_a2a, "_consume_input_collective_wait", side_effect=consume),
        torch._functorch.config.patch(error_on_custom_op_aliasing=True),
    ):
        lib = attention_a2a._register_input_collective()
        out = torch.compile(f, fullgraph=True)(x)
    torch._dynamo.reset()
    del lib

    torch.testing.assert_close(out, x * 2 + 1)
    assert len(waited) == 1
