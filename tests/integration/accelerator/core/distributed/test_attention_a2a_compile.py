"""Accelerator checks that compile the Attention A2A Tier-2 ops with Inductor.

The Tier-2 ops are registered for CUDA only, so these checks are not unit tests.
"""

from types import SimpleNamespace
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
        torch.compiler.config.patch(cache_key_tag=""),
        mock.patch.object(attention_a2a, "_consume_input_collective_wait", side_effect=consume),
        torch._functorch.config.patch(error_on_custom_op_aliasing=True),
    ):
        lib = attention_a2a._register_input_collective()
        out = torch.compile(f, fullgraph=True)(x)
    torch._dynamo.reset()
    del lib

    torch.testing.assert_close(out, x * 2 + 1)
    assert len(waited) == 1


def test_compiled_tier2_collective_keeps_inductor_out_of_its_receive_buffers():
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    if not attention_a2a._tier2_support_status()[0]:
        pytest.skip("Inductor collective lowering is unavailable")
    # Persistent like AITER's receive buffers, which peers rewrite after the graph has read them.
    payload = torch.full((64, 64), 3.0, device="cuda")
    scale = torch.full((1,), 2.0, device="cuda")
    x = torch.randn(1, 4, 2, 8, device="cuda")
    y = torch.randn(64, 64, device="cuda")

    def submit_role(input, role, group, rank, pending, valid_kv_len):
        return {"results": [SimpleNamespace(payload=payload, scale=scale)], "side": torch.cuda.current_stream()}

    def fake_outputs(query, profile, world_size, valid_kv_len):
        return [None, None, query.new_empty(payload.shape)], [None, None, query.new_empty(scale.shape)]

    def f(x, y):
        received, received_scale = torch.ops.xfuser.fused_a2a_input_collective.default(
            x, x, [x], 2, "e4m3-e4m3", 0, 1, None, "group"
        )
        received = torch.ops.xfuser.fused_a2a_input_wait.default(received)
        received_scale = torch.ops.xfuser.fused_a2a_input_wait.default(received_scale)
        consumed = (received * received_scale).mean()
        # Allocated once the received tensors are dead and as large as the payload, so Inductor
        # would place it in the payload's storage if it considered that storage its own.
        return ((y * consumed) @ y).relu()

    torch._dynamo.reset()
    with (
        inductor_config.patch(reorder_for_compute_comm_overlap=False, fx_graph_cache=False),
        torch.compiler.config.patch(cache_key_tag=""),
        mock.patch.object(attention_a2a, "_require_active_profile"),
        mock.patch.object(attention_a2a.dist.distributed_c10d, "_resolve_process_group"),
        mock.patch.object(attention_a2a, "_submit_input_role", side_effect=submit_role),
        mock.patch.object(attention_a2a, "fake_packed_raw_outputs", side_effect=fake_outputs),
    ):
        lib = attention_a2a._register_input_collective()
        # Graphs cached under a lowering that predates this protection must not be reused.
        cache_key_tag = torch.compiler.config.cache_key_tag
        out = torch.compile(f, fullgraph=True)(x, y)
    torch._dynamo.reset()
    del lib

    assert cache_key_tag.startswith(attention_a2a._LOWERING_CACHE_TAG_PREFIX)
    torch.testing.assert_close(out, ((y * 6.0) @ y).relu(), rtol=1e-4, atol=1e-4)
    assert torch.equal(payload, torch.full_like(payload, 3.0))
    assert torch.equal(scale, torch.full_like(scale, 2.0))
