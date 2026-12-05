"""Attention2D requests softmax statistics independently of the Ring degree."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.core.attention import registry
from xfuser.core.attention.constraints import ANY_CALL, HEAD_DIM
from xfuser.core.attention.requirements import ALWAYS
from xfuser.core.attention.spec import AttentionBackendType, Spec
from xfuser.model_executor.layers import attention2d, usp


def _recording_specs(seen):
    def kernel(query, key, value, call):
        seen.append(call)
        lse = torch.ones(query.shape[:-1]) if call.needs_lse or call.ring_world_size > 1 else None
        return query, lse

    primary = Spec(
        AttentionBackendType.CUDNN,
        impl=kernel,
        accepts=HEAD_DIM(128),
        requires=ALWAYS,
        ring=ALWAYS,
        fallback=AttentionBackendType.SDPA_FLASH,
    )
    fallback = Spec(AttentionBackendType.SDPA_FLASH, impl=kernel, accepts=ANY_CALL, requires=ALWAYS, ring=ALWAYS)
    return primary, fallback


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("ring,needs_lse", [(1, False), (1, True), (2, False)])
def test_adapter_preserves_lse_request_through_shape_fallback(monkeypatch, head_dim, ring, needs_lse):
    seen = []
    monkeypatch.setattr(usp, "_parallel_degrees", lambda: (2, ring))
    monkeypatch.setattr(usp, "_current_step", lambda: None)
    query = torch.zeros(1, 2, 3, head_dim)
    with registry.using(_recording_specs(seen)):
        if needs_lse:
            fn = usp._get_attention_function(AttentionBackendType.CUDNN, needs_lse=True)
        else:
            fn = usp._get_attention_function(AttentionBackendType.CUDNN)
        output, lse = fn(query, query, query, dropout_p=0, is_causal=False)
    torch.testing.assert_close(output, query)
    assert len(seen) == 1
    assert seen[0].ring_world_size == ring
    assert seen[0].needs_lse is needs_lse
    assert (lse is not None) is (needs_lse or ring > 1)


def test_public_usp_requests_lse_for_attention2d_without_ring(monkeypatch):
    seen = []
    runtime = SimpleNamespace(fp8_comms=None, attention_backend=AttentionBackendType.CUDNN)
    monkeypatch.setattr(usp, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(usp, "_compile_capture_bypasses_attention", lambda: False)
    monkeypatch.setattr(usp, "is_attention2d_enabled", lambda: True)
    monkeypatch.setattr(usp, "_parallel_degrees", lambda: (1, 1))
    monkeypatch.setattr(usp, "_current_step", lambda: None)
    monkeypatch.setattr(usp.usp_sdma, "selected", lambda: False)
    monkeypatch.setattr(usp, "_ft_c_input_all_to_all", lambda tensor: tensor)
    monkeypatch.setattr(usp, "_ft_c_output_all_to_all", lambda tensor: tensor)
    monkeypatch.setattr(usp, "get_attention2d_row_group", lambda: None)
    monkeypatch.setattr(usp, "get_attention2d_col_group", lambda: None)

    def distributed_boundary(fn, query, key, value, **kwargs):
        output, lse = fn(query, key, value, dropout_p=0, is_causal=False)
        assert lse is not None
        return output

    monkeypatch.setattr(attention2d, "attention2d_attn", distributed_boundary)
    query = torch.zeros(1, 2, 3, 64)
    with registry.using(_recording_specs(seen)):
        output = usp.USP(query, query, query)
    torch.testing.assert_close(output, query)
    assert len(seen) == 1
    assert seen[0].needs_lse is True
    assert seen[0].ring_world_size == 1
