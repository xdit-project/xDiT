"""Validate Attention2D requests before any Ulysses collective can start."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from xfuser.core.attention.spec import AttentionBackendType
from xfuser.model_executor.layers import usp


@pytest.mark.parametrize(
    "options, reason, requires_grad",
    [
        ({"is_causal": True}, "noncausal", False),
        ({"dropout_p": 0.1}, "dropout_p=0", False),
        ({"backend": AttentionBackendType.SDPA_MATH}, "mergeable", False),
        ({"attention_kwargs": {"attn_mask": torch.ones(1, 1, 4, 4)}}, "attn_mask", False),
        ({}, "inference only", True),
    ],
)
def test_unsupported_attention2d_requests_fail_before_collectives(monkeypatch, options, reason, requires_grad):
    runtime = SimpleNamespace(fp8_comms=None, attention_backend=AttentionBackendType.SDPA_FLASH)
    monkeypatch.setattr(usp, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(usp, "runtime_state_is_initialized", lambda: False)
    monkeypatch.setattr(usp, "is_attention2d_enabled", lambda: True)
    monkeypatch.setattr(usp.usp_sdma, "selected", lambda: False)
    exchange = Mock(side_effect=AssertionError("a collective started for an unsupported request"))
    monkeypatch.setattr(usp, "_ft_c_input_all_to_all", exchange)
    query = torch.randn(1, 2, 4, 8, requires_grad=requires_grad)
    with pytest.raises(NotImplementedError, match=reason):
        usp.USP(query, query, query, **options)
    exchange.assert_not_called()
