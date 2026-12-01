"""The MiniMax-H3 attention processor under --ulysses_a2a sdma --ulysses_sdma_overlap_qkv."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip(
    "diffusers.models.transformers.transformer_minimax_h3",
    reason="installed diffusers does not include MiniMax-H3",
)
transformer_minimax_h3 = pytest.importorskip("xfuser.model_executor.models.transformers.transformer_minimax_h3")


def test_the_sdma_path_exchanges_over_the_ulysses_group_that_yunchang_set_up(monkeypatch):
    """yunchang sets up its groups after the transformer module loads; the SDMA path must use them."""
    group = object()
    monkeypatch.setitem(
        sys.modules, "yunchang.globals", SimpleNamespace(PROCESS_GROUP=SimpleNamespace(ULYSSES_PG=group))
    )
    monkeypatch.setattr(transformer_minimax_h3, "get_ulysses_parallel_world_size", lambda: 2)
    groups = []

    def grouped_qkv_attention(attn, hidden_states, norm_rope, *, backend, attention_kwargs, group):
        groups.append(group)
        return torch.zeros(1, 2, 3, 4)

    monkeypatch.setattr(transformer_minimax_h3.usp_sdma, "grouped_qkv_attention", grouped_qkv_attention)
    attn = SimpleNamespace(to_out=[nn.Identity(), nn.Identity()])
    processor = transformer_minimax_h3.xFuserMiniMaxH3SdmaAttnProcessor(use_ulysses_parallel_attention=True)

    output = processor(attn, torch.zeros(1, 3, 8))

    assert groups == [group]
    assert output.shape == (1, 3, 8)
