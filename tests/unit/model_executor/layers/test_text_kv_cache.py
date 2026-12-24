"""--text_kv_cache: each block's cross-attention K and V of the text, once per generation."""

import pytest
import torch
from diffusers.models.transformers.transformer_wan import WanAttention

from xfuser.model_executor.layers import cross_kv_cache


@pytest.fixture
def cache(monkeypatch):
    for name in ("_TEXT", "_KV", "_MODULES"):
        monkeypatch.setattr(cross_kv_cache, name, {})
    return cross_kv_cache


def _cross_attention():
    torch.manual_seed(0)
    return WanAttention(dim=32, heads=2, dim_head=16, cross_attention_dim_head=16).eval()


def test_a_prompt_keeps_its_first_text_states_per_transformer(cache):
    raw, owner = torch.randn(1, 5, 32), object()

    first = cache.text_states(raw, raw * 2, owner)

    assert cache.text_states(raw, raw * 3, owner) is first
    # Wan2.2 A14B's experts have their own condition embedders.
    other = cache.text_states(raw, raw * 3, object())
    assert other is not first and torch.equal(other, raw * 3)
    cache.clear()
    assert torch.equal(cache.text_states(raw, raw * 4, owner), raw * 4)


def test_a_registered_blocks_text_k_and_v_are_projected_once(cache):
    attn = _cross_attention()
    projected = []
    attn.to_k.register_forward_hook(lambda *args: projected.append(1))
    module_id = cache.register(attn)
    text = torch.randn(1, 5, 32)

    with torch.no_grad():
        first = torch.ops.xfuser.cross_kv_cached(text, module_id)
        again = torch.ops.xfuser.cross_kv_cached(text, module_id)
        expected = (attn.norm_k(attn.to_k(text)), attn.to_v(text))

    assert len(projected) == 2  # the first call, then the reference above
    for got, ref in zip((*first, *again), (*expected, *expected)):
        torch.testing.assert_close(got, ref)
    # The callers own their outputs.
    assert first[0].data_ptr() != again[0].data_ptr()
