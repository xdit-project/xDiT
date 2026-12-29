"""--text_kv_cache: each block's cross-attention K and V of the text, once per generation."""

import gc
import weakref

import pytest
import torch
from diffusers.models.transformers.transformer_wan import WanAttention

from xfuser.model_executor.layers import cross_kv_cache


@pytest.fixture
def cache(monkeypatch):
    for name in ("_TEXT", "_KV"):
        monkeypatch.setattr(cross_kv_cache, name, {})
    monkeypatch.setattr(cross_kv_cache, "_MODULES", [])
    return cross_kv_cache


def _cross_attention(seed=0):
    torch.manual_seed(seed)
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
    cache.register(attn)
    text = torch.randn(1, 5, 32)

    with torch.no_grad():
        first = cache.cached_kv(attn, text)
        again = cache.cached_kv(attn, text)
        expected = (attn.norm_k(attn.to_k(text)), attn.to_v(text))

    assert len(projected) == 2  # the first call, then the reference above
    for got, ref in zip((*first, *again), (*expected, *expected)):
        torch.testing.assert_close(got, ref)
    # The callers own their outputs.
    assert first[0].data_ptr() != again[0].data_ptr()


def test_each_block_gets_its_own_k_and_v_from_one_compiled_graph(cache):
    """The op finds its block by a graph input, so blocks that share their forward share its graph."""
    from torch._dynamo.testing import CompileCounter

    class Block(torch.nn.Module):
        def __init__(self, seed):
            super().__init__()
            self.attn2 = _cross_attention(seed)

        def forward(self, text):
            return cross_kv_cache.cached_kv(self.attn2, text)

    blocks = [Block(seed) for seed in range(3)]
    for block in blocks:
        cache.register(block.attn2)
    counter = CompileCounter()
    text = torch.randn(1, 5, 32)

    torch._dynamo.reset()
    with torch.no_grad():
        outputs = [torch.compile(block, backend=counter)(text) for block in blocks]
        expected = [(b.attn2.norm_k(b.attn2.to_k(text)), b.attn2.to_v(text)) for b in blocks]

    assert counter.frame_count == 1
    for got, ref in zip(outputs, expected):
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b)


def test_registering_a_module_does_not_keep_it_alive(cache):
    attn = _cross_attention()
    cache.register(attn)
    assert cache.is_registered(attn)
    ref = weakref.ref(attn)

    del attn
    gc.collect()

    assert ref() is None
    other = _cross_attention()
    cache.register(other)
    assert [r() for r in cache._MODULES] == [other]  # the dead reference went at the next registration
