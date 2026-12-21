"""Z-Image's attention processor on the token-major Ulysses exchange.

When the Ulysses exchange is a bare all-to-all, the processor hands Q/K/V to ``USP_bshd`` as send buffers
(``ulysses_layout``, whose own tests pin that the layout is exact). These tests pin when the processor
picks that path and what it passes on.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_z_image")

from xfuser.model_executor.layers.ulysses_layout import from_send_layout, to_send_layout  # noqa: E402
from xfuser.model_executor.models.transformers import transformer_z_image as z_image  # noqa: E402
from xfuser.model_executor.models.transformers.transformer_z_image import (  # noqa: E402
    xFuserZSingleStreamAttnProcessor,
)


def _attn(heads, head_dim):
    torch.manual_seed(1)
    dim = heads * head_dim
    return SimpleNamespace(
        heads=heads,
        to_q=torch.nn.Linear(dim, dim, bias=False),
        to_k=torch.nn.Linear(dim, dim, bias=False),
        to_v=torch.nn.Linear(dim, dim, bias=False),
        norm_q=None,
        norm_k=None,
        to_out=[torch.nn.Linear(dim, dim, bias=False)],
    )


def _patch(monkeypatch, *, world, plain, kv_cache=False):
    monkeypatch.setattr(z_image, "get_ulysses_parallel_world_size", lambda: world)
    monkeypatch.setattr(z_image, "plain_ulysses_exchange", lambda attn: plain and not kv_cache)

    def norm_and_rope(q, k, norm_q, norm_k, freqs, send_world=1):
        # Identity in place of the norms and RoPE; Q and K leave in the send layout when asked to.
        return (to_send_layout(q, send_world), to_send_layout(k, send_world)) if send_world > 1 else (q, k)

    monkeypatch.setattr(z_image, "flydsl_fused_qk_norm_rope", norm_and_rope)


def test_processor_exchanges_token_major_when_the_exchange_is_plain(monkeypatch):
    attn, hidden = _attn(6, 4), torch.randn(2, 5, 24)
    seen = {}

    def attention_returning_value(query, key, value, attention_kwargs=None, batch=1, heads=None):
        seen.update(shape=tuple(query.shape), kwargs=attention_kwargs, batch=batch, heads=heads)
        assert query.shape == key.shape == value.shape
        # An attention that returns V: after both exchanges a rank holds its own tokens' V for every head.
        return from_send_layout(value, batch, heads)

    _patch(monkeypatch, world=4, plain=True)
    monkeypatch.setattr(z_image, "USP_bshd", attention_returning_value)
    monkeypatch.setattr(z_image, "USP", lambda *args, **kwargs: pytest.fail("head-major USP on a plain exchange"))
    kwargs = {"valid_kv_len": 37}

    out = xFuserZSingleStreamAttnProcessor(attention_kwargs=kwargs)(attn, hidden)

    # 6 heads -> 8, two per rank, the batch of 2 folded in.
    assert seen == {"shape": (4, 5, 2 * 2, 4), "kwargs": kwargs, "batch": 2, "heads": 6}
    torch.testing.assert_close(out, attn.to_out[0](attn.to_v(hidden)))


@pytest.mark.parametrize("plain, kv_cache", [(False, False), (True, True)], ids=["not-plain", "kv-cache"])
def test_processor_keeps_head_major_usp_otherwise(monkeypatch, plain, kv_cache):
    attn, hidden = _attn(6, 4), torch.randn(2, 5, 24)
    seen = {}

    def usp_returning_value(query, key, value, **kwargs):
        seen.update(shape=tuple(query.shape), attn_layer=kwargs["attn_layer"])
        return value

    _patch(monkeypatch, world=4, plain=plain, kv_cache=kv_cache)
    monkeypatch.setattr(z_image, "USP", usp_returning_value)
    monkeypatch.setattr(z_image, "USP_bshd", lambda *args, **kwargs: pytest.fail("token-major exchange"))

    out = xFuserZSingleStreamAttnProcessor(attention_kwargs=None)(attn, hidden)

    assert seen == {"shape": (2, 8, 5, 4), "attn_layer": attn}  # [B, H padded to 8, S/P, D], module passed on
    torch.testing.assert_close(out, attn.to_out[0](attn.to_v(hidden)))


def test_processor_keeps_head_major_usp_for_a_key_padding_mask(monkeypatch):
    """The mask differs per batch row, and the token-major exchange folds the rows into the heads."""
    attn, hidden = _attn(6, 4), torch.randn(2, 5, 24)
    mask = torch.ones(2, 1, 1, 20, dtype=torch.bool)
    seen = {}

    def usp_returning_value(query, key, value, **kwargs):
        seen.update(shape=tuple(query.shape), kwargs=kwargs["attention_kwargs"])
        return value

    _patch(monkeypatch, world=4, plain=True)
    monkeypatch.setattr(z_image, "USP", usp_returning_value)
    monkeypatch.setattr(z_image, "USP_bshd", lambda *args, **kwargs: pytest.fail("token-major exchange"))

    out = xFuserZSingleStreamAttnProcessor(attention_kwargs={"valid_kv_len": 19})(attn, hidden, attention_mask=mask)

    assert seen["shape"] == (2, 8, 5, 4)
    assert seen["kwargs"]["attn_mask"] is mask
    assert seen["kwargs"]["valid_kv_len"] is None
    torch.testing.assert_close(out, attn.to_out[0](attn.to_v(hidden)))


def test_processor_without_ulysses_is_unchanged(monkeypatch):
    attn, hidden = _attn(6, 4), torch.randn(2, 5, 24)
    seen = {}

    def usp_returning_value(query, key, value, **kwargs):
        seen.update(shape=tuple(query.shape))
        return value

    _patch(monkeypatch, world=1, plain=False)
    monkeypatch.setattr(z_image, "USP", usp_returning_value)

    out = xFuserZSingleStreamAttnProcessor(attention_kwargs=None)(attn, hidden)

    assert seen == {"shape": (2, 6, 5, 4)}
    torch.testing.assert_close(out, attn.to_out[0](attn.to_v(hidden)))


def test_norm_and_rope_fall_back_into_the_send_layout():
    """Off the fused kernel's envelope (here: CPU) Q and K still leave in the layout that was asked for."""
    from xfuser.model_executor.layers.fused_qk_rope_zimage_flydsl import _reference, flydsl_fused_qk_norm_rope

    torch.manual_seed(2)
    query, key = torch.randn(2, 6, 6, 8), torch.randn(2, 6, 6, 8)
    angles = torch.randn(2, 6, 4)
    freqs = torch.polar(torch.ones_like(angles), angles)

    with torch.no_grad():
        sent = flydsl_fused_qk_norm_rope(query, key, None, None, freqs, send_world=4)
        plain = _reference(query, key, None, None, freqs)

    for got, want in zip(sent, plain):
        assert got.shape == (4, 6, 2 * 2, 8)
        torch.testing.assert_close(got, to_send_layout(want, 4), rtol=0, atol=0)
