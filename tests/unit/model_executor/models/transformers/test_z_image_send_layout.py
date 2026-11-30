"""Z-Image's token-major Ulysses send layout.

When the Ulysses exchange is a bare all-to-all, the attention processor hands Q/K/V to ``USP_bshd`` in
``[P, S/P, B * H'/P, D]``: chunk ``p`` holds this rank's tokens for the heads rank ``p`` owns, with the
batch folded into the head axis and ``H`` rounded up to the Ulysses degree with zero heads. These tests
pin that the layout is exact (simulated ranks, no process group) and when the processor picks it.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_z_image")

from xfuser.model_executor.models.transformers import transformer_z_image as z_image  # noqa: E402
from xfuser.model_executor.layers.fused_qk_rope_zimage_flydsl import to_send_layout  # noqa: E402
from xfuser.model_executor.models.transformers.transformer_z_image import (  # noqa: E402
    _from_send_layout,
    xFuserZSingleStreamAttnProcessor,
)


def _exchange(sends):
    """all_to_all_single over simulated ranks: rank ``p`` receives chunk ``p`` of every rank, in rank order."""
    world = len(sends)
    return [torch.cat([sends[rank][p : p + 1] for rank in range(world)]) for p in range(world)]


def _attend(q, k, v):
    """Attention over ``[B, H, S, D]``, written out so the reference does not depend on a backend."""
    weights = torch.softmax(q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5, dim=-1)
    return weights @ v


@pytest.mark.parametrize(
    "world, batch, local_len, heads, head_dim",
    [
        pytest.param(8, 2, 5, 30, 4, id="release-shape-30-heads-padded-to-32"),
        pytest.param(4, 2, 3, 30, 4, id="ulysses-4-padded"),
        pytest.param(8, 1, 4, 32, 8, id="batch-1-no-padding"),
        pytest.param(2, 3, 7, 5, 4, id="batch-3-odd-heads"),
    ],
)
def test_send_layout_gives_the_attention_of_the_whole_sequence(world, batch, local_len, heads, head_dim):
    torch.manual_seed(0)
    local_heads = -(-heads // world)
    q, k, v = (torch.randn(batch, world * local_len, heads, head_dim, dtype=torch.float64) for _ in range(3))
    expected = _attend(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    expected = expected.transpose(1, 2).flatten(2)

    received = []
    for x in (q, k, v):
        sends = [to_send_layout(x[:, r * local_len : (r + 1) * local_len], world) for r in range(world)]
        assert all(s.is_contiguous() and s.shape == (world, local_len, batch * local_heads, head_dim) for s in sends)
        received.append(_exchange(sends))

    outputs = []
    for rank in range(world):
        # What USP_bshd does on a rank: read the exchange as one BSHD tensor, attend, send token chunks back.
        q_r, k_r, v_r = (
            received[i][rank].view(1, world * local_len, batch * local_heads, head_dim).transpose(1, 2)
            for i in range(3)
        )
        out = _attend(q_r, k_r, v_r)
        outputs.append(out.transpose(1, 2).contiguous().view(world, local_len, batch * local_heads, head_dim))

    for rank, back in enumerate(_exchange(outputs)):
        got = back.transpose(0, 1).reshape(1, local_len, world * batch * local_heads * head_dim)
        got = _from_send_layout(got, batch, world, local_heads, heads)
        torch.testing.assert_close(got, expected[:, rank * local_len : (rank + 1) * local_len], rtol=0, atol=1e-12)


def test_send_layout_pads_with_zero_heads_on_the_last_rank():
    x = torch.randn(2, 3, 6, 4)
    send = to_send_layout(x, 4).view(4, 3, 2, 2, 4)  # [P, S/P, B, H'/P, D]
    assert torch.count_nonzero(send[3]) == 0  # heads 6 and 7 do not exist
    torch.testing.assert_close(send[1, :, 1], x[1, :, 2:4])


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
    monkeypatch.setattr(z_image, "_plain_ulysses_exchange", lambda: plain)
    monkeypatch.setattr(z_image, "_has_kv_cache", lambda attn: kv_cache)

    def norm_and_rope(q, k, norm_q, norm_k, freqs, send_world=1):
        # Identity in place of the norms and RoPE; Q and K leave in the send layout when asked to.
        return (to_send_layout(q, send_world), to_send_layout(k, send_world)) if send_world > 1 else (q, k)

    monkeypatch.setattr(z_image, "flydsl_fused_qk_norm_rope", norm_and_rope)


def test_processor_exchanges_token_major_when_the_exchange_is_plain(monkeypatch):
    attn, hidden = _attn(6, 4), torch.randn(2, 5, 24)
    seen = {}

    def attention_returning_value(query, key, value, attention_kwargs=None):
        seen.update(shape=tuple(query.shape), kwargs=attention_kwargs)
        assert query.shape == key.shape == value.shape
        # An attention that returns V: after both exchanges a rank holds its own tokens' V for every head.
        return value.transpose(0, 1).reshape(1, value.shape[1], -1)

    _patch(monkeypatch, world=4, plain=True)
    monkeypatch.setattr(z_image, "USP_bshd", attention_returning_value)
    monkeypatch.setattr(z_image, "USP", lambda *args, **kwargs: pytest.fail("head-major USP on a plain exchange"))
    kwargs = {"valid_kv_len": 37}

    out = xFuserZSingleStreamAttnProcessor(attention_kwargs=kwargs)(attn, hidden)

    assert seen == {"shape": (4, 5, 2 * 2, 4), "kwargs": kwargs}  # 6 heads -> 8, two per rank, batch folded in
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
