"""Prompt masks retain their semantics across Qwen's sequence layouts."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("diffusers.models.transformers.transformer_qwenimage")

from xfuser.core.attention import AttentionBackendType  # noqa: E402
from xfuser.model_executor.layers import usp  # noqa: E402
from xfuser.model_executor.models.transformers import transformer_qwen as qwen  # noqa: E402


def _model():
    return qwen.xFuserQwenImageTransformerWrapper(
        patch_size=1,
        in_channels=8,
        out_channels=8,
        num_layers=1,
        attention_head_dim=8,
        num_attention_heads=4,
        joint_attention_dim=12,
        axes_dims_rope=(2, 2, 4),
    ).eval()


def _runtime(monkeypatch):
    state = SimpleNamespace(
        fp8_comms=None,
        num_pipeline_patch=1,
        attention_backend=AttentionBackendType.SDPA_FLASH,
    )
    rank = [0]
    world = [1]
    monkeypatch.setattr(qwen, "get_runtime_state", lambda: state)
    monkeypatch.setattr(usp, "get_runtime_state", lambda: state)
    monkeypatch.setattr(qwen, "runtime_state_is_initialized", lambda: True)
    monkeypatch.setattr(qwen, "get_sequence_parallel_world_size", lambda: world[0])
    monkeypatch.setattr(qwen, "get_sequence_parallel_rank", lambda: rank[0])
    monkeypatch.setattr(qwen, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(qwen, "plain_ulysses_exchange", lambda _attn: False)
    monkeypatch.setattr(qwen, "has_flydsl", lambda: False)
    # A rank's output is compared to its slice of the single-rank result below.
    monkeypatch.setattr(qwen, "gather_and_unpad", lambda tensor, _pad, dim: tensor)
    return rank, world


def _attention(query, key, value, **kwargs):
    joint_query = kwargs.get("joint_query")
    if joint_query is not None:
        query = torch.cat([joint_query, query], dim=2)
    if kwargs.get("joint_key") is not None:
        key = torch.cat([kwargs["joint_key"], key], dim=2)
        value = torch.cat([kwargs["joint_value"], value], dim=2)
    attention_kwargs = kwargs.get("attention_kwargs") or {}
    return F.scaled_dot_product_attention(query, key, value, attn_mask=attention_kwargs.get("attn_mask"))


def _inputs(image_tokens, text_tokens):
    mask = torch.ones(2, text_tokens, dtype=torch.bool)
    mask[0, 1::2] = False
    mask[1, -1] = False
    return dict(
        hidden_states=torch.randn(2, image_tokens, 8),
        encoder_hidden_states=torch.randn(2, text_tokens, 12),
        encoder_hidden_states_mask=mask,
        timestep=torch.tensor([0.5, 0.5]),
        img_shapes=[[(1, 1, image_tokens)]],
        return_dict=False,
    )


@torch.no_grad()
def test_masked_prompt_tokens_do_not_change_image_predictions_and_mask_does_not_leak(monkeypatch):
    _runtime(monkeypatch)
    monkeypatch.setattr(qwen, "USP", _attention)
    torch.manual_seed(7)
    model = _model()
    inputs = _inputs(4, 4)
    expected = model(**inputs)[0]
    changed = dict(inputs)
    changed["encoder_hidden_states"] = inputs["encoder_hidden_states"].clone()
    changed["encoder_hidden_states"][~inputs["encoder_hidden_states_mask"]] += 100 * torch.randn(12)
    torch.testing.assert_close(model(**changed)[0], expected)

    unmasked = {**changed, "encoder_hidden_states_mask": None}
    assert not torch.allclose(model(**unmasked)[0], expected)
    torch.testing.assert_close(model(**inputs)[0], expected)


@pytest.mark.parametrize("image_tokens,text_tokens,sp_size", [(4, 4, 2), (5, 3, 2), (1, 4, 4)])
@torch.no_grad()
def test_ulysses_masked_predictions_match_single_rank_for_all_stream_layouts(
    monkeypatch, image_tokens, text_tokens, sp_size
):
    rank, world = _runtime(monkeypatch)
    monkeypatch.setattr(qwen, "USP", _attention)
    torch.manual_seed(9)
    model = _model()
    inputs = _inputs(image_tokens, text_tokens)
    expected = model(**inputs)[0]
    world[0] = sp_size
    shards = {}

    def record_exchange(query, key, value, **kwargs):
        shards[rank[0]] = (key, value)
        if kwargs.get("joint_query") is not None:
            query = torch.cat([kwargs["joint_query"], query], dim=2)
        return torch.zeros_like(query)

    # Record both ranks' projections at the communication boundary without executing collectives.
    monkeypatch.setattr(qwen, "USP", record_exchange)
    for rank[0] in range(sp_size):
        model(**inputs)

    def exchange_and_attend(query, _key, _value, **kwargs):
        key = torch.cat([shards[index][0] for index in range(sp_size)], dim=2)
        value = torch.cat([shards[index][1] for index in range(sp_size)], dim=2)
        return _attention(query, key, value, **kwargs)

    monkeypatch.setattr(qwen, "USP", exchange_and_attend)
    local_tokens = (image_tokens + sp_size - 1) // sp_size
    for rank[0] in range(sp_size):
        start = rank[0] * local_tokens
        real_tokens = min(local_tokens, max(0, image_tokens - start))
        actual = model(**inputs)[0]
        torch.testing.assert_close(actual[:, :real_tokens], expected[:, start : start + real_tokens])


@pytest.mark.parametrize("unsupported", ["ring", "packing", "external-sp-mask"])
@torch.no_grad()
def test_unsupported_mask_combinations_fail_explicitly(monkeypatch, unsupported):
    _, world = _runtime(monkeypatch)
    torch.manual_seed(7)
    model = _model()
    inputs = _inputs(4, 4)
    if unsupported == "ring":
        monkeypatch.setattr(qwen, "get_ring_parallel_world_size", lambda: 2)
        message = "ring_degree=1"
    elif unsupported == "packing":
        inputs["attention_kwargs"] = {"indices_k": torch.arange(16)}
        message = "per-row key packing"
    else:
        world[0] = 2
        inputs["attention_kwargs"] = {"attention_mask": torch.ones(2, 8, dtype=torch.bool)}
        message = "encoder_hidden_states_mask"
    with pytest.raises(NotImplementedError, match=message):
        model(**inputs)
