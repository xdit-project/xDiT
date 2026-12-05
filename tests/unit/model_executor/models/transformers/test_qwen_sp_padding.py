"""Qwen-Image keeps sequence-parallel padding out of attention."""

from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.layers.ulysses_layout import from_send_layout
from xfuser.model_executor.models.transformers import transformer_qwen as qwen


def _npu_host() -> bool:
    """This upstream CUDA/ROCm/CPU unit test cannot run on an NPU host: the
    adapted NPU path either short-circuits the probe or emits NPU-only ops /
    hits an NPU-disabled feature. On CUDA/ROCm hosts this guard is inert."""
    try:
        from xfuser.envs import _npu_is_effective

        return _npu_is_effective()
    except Exception:
        return False


def _model():
    return qwen.xFuserQwenImageTransformerWrapper(
        patch_size=2,
        in_channels=16,
        out_channels=4,
        num_layers=1,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(2, 2, 4),
    )


def _forward(model, monkeypatch, *, sp_size, image_tokens, text_tokens, fp8_comms):
    monkeypatch.setattr(qwen, "get_sequence_parallel_world_size", lambda: sp_size)
    monkeypatch.setattr(qwen, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(qwen, "get_runtime_state", lambda: SimpleNamespace(fp8_comms=fp8_comms))
    model(
        torch.ones(1, image_tokens, 16),
        encoder_hidden_states=torch.ones(1, text_tokens, 16),
        timestep=torch.tensor([0.5]),
        img_shapes=[[(1, 1, image_tokens)]],
    )


def test_an_indivisible_prompt_with_fp8_comms_names_the_prompt_length_and_the_degree(monkeypatch):
    with pytest.raises(ValueError, match=r"--use_fp8_comms needs the prompt length \(7 tokens\).*\(4\)"):
        _forward(_model(), monkeypatch, sp_size=4, image_tokens=1, text_tokens=7, fp8_comms=object())


def test_image_padding_spanning_several_shards_with_fp8_comms_is_refused(monkeypatch):
    with pytest.raises(ValueError, match=r"--use_fp8_comms needs an image whose padding fits in one shard \(got 5"):
        _forward(_model(), monkeypatch, sp_size=8, image_tokens=5, text_tokens=8, fp8_comms=object())


def _declared_kwargs(model, monkeypatch, *, sp_size, image_tokens, text_tokens):
    seen = {}

    def block(*args, **kwargs):
        seen.update(model._self_attn_kwargs)
        return kwargs["encoder_hidden_states"], kwargs["hidden_states"]

    model.transformer_blocks[0].forward = block
    monkeypatch.setattr(qwen, "gather_and_unpad", lambda x, pad_amount, dim: x)
    _forward(model, monkeypatch, sp_size=sp_size, image_tokens=image_tokens, text_tokens=text_tokens, fp8_comms=None)
    return seen


@pytest.mark.skipif(
    _npu_host(),
    reason="torch_npu is installed so diffusers routes RMSNorm to npu_rms_norm; a CPU-tensor run fails on an NPU host",
)
def test_an_indivisible_prompt_is_sharded_with_trailing_padding(monkeypatch):
    seen = _declared_kwargs(_model(), monkeypatch, sp_size=4, image_tokens=8, text_tokens=7)
    assert seen["replicated_prompt_tokens"] == 0
    assert seen["sharded_padding"] is True
    assert seen["valid_kv_len"] == 15


@pytest.mark.skipif(
    _npu_host(),
    reason="torch_npu is installed so diffusers routes RMSNorm to npu_rms_norm; a CPU-tensor run fails on an NPU host",
)
def test_a_sharded_prompt_is_declared_with_no_replicated_tokens(monkeypatch):
    seen = _declared_kwargs(_model(), monkeypatch, sp_size=4, image_tokens=8, text_tokens=8)
    assert seen["replicated_prompt_tokens"] == 0
    assert seen["sharded_padding"] is False


def _identity_attn():
    return SimpleNamespace(
        heads=2,
        to_q=torch.nn.Identity(),
        to_k=torch.nn.Identity(),
        to_v=torch.nn.Identity(),
        add_q_proj=torch.nn.Identity(),
        add_k_proj=torch.nn.Identity(),
        add_v_proj=torch.nn.Identity(),
        norm_q=None,
        norm_k=None,
        norm_added_q=None,
        norm_added_k=None,
        to_out=torch.nn.ModuleList([torch.nn.Identity()]),
        to_add_out=torch.nn.Identity(),
    )


def _padded_processor():
    return qwen.xFuserQwenDoubleStreamAttnProcessor(
        {
            "valid_kv_len": 6,
            "replicated_prompt_tokens": 0,
            "sharded_padding": True,
            "local_image_pad_rows": 1,
            "local_text_pad_rows": 1,
        }
    )


def test_padded_streams_are_reordered_behind_real_tokens_without_replication(monkeypatch):
    seen = {}

    def usp(query, key, value, **kwargs):
        seen.update(query=query, key=key, value=value, kwargs=kwargs)
        return query

    monkeypatch.setattr(qwen, "USP", usp)
    monkeypatch.setattr(qwen, "plain_ulysses_exchange", lambda attn: False)
    attn = _identity_attn()
    processor = _padded_processor()

    input_image = torch.randn(1, 4, 8)
    input_text = torch.randn(1, 4, 8)
    image, text = processor(
        attn,
        hidden_states=input_image,
        encoder_hidden_states=input_text,
    )

    assert seen["query"].shape[2] == 8
    assert seen["key"].shape[2] == 8
    assert seen["value"].shape[2] == 8
    assert seen["kwargs"].get("joint_query") is None
    assert seen["kwargs"].get("joint_key") is None
    torch.testing.assert_close(image, input_image)
    torch.testing.assert_close(text, input_text)


def _token_major(monkeypatch, world):
    seen = {}

    def usp_bshd(query, key, value, attention_kwargs=None, batch=1, heads=None):
        seen.update(query=query, kwargs=attention_kwargs, batch=batch, heads=heads)
        return from_send_layout(query, batch, heads)

    def usp(query, key, value, **kwargs):
        seen.update(usp=True)
        return query

    monkeypatch.setattr(qwen, "USP_bshd", usp_bshd)
    monkeypatch.setattr(qwen, "USP", usp)
    monkeypatch.setattr(qwen, "plain_ulysses_exchange", lambda attn: True)
    monkeypatch.setattr(qwen, "get_ulysses_parallel_world_size", lambda: world)
    return seen


def test_a_plain_exchange_sends_the_padded_streams_token_major(monkeypatch):
    seen = _token_major(monkeypatch, world=2)
    processor = _padded_processor()
    input_image = torch.randn(1, 4, 8)
    input_text = torch.randn(1, 4, 8)
    image, text = processor(_identity_attn(), hidden_states=input_image, encoder_hidden_states=input_text)

    # 8 local tokens, 2 heads of 4 over 2 ranks: one head per destination rank.
    assert seen["query"].shape == (2, 8, 1, 4)
    assert seen["batch"] == 1
    assert seen["heads"] == 2
    assert seen["kwargs"] is processor.attention_kwargs
    assert "usp" not in seen
    torch.testing.assert_close(image, input_image)
    torch.testing.assert_close(text, input_text)


def test_a_plain_exchange_folds_an_unpacked_batch_into_the_heads(monkeypatch):
    seen = _token_major(monkeypatch, world=2)
    processor = qwen.xFuserQwenDoubleStreamAttnProcessor({"indices_k": None})
    input_image = torch.randn(2, 4, 8)
    input_text = torch.randn(2, 4, 8)
    image, text = processor(_identity_attn(), hidden_states=input_image, encoder_hidden_states=input_text)

    # 8 local tokens, 2 batch entries times one head per destination rank.
    assert seen["query"].shape == (2, 8, 2, 4)
    assert seen["batch"] == 2
    assert "usp" not in seen
    torch.testing.assert_close(image, input_image)
    torch.testing.assert_close(text, input_text)


def test_per_row_key_packing_keeps_the_head_major_exchange(monkeypatch):
    seen = _token_major(monkeypatch, world=2)
    processor = qwen.xFuserQwenDoubleStreamAttnProcessor({"indices_k": torch.arange(16)})
    input_image = torch.randn(2, 4, 8)
    input_text = torch.randn(2, 4, 8)
    image, text = processor(_identity_attn(), hidden_states=input_image, encoder_hidden_states=input_text)

    assert seen == {"usp": True}
    torch.testing.assert_close(image, input_image)
    torch.testing.assert_close(text, input_text)
