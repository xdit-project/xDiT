import contextlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from xfuser.model_executor.models.transformers import transformer_wan


def test_wan_self_attention_dispatches_to_dedicated_a2a_path():
    processor = transformer_wan.xFuserWanAttnProcessor()
    hidden_states = torch.empty(1)
    expected = object()

    with (
        mock.patch.object(transformer_wan, "get_fused_a2a_mode", return_value=1),
        mock.patch.object(processor, "_call_attention_a2a", return_value=expected) as a2a,
        mock.patch.object(processor, "_call_standard") as standard,
    ):
        result = processor(object(), hidden_states)

    assert result is expected
    a2a.assert_called_once()
    standard.assert_not_called()


def test_wan_cross_attention_stays_on_standard_path():
    processor = transformer_wan.xFuserWanAttnProcessor(is_cross_attention=True)
    hidden_states = torch.empty(1)
    expected = object()

    with (
        mock.patch.object(transformer_wan, "get_fused_a2a_mode", return_value=1),
        mock.patch.object(processor, "_call_attention_a2a") as a2a,
        mock.patch.object(processor, "_call_standard", return_value=expected) as standard,
    ):
        result = processor(object(), hidden_states)

    assert result is expected
    standard.assert_called_once()
    a2a.assert_not_called()


def _patch_standard_path(stack, processor, *, output_hop):
    qkv = tuple(torch.empty(1, 4, 2, 128) for _ in range(3))
    for patch in (
        mock.patch.object(transformer_wan, "get_fused_a2a_mode", return_value=0),
        mock.patch.object(transformer_wan, "use_fused_a2a_output", return_value=output_hop),
        mock.patch.object(transformer_wan, "has_flydsl", lambda: False),
        mock.patch.object(processor, "_get_qkv_projections", return_value=qkv),
        mock.patch.object(processor, "_qk_norm_rope_reference", return_value=qkv),
    ):
        stack.enter_context(patch)
    return qkv


def test_wan_self_attention_takes_the_output_hop_alone_without_the_input_hop():
    processor = transformer_wan.xFuserWanAttnProcessor()
    attn = SimpleNamespace(add_k_proj=None)
    expected = object()

    with contextlib.ExitStack() as stack:
        qkv = _patch_standard_path(stack, processor, output_hop=True)
        output_hop = stack.enter_context(
            mock.patch.object(processor, "_attend_through_output_hop", return_value=expected)
        )
        regular_attention = stack.enter_context(mock.patch.object(processor, "attention_function"))
        result = processor(attn, torch.empty(1, 4, 256))

    assert result is expected
    output_hop.assert_called_once_with(attn, *qkv)
    regular_attention.assert_not_called()


def test_wan_cross_attention_keeps_the_regular_output_exchange_under_the_output_hop():
    processor = transformer_wan.xFuserWanAttnProcessor(is_cross_attention=True)
    attn = SimpleNamespace(add_k_proj=None)
    expected = object()

    with contextlib.ExitStack() as stack:
        _patch_standard_path(stack, processor, output_hop=True)
        stack.enter_context(
            mock.patch.object(
                transformer_wan,
                "get_runtime_state",
                return_value=SimpleNamespace(get_cross_attention_backend=lambda: None),
            )
        )
        output_hop = stack.enter_context(mock.patch.object(processor, "_attend_through_output_hop"))
        stack.enter_context(mock.patch.object(processor, "attention_function", return_value=torch.empty(1, 2, 4, 128)))
        stack.enter_context(mock.patch.object(processor, "_finish_attention", return_value=expected))
        result = processor(attn, torch.empty(1, 4, 256), torch.empty(1, 8, 256))

    assert result is expected
    output_hop.assert_not_called()


def test_wan_output_hop_projects_the_exchanged_attention_output():
    processor = transformer_wan.xFuserWanAttnProcessor(attention_kwargs={"valid_kv_len": 7})
    projected = torch.randn(1, 4, 256)
    attn = SimpleNamespace(to_out=[object(), mock.Mock(side_effect=lambda hidden: hidden * 2)])
    query, key, value = (torch.randn(1, 4, 2, 128) for _ in range(3))

    with mock.patch.object(transformer_wan, "usp_attention_a2a_projected", return_value=projected) as projected_hop:
        result = processor._attend_through_output_hop(attn, query, key, value)

    assert torch.equal(result, projected * 2)
    args, kwargs = projected_hop.call_args
    assert all(torch.equal(actual, expected.transpose(1, 2)) for actual, expected in zip(args, (query, key, value)))
    assert kwargs == {
        "projection": attn.to_out[0],
        "attn_layer": attn,
        "attention_kwargs": {"valid_kv_len": 7},
        "head_balance_layer": attn,
    }


def test_wan_output_hop_requires_usp():
    processor = transformer_wan.xFuserWanAttnProcessor(use_ulysses_parallel_attention=False)
    tensor = torch.empty(1, 4, 2, 128)

    with pytest.raises(RuntimeError, match="the Attention A2A output hop requires USP"):
        processor._attend_through_output_hop(SimpleNamespace(), tensor, tensor, tensor)


def test_wan_a2a_does_not_fall_back_without_flydsl_preprocessing():
    processor = transformer_wan.xFuserWanAttnProcessor()
    attn = SimpleNamespace(add_k_proj=None)

    with (
        mock.patch.object(transformer_wan, "has_flydsl", lambda: False),
        pytest.raises(RuntimeError, match="requires the Wan FlyDSL preprocessing path"),
    ):
        processor._call_attention_a2a(
            attn,
            torch.empty(1),
            None,
            (torch.empty(1), torch.empty(1)),
        )
