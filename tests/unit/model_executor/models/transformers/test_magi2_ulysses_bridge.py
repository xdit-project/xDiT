"""Transport padding must not become part of MAGI-2's packed attention geometry."""

import pytest
import torch
from torch.nn import functional as F

from xfuser.core.attention.backends import magi2 as backend
from xfuser.model_executor.models.transformers import transformer_magi2 as bridge


def test_unequal_cp_shards_round_trip_without_dropping_native_packed_tokens(monkeypatch):
    sizes = [3, 1]
    rank = [0]
    heads = 4
    sources = [
        torch.arange(size * heads * 2).reshape(1, size, heads, 2).bfloat16() + 100 * index
        for index, size in enumerate(sizes)
    ]
    sources[0][:, -1] = -77  # A native packed row, not zero-valued transport padding.
    monkeypatch.setattr(bridge, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_world_size", lambda: 2)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_rank", lambda: rank[0])

    def input_exchange(local):
        expected_local = F.pad(sources[rank[0]].permute(0, 2, 1, 3), (0, 0, 0, 3 - sizes[rank[0]]))
        torch.testing.assert_close(local, expected_local)
        parts = [
            F.pad(source[:, :, rank[0] * 2 : (rank[0] + 1) * 2].permute(0, 2, 1, 3), (0, 0, 0, 3 - size))
            for source, size in zip(sources, sizes)
        ]
        return torch.cat(parts, dim=2)

    def output_exchange(global_output):
        expected = input_exchange(F.pad(sources[rank[0]].permute(0, 2, 1, 3), (0, 0, 0, 3 - sizes[rank[0]])))
        torch.testing.assert_close(global_output, expected)
        return F.pad(sources[rank[0]].permute(0, 2, 1, 3), (0, 0, 0, 3 - sizes[rank[0]]))

    monkeypatch.setattr(bridge, "_ft_c_input_all_to_all", input_exchange)
    monkeypatch.setattr(bridge, "_ft_c_output_all_to_all", output_exchange)
    monkeypatch.setattr(backend, "varlen_plan", lambda *_args: object())
    calls = []

    def attention(q, k, v, **kwargs):
        expected = torch.cat(sources, dim=1).squeeze(0)[:, rank[0] * 2 : (rank[0] + 1) * 2]
        torch.testing.assert_close(v, expected)
        assert v.shape[0] == 4  # Transport pad is gone; the native -77 row remains.
        calls.append(kwargs["sink"].clone())
        return v, None

    monkeypatch.setattr(backend, "preview_attention", attention)
    hook = bridge.Magi2UlyssesAttention("preview")
    cu = torch.tensor([0, 3, 4], dtype=torch.int32)
    sinks = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    for rank[0] in range(2):
        result = hook(
            sources[rank[0]],
            sources[rank[0]],
            sources[rank[0]],
            cp_split_sizes=sizes,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            attn_sinks=sinks,
        )
        torch.testing.assert_close(result, sources[rank[0]].squeeze(0))
    torch.testing.assert_close(calls[0], sinks[:, :2])
    torch.testing.assert_close(calls[1], sinks[:, 2:])


def test_mutated_geometry_rebuilds_plan_even_when_token_count_is_unchanged(monkeypatch):
    calls, plans = [], []
    monkeypatch.setattr(bridge, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_rank", lambda: 0)
    monkeypatch.setattr(bridge, "_ft_c_input_all_to_all", lambda x: x)
    monkeypatch.setattr(bridge, "_ft_c_output_all_to_all", lambda x: x)
    monkeypatch.setattr(backend, "varlen_plan", lambda q, k: calls.append(q.clone()) or object())

    def attention(q, k, v, **kwargs):
        plans.append(kwargs["plan"])
        return v, None

    monkeypatch.setattr(backend, "preview_attention", attention)
    hook = bridge.Magi2UlyssesAttention("preview")
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    q = torch.zeros(1, 4, 4, 8)
    kwargs = {"cp_split_sizes": [4], "cu_seqlens_q": cu, "cu_seqlens_k": cu}
    hook(q, q, q, **kwargs)
    hook(q, q, q, **kwargs)
    assert plans[0] is plans[1]
    cu[1] = 3
    hook(q, q, q, **kwargs)
    assert plans[2] is not plans[0]
    assert len(calls) == 2
    assert calls[1].tolist() == [0, 3, 4]


def test_refiner_retains_compact_gqa_heads_and_official_union_metadata(monkeypatch):
    monkeypatch.setattr(bridge, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_rank", lambda: 0)
    monkeypatch.setattr(bridge, "_ft_c_input_all_to_all", lambda x: x)
    monkeypatch.setattr(bridge, "_ft_c_output_all_to_all", lambda x: x)
    monkeypatch.setattr(backend, "full_union_plan", lambda *_args, **_kwargs: object())
    q = torch.randn(1, 4, 4, 8).bfloat16()
    kv = torch.randn(1, 4, 2, 8).bfloat16()
    ranges = torch.tensor([[0, 4]], dtype=torch.int32)
    seen = []

    def attention(query, key, value, **kwargs):
        assert query.shape == (4, 4, 8)
        assert key.shape == value.shape == (4, 2, 8)
        seen.append(kwargs)
        return query, None

    monkeypatch.setattr(backend, "refiner_attention", attention)
    result = bridge.Magi2UlyssesAttention("refiner")(q, kv, kv, cp_split_sizes=[4], q_ranges=ranges, k_ranges=ranges)
    torch.testing.assert_close(result, q.squeeze(0))
    assert seen[0]["q_ranges"] is ranges
    assert seen[0]["k_ranges"] is ranges


@pytest.mark.parametrize("sink_shape", [None, (0,), (0, 4), (1, 0), (0, 2, 3)])
def test_empty_native_sink_sentinels_match_disabled_sink_attention(monkeypatch, sink_shape):
    monkeypatch.setattr(bridge, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_rank", lambda: 0)
    monkeypatch.setattr(bridge, "_ft_c_input_all_to_all", lambda x: x)
    monkeypatch.setattr(bridge, "_ft_c_output_all_to_all", lambda x: x)
    monkeypatch.setattr(backend, "varlen_plan", lambda *_args: object())
    torch.manual_seed(3)
    q, k, v = (torch.randn(1, 4, 4, 8).bfloat16() for _ in range(3))

    def attention(query, key, value, *, sink, **_kwargs):
        assert sink is None
        out = F.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0),
            key.transpose(0, 1).unsqueeze(0),
            value.transpose(0, 1).unsqueeze(0),
        )
        return out.squeeze(0).transpose(0, 1), None

    monkeypatch.setattr(backend, "preview_attention", attention)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    result = bridge.Magi2UlyssesAttention("preview")(
        q,
        k,
        v,
        cp_split_sizes=[4],
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        attn_sinks=None if sink_shape is None else torch.empty(sink_shape),
    )
    expected = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    torch.testing.assert_close(result, expected.squeeze(0).transpose(0, 1))


@pytest.mark.parametrize("sink_shape", [(4,), (1, 3), (1, 4, 1)])
def test_nonempty_invalid_sink_shapes_are_rejected_before_transport(monkeypatch, sink_shape):
    monkeypatch.setattr(bridge, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_rank", lambda: 0)

    def unexpected_transport(_tensor):
        raise AssertionError("invalid nonempty sink reached transport")

    monkeypatch.setattr(bridge, "_ft_c_input_all_to_all", unexpected_transport)
    q = torch.zeros(1, 4, 4, 8)
    with pytest.raises(ValueError, match="full \\[num_sinks, heads\\]"):
        bridge.Magi2UlyssesAttention("preview")(q, q, q, cp_split_sizes=[4], attn_sinks=torch.ones(sink_shape))


@pytest.mark.parametrize("unsupported", ["ring", "softcap", "shape"])
def test_invalid_attention_contract_fails_before_transport(monkeypatch, unsupported):
    monkeypatch.setattr(bridge, "get_ring_parallel_world_size", lambda: 2 if unsupported == "ring" else 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(bridge, "get_ulysses_parallel_rank", lambda: 0)
    q = torch.zeros(1, 2, 4, 8)
    kwargs = {"cp_split_sizes": [2], "attn_softcap": 1.0 if unsupported == "softcap" else -1.0}
    if unsupported == "shape":
        kwargs["cp_split_sizes"] = [1]
    with pytest.raises((NotImplementedError, ValueError)):
        bridge.Magi2UlyssesAttention("preview")(q, q, q, **kwargs)


@pytest.mark.parametrize("mode", ["dense", "non-FULL"])
def test_refiner_unsupported_geometry_fails_before_transport(monkeypatch, mode):
    monkeypatch.setattr(bridge, "get_ring_parallel_world_size", lambda: 1)

    def unexpected_transport(_tensor):
        raise AssertionError("unsupported Refiner geometry reached transport")

    monkeypatch.setattr(bridge, "_ft_c_input_all_to_all", unexpected_transport)
    q = torch.zeros(1, 4, 4, 8)
    kwargs = (
        {}
        if mode == "dense"
        else {
            "q_ranges": torch.tensor([[0, 4]]),
            "k_ranges": torch.tensor([[0, 4]]),
            "attn_type_map": torch.tensor([1]),
        }
    )
    with pytest.raises(NotImplementedError, match="FULL"):
        bridge.Magi2UlyssesAttention("refiner")(q, q, q, cp_split_sizes=[4], **kwargs)
