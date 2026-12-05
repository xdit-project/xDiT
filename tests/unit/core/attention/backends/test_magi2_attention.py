"""Independent mathematical checks for packed sinks and exact FULL unions."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from xfuser.core.attention.backends.magi2 import (
    AttentionPlan,
    full_union_plan,
    preview_attention,
    preview_math_reference,
    preview_reference,
    refiner_reference,
    varlen_plan,
)


def _inputs(q_len=7, k_len=9, heads=4, kv_heads=2, dim=8):
    generator = torch.Generator().manual_seed(809)
    return tuple(
        torch.randn(shape, dtype=torch.float64, generator=generator)
        for shape in ((q_len, heads, dim), (k_len, kv_heads, dim), (k_len, kv_heads, dim))
    )


def _zero_value_sink_sdpa(q, k, v, sink, scale):
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    keys = torch.cat([k, torch.zeros(sink.shape[0], q.shape[1], q.shape[2], dtype=q.dtype)])
    values = torch.cat([v, torch.zeros(sink.shape[0], q.shape[1], q.shape[2], dtype=q.dtype)])
    bias = torch.zeros(q.shape[1], q.shape[0], keys.shape[0], dtype=q.dtype)
    bias[..., k.shape[0] :] = sink.T[:, None, :]
    return F.scaled_dot_product_attention(
        q.transpose(0, 1), keys.transpose(0, 1), values.transpose(0, 1), attn_mask=bias, scale=scale
    ).transpose(0, 1)


def test_multiple_raw_sink_logits_match_denominator_only_sdpa_and_gqa():
    q, k, v = _inputs()
    sinks = torch.tensor([[-2.0, 0.0, 1.0, 2.0], [3.0, -1.0, -2.0, 0.0]], dtype=q.dtype)
    cu_q, cu_k = torch.tensor([0, 2, 7]), torch.tensor([0, 4, 9])
    actual, lse = preview_reference(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, sink=sinks, softmax_scale=0.17)
    for qa, qb, ka, kb in ((0, 2, 0, 4), (2, 7, 4, 9)):
        expected = _zero_value_sink_sdpa(q[qa:qb], k[ka:kb], v[ka:kb], sinks, 0.17)
        torch.testing.assert_close(actual[qa:qb], expected)
    assert lse.shape == (4, 7)
    assert torch.isfinite(lse).all()


def test_bf16_native_oracle_preserves_intermediate_round_instead_of_math_round():
    q, k, v = (t.to(torch.bfloat16) for t in _inputs(q_len=3, k_len=2))
    q.zero_()
    k.zero_()
    # Binary-exact averaging isolates the BF16 contract from FP32 reduction order.
    v[0] = 1.0
    v[1] = 1.0078125
    sink = torch.full((1, 4), -0.4054651081081644)
    cq, ck = torch.tensor([0, 3]), torch.tensor([0, 2])
    native, _ = preview_reference(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, sink=sink)
    mathematical, lse64 = preview_math_reference(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, sink=sink)
    real = v.float().mean(0).repeat_interleave(2, dim=0).to(torch.bfloat16)
    factor = torch.exp(torch.log(torch.tensor(2.0)) - torch.logaddexp(torch.log(torch.tensor(2.0)), sink[0]))
    expected = (real.float() * factor[:, None]).to(torch.bfloat16).expand_as(q)
    torch.testing.assert_close(native, expected, atol=0, rtol=0)
    assert mathematical.dtype == torch.float64 and lse64.dtype == torch.float64
    assert torch.any(native != mathematical.to(torch.bfloat16))


def test_packed_padding_sample_cannot_change_other_samples():
    q, k, v = _inputs(q_len=7, k_len=7)
    cu = torch.tensor([0, 2, 5, 7])
    expected, _ = preview_reference(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu)
    changed_k, changed_v = k.clone(), v.clone()
    changed_k[5:] += 100
    changed_v[5:] -= 100
    actual, _ = preview_reference(q, changed_k, changed_v, cu_seqlens_q=cu, cu_seqlens_k=cu)
    torch.testing.assert_close(actual[:5], expected[:5])
    assert not torch.allclose(actual[5:], expected[5:])


@pytest.mark.parametrize("sink_value", [None, float("-inf"), 2.0, float("inf")])
def test_empty_key_sample_has_zero_output_and_correct_sink_lse(sink_value):
    q, k, v = _inputs(q_len=3, k_len=0)
    sink = None if sink_value is None else torch.full((2, 4), sink_value, dtype=q.dtype)
    out, lse = preview_reference(
        q, k, v, cu_seqlens_q=torch.tensor([0, 0, 3]), cu_seqlens_k=torch.tensor([0, 0, 0]), sink=sink
    )
    torch.testing.assert_close(out, torch.zeros_like(q))
    expected = -torch.inf if sink_value is None else torch.logsumexp(sink[:, 0], 0).item()
    torch.testing.assert_close(lse, torch.full_like(lse, expected))


def test_full_union_overlaps_duplicates_and_uncovered_queries_match_boolean_mask():
    q, k, v = _inputs(q_len=8, k_len=9)
    qr = torch.tensor([[0, 4], [2, 6], [2, 6], [5, 7]])
    kr = torch.tensor([[0, 4], [2, 7], [2, 7], [0, 9]])
    mask = torch.zeros(8, 9, dtype=torch.bool)
    for (qa, qb), (ka, kb) in zip(qr.tolist(), kr.tolist()):
        mask[qa:qb, ka:kb] = True
    out, lse = refiner_reference(q, k, v, q_ranges=qr, k_ranges=kr)
    expected = F.scaled_dot_product_attention(
        q.transpose(0, 1),
        k.repeat_interleave(2, 1).transpose(0, 1),
        v.repeat_interleave(2, 1).transpose(0, 1),
        attn_mask=mask,
    ).transpose(0, 1)
    torch.testing.assert_close(out, expected)
    assert torch.isneginf(lse[:, 7]).all()


def test_disjoint_refiner_sample_ranges_remain_isolated():
    q, k, v = _inputs(q_len=6, k_len=6)
    ranges = torch.tensor([[0, 3], [3, 6]])
    expected, _ = refiner_reference(q, k, v, q_ranges=ranges, k_ranges=ranges)
    v[3:] += 200
    actual, _ = refiner_reference(q, k, v, q_ranges=ranges, k_ranges=ranges)
    torch.testing.assert_close(actual[:3], expected[:3])


def test_plan_query_tiles_exclude_ragged_sequence_boundaries():
    plan = varlen_plan(torch.tensor([0, 1, 4]), torch.tensor([0, 2, 5]))
    starts, ends, _, _, _, _ = plan.device_tiles(torch.device("cpu"), 2)
    assert list(zip(starts.tolist(), ends.tolist())) == [(0, 1), (1, 4), (3, 4)]
    with pytest.raises(ValueError, match="partition"):
        AttentionPlan(4, 5, ((0, 2), (1, 4)), (((0, 5),), ((0, 5),)), "varlen")


@pytest.mark.parametrize("cu", [torch.tensor([1, 3]), torch.tensor([0, 3, 2]), torch.tensor([0.0, 3.0])])
def test_invalid_varlen_lengths_are_rejected(cu):
    with pytest.raises(ValueError):
        varlen_plan(cu, cu)


def test_non_full_refiner_maps_and_out_of_bounds_ranges_are_rejected():
    ranges = torch.tensor([[0, 3]])
    with pytest.raises(NotImplementedError, match="FULL"):
        full_union_plan(ranges, ranges, query_length=3, key_length=3, attn_type_map=torch.tensor([1]))
    with pytest.raises(ValueError, match="outside"):
        full_union_plan(ranges, torch.tensor([[0, 4]]), query_length=3, key_length=3)


def test_production_does_not_silently_fall_back_to_dense_cpu_or_softcap():
    q, k, v = _inputs(q_len=3, k_len=3)
    cu = torch.tensor([0, 3])
    with pytest.raises(NotImplementedError, match="softcap"):
        preview_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, softcap=2.0)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        preview_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu)
    with pytest.raises(ValueError, match="small score"):
        q, k, v = _inputs(q_len=1001, k_len=1001)
        cu = torch.tensor([0, 1001])
        preview_reference(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu)


def test_invalid_plan_maximum_and_integer_overflow_fail_before_device_launch():
    with pytest.raises(ValueError, match="maximum"):
        AttentionPlan(4, 5, ((0, 4),), (((0, 5),),), "varlen", max_seqlen_q=2, max_seqlen_k=5)
    with pytest.raises(ValueError, match="int32"):
        AttentionPlan(2**31, 0, (), (), "varlen")
