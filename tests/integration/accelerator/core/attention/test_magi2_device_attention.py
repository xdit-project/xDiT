"""Real-device MAGI kernels versus independent small-case mathematical oracles."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from xfuser.core.attention.backends.magi2 import (
    preview_attention,
    preview_math_reference,
    preview_reference,
    refiner_attention,
    refiner_reference,
)

pytestmark = [pytest.mark.accelerator, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an accelerator")]


def _inputs(q_length, k_length, heads, kv_heads, dim, dtype):
    generator = torch.Generator().manual_seed(11)
    tensors = [
        torch.randn(shape, generator=generator).to(dtype=dtype)
        for shape in ((q_length, heads, dim), (k_length * 2, kv_heads, dim), (k_length * 2, kv_heads, dim))
    ]
    return tensors[0].to("cuda"), tensors[1].to("cuda")[::2], tensors[2].to("cuda")[::2]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dim", [8, 80, 128])
def test_preview_ragged_empty_sample_gqa_strided_kv_and_sink_lse(dtype, dim):
    q, k, v = _inputs(65, 79, 4, 2, dim, dtype)
    cq = torch.tensor([0, 1, 33, 65], dtype=torch.int32, device="cuda")
    ck = torch.tensor([0, 0, 47, 79], dtype=torch.int32, device="cuda")
    sink = torch.tensor([[0.2, -2, 3, 1], [1, 0.1, -3, 2], [-5, 0, 2, -1]], device="cuda")
    actual, lse = preview_attention(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, sink=sink, softmax_scale=0.137)
    reference, reference_lse = preview_reference(
        q.cpu(), k.cpu(), v.cpu(), cu_seqlens_q=cq.cpu(), cu_seqlens_k=ck.cpu(), sink=sink.cpu(), softmax_scale=0.137
    )
    tolerance = 0.012 if dtype == torch.bfloat16 else 0.002 if dtype == torch.float16 else 0.00003
    torch.testing.assert_close(actual.cpu(), reference, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(lse.cpu(), reference_lse, atol=0.0003, rtol=0.0001)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_refiner_exact_full_union_deduplicates_overlaps_and_leaves_uncovered_rows_zero(dtype):
    q, k, v = _inputs(63, 67, 4, 2, 128, dtype)
    qr = torch.tensor([[0, 40], [17, 61], [17, 61], [38, 61]], device="cuda", dtype=torch.int32)
    kr = torch.tensor([[0, 20], [15, 48], [15, 48], [44, 67]], device="cuda", dtype=torch.int32)
    actual, lse = refiner_attention(q, k, v, q_ranges=qr, k_ranges=kr)
    reference, reference_lse = refiner_reference(q.cpu(), k.cpu(), v.cpu(), q_ranges=qr.cpu(), k_ranges=kr.cpu())
    tolerance = 0.012 if dtype == torch.bfloat16 else 0.00003
    torch.testing.assert_close(actual.cpu(), reference, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(lse.cpu(), reference_lse, atol=0.0003, rtol=0.0001)


@pytest.mark.parametrize("sink_value", [None, float("-inf"), 1000.0, float("inf")])
def test_no_real_keys_has_zero_output_without_nan(sink_value):
    q, k, v = _inputs(3, 0, 2, 2, 128, torch.bfloat16)
    sink = None if sink_value is None else torch.full((2, 2), sink_value, device="cuda")
    cq, ck = (
        torch.tensor([0, 3], device="cuda", dtype=torch.int32),
        torch.tensor([0, 0], device="cuda", dtype=torch.int32),
    )
    actual, lse = preview_attention(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, sink=sink)
    reference, reference_lse = preview_reference(
        q.cpu(),
        k.cpu(),
        v.cpu(),
        cu_seqlens_q=cq.cpu(),
        cu_seqlens_k=ck.cpu(),
        sink=None if sink is None else sink.cpu(),
    )
    torch.testing.assert_close(actual.cpu(), reference, atol=0, rtol=0)
    torch.testing.assert_close(lse.cpu(), reference_lse, atol=0.0003, rtol=0.0001)


def test_packed_sample_perturbation_cannot_leak_into_other_sample():
    q, k, v = _inputs(65, 65, 2, 2, 128, torch.bfloat16)
    cu = torch.tensor([0, 31, 65], device="cuda", dtype=torch.int32)
    expected, _ = preview_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu)
    changed_v = v.clone()
    changed_v[31:] += 80
    actual, _ = preview_attention(q, k, changed_v, cu_seqlens_q=cu, cu_seqlens_k=cu)
    torch.testing.assert_close(actual[:31], expected[:31], atol=0, rtol=0)
    assert not torch.allclose(actual[31:], expected[31:])


def test_native_bf16_sink_contract_keeps_the_intermediate_round_on_device():
    q, k, v = _inputs(3, 2, 4, 2, 128, torch.bfloat16)
    q.zero_()
    k = torch.zeros_like(k)
    # Binary-exact averaging isolates the BF16 round from ordinary reduction-order error.
    v[0] = 1.0
    v[1] = 1.0078125
    sink = torch.full((1, 4), -0.4054651081081644, device="cuda")
    cq, ck = (
        torch.tensor([0, 3], device="cuda", dtype=torch.int32),
        torch.tensor([0, 2], device="cuda", dtype=torch.int32),
    )
    out, _ = preview_attention(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, sink=sink)
    expected, _ = preview_reference(
        q.cpu(), k.cpu(), v.cpu(), cu_seqlens_q=cq.cpu(), cu_seqlens_k=ck.cpu(), sink=sink.cpu()
    )
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
    mathematical, _ = preview_math_reference(
        q.cpu(), k.cpu(), v.cpu(), cu_seqlens_q=cq.cpu(), cu_seqlens_k=ck.cpu(), sink=sink.cpu()
    )
    assert torch.any(out.cpu() != mathematical.to(torch.bfloat16))


@pytest.mark.parametrize("logit", [-10000.0, 10000.0])
def test_extreme_sink_logits_with_real_keys_are_stable(logit):
    q, k, v = _inputs(33, 65, 2, 2, 128, torch.bfloat16)
    cuq, cuk = (
        torch.tensor([0, 33], device="cuda", dtype=torch.int32),
        torch.tensor([0, 65], device="cuda", dtype=torch.int32),
    )
    sink = torch.full((2, 2), logit, device="cuda")
    out, lse = preview_attention(q, k, v, cu_seqlens_q=cuq, cu_seqlens_k=cuk, sink=sink)
    expected, expected_lse = preview_reference(
        q.cpu(), k.cpu(), v.cpu(), cu_seqlens_q=cuq.cpu(), cu_seqlens_k=cuk.cpu(), sink=sink.cpu()
    )
    torch.testing.assert_close(out.cpu(), expected, atol=0.012, rtol=0.012)
    torch.testing.assert_close(lse.cpu(), expected_lse, atol=0.002, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_explicit_flash2_with_fused_correction_matches_native_oracle(dtype):
    pytest.importorskip("flash_attn.flash_attn_interface")
    q, k, v = _inputs(65, 79, 4, 2, 128, dtype)
    cq = torch.tensor([0, 16, 65], dtype=torch.int32, device="cuda")
    ck = torch.tensor([0, 31, 79], dtype=torch.int32, device="cuda")
    sink = torch.tensor([[1, -2, 0, 3], [-2, 1, 4, -1]], dtype=torch.float32, device="cuda")
    out, lse = preview_attention(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, sink=sink, implementation="flash2")
    expected, expected_lse = preview_reference(
        q.cpu(), k.cpu(), v.cpu(), cu_seqlens_q=cq.cpu(), cu_seqlens_k=ck.cpu(), sink=sink.cpu()
    )
    tolerance = 0.012 if dtype == torch.bfloat16 else 0.002
    torch.testing.assert_close(out.cpu(), expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(lse.cpu(), expected_lse, atol=0.0003, rtol=0.0001)


def test_flash2_lse_mode_has_linear_peak_memory_not_a_probability_matrix():
    pytest.importorskip("flash_attn.flash_attn_interface")
    q = torch.randn(8192, 8, 128, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 8192], device="cuda", dtype=torch.int32)
    sink = torch.zeros(1, 8, device="cuda")
    # Warm compilation/workspaces before judging a larger-shape steady call.
    out, lse = preview_attention(q, q, q, cu_seqlens_q=cu, cu_seqlens_k=cu, sink=sink, implementation="flash2")
    del out, lse
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out, lse = preview_attention(q, q, q, cu_seqlens_q=cu, cu_seqlens_k=cu, sink=sink, implementation="flash2")
    torch.cuda.synchronize()
    increment = torch.cuda.max_memory_allocated() - before
    assert increment < 8 * q.numel() * q.element_size() + 32 * 2**20
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()


def test_flash2_explicitly_rejects_unsupported_dtype_and_empty_kv():
    q, k, v = _inputs(3, 2, 2, 2, 128, torch.float32)
    cq = torch.tensor([0, 3], dtype=torch.int32, device="cuda")
    ck = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    with pytest.raises(NotImplementedError, match="FP16/BF16"):
        preview_attention(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, implementation="flash2")
    with pytest.raises(NotImplementedError, match="empty KV"):
        preview_attention(
            q.bfloat16(),
            k[:0].bfloat16(),
            v[:0].bfloat16(),
            cu_seqlens_q=cq,
            cu_seqlens_k=ck * 0,
            implementation="flash2",
        )


def test_learned_sink_parameters_are_not_silently_cast_to_another_precision():
    q, k, v = _inputs(3, 3, 2, 2, 128, torch.bfloat16)
    cu = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
    sink = torch.zeros(1, 2, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must be FP32"):
        preview_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, sink=sink)
