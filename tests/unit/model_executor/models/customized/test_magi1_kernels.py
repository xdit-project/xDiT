"""The PyTorch stand-ins for the flash-attn and FlashInfer functions that MAGI-1 imports."""

import sys

import pytest
import torch

from xfuser.model_executor.models.customized.magi1 import kernels


def _reference_attention(q, k, v):
    """Softmax attention over [batch, seq, heads, dim] with K/V heads repeated for GQA."""
    groups = q.shape[2] // k.shape[2]
    k = k.repeat_interleave(groups, dim=2)
    v = v.repeat_interleave(groups, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / q.shape[-1] ** 0.5
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v)


def test_attention_with_grouped_kv_heads():
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 5, 4, 8), torch.randn(2, 7, 2, 8), torch.randn(2, 7, 2, 8)
    torch.testing.assert_close(kernels.flash_attn_func(q, k, v), _reference_attention(q, k, v))


def test_varlen_attention_keeps_segments_apart():
    torch.manual_seed(0)
    q, k, v = torch.randn(6, 2, 8), torch.randn(9, 2, 8), torch.randn(9, 2, 8)
    cu_q, cu_k = torch.tensor([0, 2, 6]), torch.tensor([0, 4, 9])
    out = kernels.flash_attn_varlen_func(q, k, v, cu_q, cu_k, 4, 5)
    first = _reference_attention(q[None, :2], k[None, :4], v[None, :4])[0]
    second = _reference_attention(q[None, 2:], k[None, 4:], v[None, 4:])[0]
    torch.testing.assert_close(out, torch.cat([first, second]))


@pytest.mark.parametrize("interleaved", [False, True])
def test_rotary_rotates_only_the_rotary_channels(interleaved):
    torch.manual_seed(0)
    x = torch.randn(1, 3, 2, 8)
    angles = torch.randn(3, 2)
    out = kernels.apply_rotary_emb(x, angles.cos(), angles.sin(), interleaved=interleaved)

    torch.testing.assert_close(out[..., 4:], x[..., 4:])
    # A rotation keeps the norm of each rotated pair.
    if interleaved:
        pairs_in, pairs_out = x[..., :4].unflatten(-1, (2, 2)), out[..., :4].unflatten(-1, (2, 2))
    else:
        pairs_in = torch.stack(x[..., :4].chunk(2, -1), -1)
        pairs_out = torch.stack(out[..., :4].chunk(2, -1), -1)
    torch.testing.assert_close(pairs_out.norm(dim=-1), pairs_in.norm(dim=-1))
    # A zero angle is the identity.
    unchanged = kernels.apply_rotary_emb(x, torch.ones(3, 2), torch.zeros(3, 2), interleaved=interleaved)
    torch.testing.assert_close(unchanged, x)


def test_silu_and_mul():
    x = torch.randn(3, 8)
    torch.testing.assert_close(kernels.silu_and_mul(x), torch.nn.functional.silu(x[:, :4]) * x[:, 4:])


def test_stand_in_modules_are_removed_after_import(monkeypatch):
    monkeypatch.setattr(kernels.importlib.util, "find_spec", lambda name: None)
    names = ("flash_attn", "flash_attn.layers.rotary", "flashinfer", "flashinfer.gemm")
    before = {name: sys.modules.get(name) for name in names}
    with kernels.stand_in_modules():
        from flash_attn.layers.rotary import apply_rotary_emb
        from flashinfer.gemm import bmm_fp8

        assert apply_rotary_emb is kernels.apply_rotary_emb
        assert bmm_fp8 is kernels.bmm_fp8
    assert {name: sys.modules.get(name) for name in names} == before


def test_dense_attention_hook_gets_equal_head_counts_and_bhsd_layout():
    torch.manual_seed(0)
    q = torch.randn(2, 5, 4, 8, dtype=torch.bfloat16)
    k, v = torch.randn(2, 7, 2, 8, dtype=torch.bfloat16), torch.randn(2, 7, 2, 8, dtype=torch.bfloat16)
    seen = []

    def hook(query, key, value):
        seen.append((query.shape, key.shape, value.shape))
        return torch.nn.functional.scaled_dot_product_attention(query, key, value)

    kernels.set_dense_attention(hook)
    try:
        out = kernels.flash_attn_func(q, k, v)
        fp32 = kernels.flash_attn_func(q.float(), k.float(), v.float())
    finally:
        kernels.set_dense_attention(None)

    assert seen == [((2, 4, 5, 8), (2, 4, 7, 8), (2, 4, 7, 8))]  # the fp32 call stayed on SDPA
    reference = _reference_attention(q.float(), k.float(), v.float())
    torch.testing.assert_close(out.float(), reference, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(fp32, reference)
