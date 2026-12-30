"""MAGI-1's attention through xDiT backends matches an fp32 reference on its GQA shapes."""

import pytest
import torch

from xfuser.core.attention import AttentionBackendType, registry
from xfuser.model_executor.layers.usp import attention
from xfuser.model_executor.models.customized.magi1 import kernels

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an accelerator")

# MAGI-1 4.5B: 24 query heads, 8 key/value heads, head size 128.
HEADS, KV_HEADS, HEAD_DIM = 24, 8, 128


def _reference(q, k, v):
    groups = q.shape[2] // k.shape[2]
    q, k, v = (t.float().transpose(1, 2) for t in (q, k, v))
    k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2)


@pytest.mark.parametrize(
    "backend", [AttentionBackendType.SDPA, AttentionBackendType.AITER, AttentionBackendType.AITER_BF16]
)
@pytest.mark.parametrize(("q_len", "k_len"), [(1024, 1024), (1536, 4096)])
def test_backend_matches_the_fp32_reference(backend, q_len, k_len):
    reason = registry.available(backend)
    if reason is not None:
        pytest.skip(f"{backend.name} is unavailable: {reason}")
    registry.prepare(backend)
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(1, q_len, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=generator)
    k = torch.randn(1, k_len, KV_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=generator)
    v = torch.randn(1, k_len, KV_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=generator)

    kernels.set_dense_attention(lambda query, key, value: attention(query, key, value, backend=backend))
    try:
        out = kernels.flash_attn_func(q, k, v)
    finally:
        kernels.set_dense_attention(None)

    assert out.shape == q.shape and out.dtype == torch.bfloat16
    reference = _reference(q, k, v)
    error = (out.float() - reference).abs()
    assert error.max().item() < 3e-2, f"{backend.name}: max abs error {error.max().item():.4f}"
    assert error.mean().item() < 3e-3, f"{backend.name}: mean abs error {error.mean().item():.5f}"
