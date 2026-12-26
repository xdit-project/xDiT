"""Packed VSA-H3 tile means across the signed 32-bit element boundary."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("requires an accelerator", allow_module_level=True)


@pytest.mark.accelerator
def test_pool_preserves_batch_and_head_values_at_large_offsets():
    from xfuser.core.attention.backends.vsa_h3.attention import build_h3_vsa_metadata
    from xfuser.core.attention.backends.vsa_h3.triton_kernel import triton_pool_h3_vsa_tiles

    if torch.cuda.mem_get_info()[0] < 8 * 2**30:
        pytest.skip("requires 8 GiB free for the packed input and pooled output")

    # The fifth batch starts at element 4 * 16 * 64**3 * 128 == 2**31.
    device = torch.device("cuda")
    metadata = build_h3_vsa_metadata((), (64, 64, 64), device)
    values = torch.arange(80, dtype=torch.bfloat16, device=device).view(5, 16, 1, 1)
    packed = values.expand(-1, -1, metadata.total_seq_length, 128).contiguous()
    pooled = triton_pool_h3_vsa_tiles(packed, metadata)
    torch.testing.assert_close(pooled, values.float().expand_as(pooled), rtol=0, atol=0)
