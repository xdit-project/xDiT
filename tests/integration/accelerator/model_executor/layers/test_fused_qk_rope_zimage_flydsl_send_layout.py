"""Z-Image's FlyDSL Q/K norm and RoPE writing Q/K straight into the Ulysses send layout."""

import pytest
import torch
from diffusers.models.normalization import RMSNorm

from xfuser.model_executor.layers.ulysses_layout import to_send_layout

pytestmark = pytest.mark.rocm

fused = pytest.importorskip("xfuser.model_executor.layers.fused_qk_rope_zimage_flydsl")


@pytest.fixture(autouse=True)
def _require_flydsl():
    # Check when the tests run: _has_flydsl() imports AITER, which must not occur during collection.
    if not torch.cuda.is_available() or not fused._has_flydsl():
        pytest.skip("requires FlyDSL on a ROCm device")


HEAD_DIM = 128


def _inputs(batch, seq_len, heads, *, fused_projection):
    torch.manual_seed(0)
    if fused_projection:
        # The halves of one Q+K projection: rows strided by twice their width.
        qk = torch.randn(batch, seq_len, 2 * heads * HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 3
        query, key = (half.unflatten(-1, (heads, HEAD_DIM)) for half in qk.chunk(2, dim=-1))
    else:
        query, key = (
            torch.randn(batch, seq_len, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 3 for _ in range(2)
        )
    norm_q = RMSNorm(HEAD_DIM, eps=1e-5).to("cuda", torch.bfloat16)
    norm_k = RMSNorm(HEAD_DIM, eps=1e-5).to("cuda", torch.bfloat16)
    with torch.no_grad():
        norm_q.weight.copy_(torch.randn(HEAD_DIM) * 0.2 + 1)
        norm_k.weight.copy_(torch.randn(HEAD_DIM) * 0.2 + 1)
    angles = torch.rand(batch, seq_len, HEAD_DIM // 2, device="cuda") * 6
    return query, key, norm_q, norm_k, torch.polar(torch.ones_like(angles), angles)


@pytest.mark.parametrize("fused_projection", [False, True], ids=["separate-q-k", "fused-q-k"])
@pytest.mark.parametrize(
    ("batch", "seq_len", "heads", "world"),
    [
        pytest.param(2, 1024, 30, 8, id="two-guidance-branches-30-heads-padded"),
        pytest.param(2, 1020, 30, 8, id="noise-refiner-length"),
        pytest.param(2, 4, 30, 8, id="context-refiner-length"),
        pytest.param(1, 512, 30, 4, id="batch-1-ulysses-4"),
        pytest.param(3, 40, 32, 2, id="batch-3-no-padding"),
    ],
)
def test_send_layout_is_the_plain_output_regrouped_per_peer(batch, seq_len, heads, world, fused_projection):
    query, key, norm_q, norm_k, freqs = _inputs(batch, seq_len, heads, fused_projection=fused_projection)

    with torch.no_grad():
        plain = fused.flydsl_fused_qk_norm_rope(query, key, norm_q, norm_k, freqs)
        sent = fused.flydsl_fused_qk_norm_rope(query, key, norm_q, norm_k, freqs, send_world=world)

    local_heads = -(-heads // world)
    for got, want in zip(sent, plain):
        assert got.shape == (world, seq_len, batch * local_heads, HEAD_DIM)
        # Only the store address changes, so the values must be bit-identical, and the pad heads zero.
        assert torch.equal(got, to_send_layout(want, world))


def test_send_layout_under_torch_compile_matches_eager():
    query, key, norm_q, norm_k, freqs = _inputs(2, 256, 30, fused_projection=True)

    def prologue(q, k):
        return fused.flydsl_fused_qk_norm_rope(q, k, norm_q, norm_k, freqs, send_world=8)

    with torch.no_grad():
        eager = prologue(query, key)
        compiled = torch.compile(prologue, fullgraph=True)(query, key)

    for got, want in zip(compiled, eager):
        assert torch.equal(got, want)
