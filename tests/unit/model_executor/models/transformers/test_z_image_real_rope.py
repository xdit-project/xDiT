"""Z-Image gives its RoPE rotations as a real (cos, sin) table, with the values of upstream's complex table.

Inductor generates no code for complex operators, so a complex table makes each op on it in the compiled
transformer a fallback call to eager ATen.
"""

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_z_image")

from diffusers.models.transformers.transformer_z_image import RopeEmbedder  # noqa: E402

from xfuser.model_executor.layers.fused_qk_rope_zimage_flydsl import flydsl_fused_qk_norm_rope  # noqa: E402
from xfuser.model_executor.models.transformers.transformer_z_image import (  # noqa: E402
    xFuserZImageTransformer2DWrapper,
)

AXES_DIMS = [4, 6, 6]
AXES_LENS = [64, 16, 16]


def _model():
    return xFuserZImageTransformer2DWrapper(
        in_channels=2,
        dim=32,
        n_layers=1,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        cap_feat_dim=8,
        axes_dims=AXES_DIMS,
        axes_lens=AXES_LENS,
    )


def _ids():
    torch.manual_seed(0)
    return torch.stack([torch.randint(0, length, (50,)) for length in AXES_LENS], dim=-1)


def _upstream_table(model, ids):
    upstream = RopeEmbedder(theta=model.config.rope_theta, axes_dims=AXES_DIMS, axes_lens=AXES_LENS)
    return torch.view_as_real(upstream(ids)).flatten(-2)


def test_the_transformer_looks_up_upstreams_rotations_as_real_cos_sin_pairs():
    model, ids = _model(), _ids()

    table = model.rope_embedder(ids)

    assert table.dtype == torch.float32
    assert table.shape == (50, sum(AXES_DIMS))
    assert torch.equal(table, _upstream_table(model, ids))


def test_a_cast_of_the_transformer_keeps_the_rotations_in_fp32():
    model, ids = _model().to(torch.bfloat16), _ids()

    assert torch.equal(model.rope_embedder(ids), _upstream_table(model, ids))


@pytest.mark.parametrize("norms", [False, True], ids=["no-norm", "rmsnorm"])
def test_the_unfused_norm_and_rope_give_the_same_values_for_the_real_and_the_complex_table(norms):
    """Off the fused kernel's envelope (here: CPU) the real table goes through the unfused reference."""
    torch.manual_seed(1)
    batch, seq_len, heads, head_dim = 2, 6, 3, 8
    query, key = (torch.randn(batch, seq_len, heads, head_dim, dtype=torch.bfloat16) for _ in range(2))
    norm_q, norm_k = (torch.nn.RMSNorm(head_dim, eps=1e-6, dtype=torch.bfloat16) if norms else None for _ in range(2))
    angles = torch.randn(batch, seq_len, head_dim // 2)
    freqs = torch.polar(torch.ones_like(angles), angles)

    with torch.no_grad():
        from_complex = flydsl_fused_qk_norm_rope(query, key, norm_q, norm_k, freqs)
        from_real = flydsl_fused_qk_norm_rope(query, key, norm_q, norm_k, torch.view_as_real(freqs).flatten(-2))

    for got, want in zip(from_real, from_complex):
        assert got.dtype == want.dtype
        assert torch.equal(got, want)
