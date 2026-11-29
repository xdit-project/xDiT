"""Z-Image computes Q and K with one projection where its runner fuses them.

One GEMM twice as wide replaces two; the separate projections stay as views of the fused weight. V keeps
its own projection, and layers whose Q or K is not a plain linear keep both.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_z_image")

from xfuser.model_executor.models.runner_models import z_image as z_image_runner  # noqa: E402
from xfuser.model_executor.models.transformers import transformer_z_image as z_image  # noqa: E402
from xfuser.model_executor.models.transformers.transformer_z_image import (  # noqa: E402
    xFuserZImageTransformer2DWrapper,
    xFuserZSingleStreamAttnProcessor,
)

DIM = 24


def _layer(to_q=None, to_k=None):
    attention = torch.nn.Module()
    attention.to_q = to_q or torch.nn.Linear(DIM, DIM, bias=False, dtype=torch.float64)
    attention.to_k = to_k or torch.nn.Linear(DIM, DIM, bias=False, dtype=torch.float64)
    return SimpleNamespace(attention=attention)


def _fuse(*layers):
    """The wrapper's pass over a stand-in for its three stacks."""
    model = SimpleNamespace(noise_refiner=list(layers[:1]), context_refiner=list(layers[1:2]), layers=list(layers[2:]))
    return xFuserZImageTransformer2DWrapper.fuse_projections_for_inference(model)


def test_q_and_k_become_one_projection_that_owns_their_weights():
    torch.manual_seed(0)
    layers = [_layer() for _ in range(3)]
    x = torch.randn(2, 5, DIM, dtype=torch.float64)
    expected = [(layer.attention.to_q(x), layer.attention.to_k(x)) for layer in layers]

    assert _fuse(*layers) == {"qk": 3}

    for layer, (query, key) in zip(layers, expected):
        attention = layer.attention
        fused_query, fused_key = attention.to_qk(x).chunk(2, dim=-1)
        torch.testing.assert_close(fused_query, query)
        torch.testing.assert_close(fused_key, key)
        # The separate projections are views of the fused weight: fusing costs no memory.
        assert attention.to_q.weight.data_ptr() == attention.to_qk.weight.data_ptr()
        assert attention.to_k.weight.data_ptr() == attention.to_qk.weight[DIM:].data_ptr()
        torch.testing.assert_close(attention.to_q(x), query)
    assert _fuse(*layers) == {"qk": 0}


class _WrappedLinear(torch.nn.Linear):
    """What a quantized GEMM or a LoRA puts in a projection's place."""


@pytest.mark.parametrize(
    "to_q",
    [
        pytest.param(_WrappedLinear(DIM, DIM, bias=False), id="replaced-module"),
        pytest.param(torch.nn.Linear(DIM, DIM, bias=True), id="bias"),
    ],
)
def test_a_layer_whose_projection_is_not_a_plain_bias_free_linear_keeps_both(to_q):
    odd, plain = _layer(to_q=to_q), _layer()

    assert _fuse(odd, plain) == {"qk": 1}

    assert not hasattr(odd.attention, "to_qk")
    assert hasattr(plain.attention, "to_qk")


def test_processor_reads_q_and_k_from_the_fused_projection(monkeypatch):
    torch.manual_seed(1)
    heads, head_dim = 6, 4
    layer = _layer()
    separate = (layer.attention.to_q, layer.attention.to_k)
    _fuse(layer)
    hidden = torch.randn(2, 5, DIM, dtype=torch.float64)
    expected = [projection(hidden).unflatten(-1, (heads, head_dim)).transpose(1, 2) for projection in separate]

    def unused(*args, **kwargs):
        pytest.fail("separate projection called on a fused layer")

    attn = SimpleNamespace(
        heads=heads,
        to_qk=layer.attention.to_qk,
        to_q=unused,
        to_k=unused,
        to_v=torch.nn.Linear(DIM, DIM, bias=False, dtype=torch.float64),
        norm_q=None,
        norm_k=None,
        to_out=[torch.nn.Identity()],
    )
    seen = {}

    def usp_returning_value(query, key, value, **kwargs):
        seen.update(query=query, key=key)
        return value

    monkeypatch.setattr(z_image, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(z_image, "flydsl_fused_qk_norm_rope", lambda q, k, norm_q, norm_k, freqs, send_world=1: (q, k))
    monkeypatch.setattr(z_image, "USP", usp_returning_value)

    out = xFuserZSingleStreamAttnProcessor(attention_kwargs=None)(attn, hidden)

    torch.testing.assert_close(seen["query"], expected[0])
    torch.testing.assert_close(seen["key"], expected[1])
    torch.testing.assert_close(out, attn.to_v(hidden))


@pytest.mark.parametrize(
    "arch, expected",
    [("gfx950:sramecc+:xnack-", True), ("gfx942:sramecc+:xnack-", False), ("", False)],
    ids=["gfx950", "gfx942", "no-device"],
)
def test_the_runner_fuses_where_it_was_measured(monkeypatch, arch, expected):
    monkeypatch.setattr(z_image_runner, "device_arch", lambda: arch)

    assert z_image_runner._ZImageCompileMixin._fuses_projections(None) is expected
