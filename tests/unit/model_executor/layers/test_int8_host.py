"""The Wan block's INT8 projections on AITER's INT8 host (--post_attention_monokernel), AITER stubbed."""

import sys
from types import SimpleNamespace

import pytest
import torch

from xfuser.model_executor.layers import aiter_int8_linear, fused_ffn, fused_norms  # noqa: F401
from xfuser.model_executor.models.transformers import transformer_wan

_BF16 = torch.bfloat16


@pytest.fixture
def linears(monkeypatch):
    """Makes ``xFuserAiterInt8Linear`` layers, their row quantize and weight shuffle replaced by CPU stubs."""

    def quantize(tensor):
        amax = tensor.float().abs().amax(-1)
        return (tensor.float() / amax[:, None] * 127).round().to(torch.int8), amax / 127

    shapes = SimpleNamespace(supports_4wave_int8_shape=lambda m, n, k: True)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave", shapes)
    monkeypatch.setitem(sys.modules, "aiter.ops.shuffle", SimpleNamespace(shuffle_weight=lambda w, layout: w))
    monkeypatch.setattr(aiter_int8_linear, "_quantize_rows_int8", quantize)

    def make(k, n, bias=True, host_layout=True):
        layer = aiter_int8_linear.xFuserAiterInt8Linear(k, n, bias=bias, device="meta", host_layout=host_layout)
        layer.load_and_quantize_weights(torch.randn(n, k).to(_BF16), torch.randn(n).to(_BF16) if bias else None)
        return layer

    return make


@pytest.fixture
def host_ops(monkeypatch):
    """AITER's INT8 host ops as stubs that record their calls."""
    calls = []

    def linear(a, a_scale, weight, columns, *, rows, in_features, residual=None, gate=None):
        calls.append(("linear", a, a_scale, weight, columns, rows, in_features, residual, gate))
        return torch.zeros(rows, columns.numel() // 2, dtype=_BF16)

    def linear_to_a(a, a_scale, weight, columns, *, rows, in_features, gelu=False):
        calls.append(("to_a", a, a_scale, weight, columns, rows, in_features, gelu))
        return torch.ones(rows, columns.numel() // 2, dtype=torch.int8), torch.ones(rows)

    def norm_quant(x, mul, add, *, eps, add_one=False):
        calls.append(("norm", x, mul, add, eps, add_one))
        return torch.zeros(x.numel() // x.shape[-1], x.shape[-1], dtype=torch.int8), torch.ones(x.shape[-2])

    stub = SimpleNamespace(int8_host_linear=linear, int8_host_linear_to_a=linear_to_a, norm_quant=norm_quant)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.int8_host_ops", stub)
    return calls


def test_host_layout_keeps_the_scales_and_then_the_bias_in_fp32(linears):
    layer = linears(4, 6)

    assert layer.columns_host.dtype == torch.float32
    assert torch.equal(layer.columns_host, torch.cat([layer.weight_scale, layer.bias.float()]))
    assert "columns_host" not in layer.state_dict()
    assert fused_ffn.host_gemm(layer) == "int8"
    assert fused_ffn.host_gemm(linears(4, 6, host_layout=False)) is None
    assert fused_ffn.host_gemm(linears(4, 6, bias=False)) is None


@pytest.mark.parametrize("epilogue", [False, True])
def test_ffn_runs_up_into_downs_input_on_the_int8_host(linears, host_ops, epilogue):
    up, down = linears(4, 8), linears(8, 4)
    ffn = SimpleNamespace(net=[SimpleNamespace(proj=up), None, down])
    hidden = torch.randn(1, 3, 4).to(_BF16)
    residual, gate = (torch.randn(1, 3, 4).to(_BF16), torch.randn(4)) if epilogue else (None, None)
    a, a_scale = torch.zeros(3, 4, dtype=torch.int8), torch.ones(3)

    out = fused_ffn.fused_ffn_prequantized(ffn, a, a_scale, hidden, residual=residual, gate=gate)

    first, second = host_ops
    assert out.shape == hidden.shape and out.dtype == _BF16
    assert first[0] == "to_a" and first[1] is a and first[2] is a_scale and first[5:] == (3, 4, True)
    assert torch.equal(first[3], up.weight_int8) and torch.equal(first[4], up.columns_host)
    assert second[0] == "linear" and second[1].shape == (3, 8) and second[5:7] == (3, 8)
    assert torch.equal(second[3], down.weight_int8) and torch.equal(second[4], down.columns_host)
    if epilogue:
        assert torch.equal(second[7], residual.view(3, 4)) and torch.equal(second[8], gate)
    else:
        assert second[7] is None and second[8] is None


def test_ffn_forward_quantizes_its_input_for_the_host_both_projections_take(linears, host_ops):
    up, down = linears(4, 8), linears(8, 4)
    ffn = SimpleNamespace(net=[SimpleNamespace(proj=up), None, down], _unfused_forward=lambda x: "unfused")
    hidden = torch.randn(1, 3, 4)

    assert fused_ffn.fused_ffn_forward(ffn, hidden).dtype == hidden.dtype
    codes, scale = aiter_int8_linear._quantize_rows_int8(hidden[0].to(_BF16))
    assert torch.equal(host_ops[0][1], codes) and torch.equal(host_ops[0][2], scale)

    ffn.net[2] = linears(8, 4, host_layout=False)
    assert fused_ffn.fused_ffn_forward(ffn, hidden) == "unfused"
    with pytest.raises(RuntimeError, match="both FFN projections on one host"):
        fused_ffn.fused_ffn_prequantized(ffn, codes, scale, hidden)


def test_norm_sites_write_the_consumers_format(host_ops):
    x, mul, add = torch.randn(1, 3, 8).to(_BF16), torch.randn(8).to(_BF16), torch.randn(8)

    codes, scale = transformer_wan._norm_quant("int8", "the FFN")(x, mul, add, 1e-6, True)

    ((_, _, got_mul, _, eps, add_one),) = host_ops
    assert codes.dtype == torch.int8 and scale.dtype == torch.float32
    assert got_mul.dtype == torch.float32 and (eps, add_one) == (1e-6, True)
    assert transformer_wan._norm_quant("a6w6", "the FFN") is torch.ops.xfuser.norm_quant
    with pytest.raises(RuntimeError, match="the FFN is prepared for neither"):
        transformer_wan._norm_quant(None, "the FFN")


def test_cross_attention_runs_its_q_and_output_projections_on_the_int8_host(linears, host_ops):
    """Q takes the block's quantized input; the output projection quantizes its own and adds the residual."""
    attn = SimpleNamespace(to_q=linears(4, 8), to_out=[linears(8, 4), lambda hidden: hidden])
    hidden = torch.randn(1, 3, 4).to(_BF16)
    packed = (torch.zeros(3, 4, dtype=torch.int8), torch.ones(3))
    processor = transformer_wan.xFuserWanAttnProcessor(is_cross_attention=True)

    query = processor._project_query(attn, hidden, packed)
    out = processor._finish_attention(attn, torch.randn(1, 3, 2, 4).to(_BF16), _BF16, None, (hidden, None))

    assert query.shape == (1, 3, 8) and out.shape == (1, 3, 4)
    q, projection = host_ops
    assert q[1] is packed[0] and q[7] is None
    assert projection[1].shape == (3, 8) and torch.equal(projection[7], hidden[0]) and projection[8] is None


@pytest.mark.parametrize("residual", [False, True])
def test_fake_kernels_give_the_shapes_compile_traces(residual):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x, columns = torch.empty(1, 3, 8, dtype=_BF16), torch.empty(16)
        a, a_scale = torch.ops.xfuser.norm_quant_int8(x, torch.empty(8), torch.empty(8), 1e-6)
        assert (a.shape, a.dtype, a_scale.shape, a_scale.dtype) == ((3, 8), torch.int8, (3,), torch.float32)
        b, b_scale = torch.ops.xfuser.int8_quantize(x[0])
        assert (b.shape, b.dtype, b_scale.shape) == ((3, 8), torch.int8, (3,))
        weight = torch.empty(8, 8, dtype=torch.int8)
        epilogue = (x[0], None) if residual else (None, None)
        out = torch.ops.xfuser.int8_host_linear(a, a_scale, 3, 8, weight, columns, *epilogue)
        assert (out.shape, out.dtype) == ((3, 8), _BF16)
        out = torch.ops.xfuser.fused_ffn_int8_prequantized(
            a, a_scale, 3, 8, weight, columns, weight, columns, *epilogue
        )
        assert (out.shape, out.dtype) == ((3, 8), _BF16)
